"""Generate a clean 2x3 landing zone figure without water signal panels."""

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from segmentation import TerrainSegmenter
from depth import DepthEstimator
from flatness import compute_flatness
from water_detector import WaterDetector

ALTITUDE_M = 30.0
FOV_DEG = 70.0
TILT_DEG = 0.0
PACKAGE_RADIUS_M = 0.5
MIN_ZONE_AREA_M2 = 5.0
SCORE_THRESHOLD = 0.65


def pixels_to_m2(n_pixels, img_h, img_w):
    gsd_y = (2 * ALTITUDE_M * np.tan(np.radians(FOV_DEG / 2))) / img_h
    gsd_x = gsd_y * (img_w / img_h)
    return n_pixels * gsd_x * gsd_y


def remove_depth_gradient(depth, altitude_m):
    h, w = depth.shape
    step_y = max(1, h // 200)
    step_x = max(1, w // 200)
    ys = np.arange(0, h, step_y)
    xs = np.arange(0, w, step_x)
    xg, yg = np.meshgrid(xs, ys)
    samples = depth[::step_y, ::step_x]
    med = np.median(samples)
    iqr = np.percentile(samples, 75) - np.percentile(samples, 25)
    inlier_mask = np.abs(samples - med) < 2.0 * max(iqr, 0.5)
    xf = xg[inlier_mask].ravel()
    yf = yg[inlier_mask].ravel()
    zf = samples[inlier_mask].ravel()
    if len(zf) < 10:
        return depth
    A = np.column_stack([xf, yf, np.ones_like(xf)])
    coeffs, _, _, _ = np.linalg.lstsq(A, zf, rcond=None)
    full_xg, full_yg = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    plane = coeffs[0] * full_xg + coeffs[1] * full_yg + coeffs[2]
    return (depth - plane + altitude_m).astype(np.float32)


def compute_elevation_score(depth_map):
    hist, edges = np.histogram(depth_map.ravel(), bins=100)
    ground_depth = edges[hist.argmax()]
    tolerance = 0.20 * abs(ground_depth)
    deviation = np.abs(depth_map - ground_depth)
    return np.exp(-0.5 * (deviation / tolerance) ** 2).astype(np.float32)


def find_landing_zones(score_map, img_h, img_w):
    binary = (score_map >= SCORE_THRESHOLD).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    labels, n_regions = ndimage.label(closed)
    zones = []
    for i in range(1, n_regions + 1):
        region = labels == i
        area_m2 = pixels_to_m2(region.sum(), img_h, img_w)
        if area_m2 < MIN_ZONE_AREA_M2:
            continue
        ys, xs = np.where(region)
        cy, cx = int(ys.mean()), int(xs.mean())
        zones.append({
            "centroid": (cx, cy),
            "area_m2": area_m2,
            "mean_score": float(score_map[region].mean()),
            "mask": region,
        })
    zones.sort(key=lambda z: z["mean_score"], reverse=True)
    return zones


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else "img/6719.jpg"
    image_bgr = cv2.imread(img_path)
    if image_bgr is None:
        print(f"Could not read {img_path}")
        return
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    MAX_DIM = 1024
    h, w = image_rgb.shape[:2]
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        image_rgb = cv2.resize(image_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = image_rgb.shape[:2]

    import gc, torch

    print("Running segmentation...")
    segmenter = TerrainSegmenter()
    seg_result = segmenter.segment(image_rgb)
    del segmenter
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    print("Estimating depth...")
    depth_est = DepthEstimator()
    depth_map = depth_est.estimate_depth(image_rgb, ALTITUDE_M, TILT_DEG, FOV_DEG)
    del depth_est
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    detrended = remove_depth_gradient(depth_map, ALTITUDE_M)
    flatness = compute_flatness(detrended, ALTITUDE_M, PACKAGE_RADIUS_M, FOV_DEG, TILT_DEG)
    elevation_score = compute_elevation_score(depth_map)

    print("Running water detection...")
    water_detector = WaterDetector()
    water_result = water_detector.detect(image_rgb, seg_result.raw_segmentation, depth_map, ALTITUDE_M)
    del water_detector
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    water = water_result.water_confidence > 0.35

    # Remove small isolated water detections (noise) before buffering
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    water_clean = cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, clean_kernel).astype(bool)

    # Dilate cleaned water mask by ~1.5m to exclude zones immediately adjacent to water
    BUFFER_PIXELS = int(1.5 / ((2 * ALTITUDE_M * np.tan(np.radians(FOV_DEG / 2))) / h))
    buffer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BUFFER_PIXELS * 2 + 1, BUFFER_PIXELS * 2 + 1))
    water_buffered = cv2.dilate(water_clean.astype(np.uint8), buffer_kernel).astype(bool)

    terrain_score = np.zeros((h, w), dtype=np.float32)
    terrain_score[seg_result.safe] = 1.0
    terrain_score[seg_result.marginal] = 0.6
    terrain_score[seg_result.ambiguous & (elevation_score > 0.5)] = 0.8
    terrain_score[water_buffered] = 0.0
    terrain_score[seg_result.unsafe] = 0.0

    water_veto = np.where(water_buffered, 0.0, 1.0).astype(np.float32)
    combined = (0.45 * terrain_score + 0.40 * flatness + 0.15 * elevation_score) * water_veto

    zones = find_landing_zones(combined, h, w)
    print(f"Found {len(zones)} zones")

    # 2x3 grid: original, terrain, depth / flatness, combined, landing zones
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title("Original")

    cat_overlay = np.zeros((h, w, 3), dtype=np.uint8)
    cat_overlay[seg_result.safe] = [0, 200, 0]
    cat_overlay[seg_result.marginal] = [255, 200, 0]
    cat_overlay[seg_result.unsafe] = [255, 0, 0]
    cat_overlay[water] = [0, 0, 255]
    cat_blend = cv2.addWeighted(image_rgb, 0.4, cat_overlay, 0.6, 0)
    axes[0, 1].imshow(cat_blend)
    axes[0, 1].set_title("Terrain: safe(grn) marginal(yel) unsafe(red) water(blu)")

    axes[0, 2].imshow(depth_map, cmap="plasma")
    axes[0, 2].set_title("Metric depth (m)")

    axes[1, 0].imshow(flatness, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1, 0].set_title("Flatness score")

    axes[1, 1].imshow(combined, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1, 1].set_title("Combined score (terrain x flatness x elevation)")

    annotated = image_rgb.copy()
    for i, z in enumerate(zones):
        contours, _ = cv2.findContours(z["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, (0, 255, 0), 3)
        cx, cy = z["centroid"]
        cv2.circle(annotated, (cx, cy), 12, (255, 0, 0), -1)
        cv2.circle(annotated, (cx, cy), 12, (255, 255, 255), 2)
        label = f"Z{i+1}: {z['mean_score']:.2f}"
        cv2.putText(annotated, label, (cx + 15, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
        cv2.putText(annotated, label, (cx + 15, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
    axes[1, 2].imshow(annotated)
    axes[1, 2].set_title(f"Landing zones ({len(zones)} found)")

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()

    out_path = "output/landing_zone_clean.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
