"""Segment an aerial image and identify safe drone landing zones using
SegFormer (terrain classification) + Depth Anything V2 (elevation & flatness)."""

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from segmentation import TerrainSegmenter, SAFE_CLASSES, UNSAFE_CLASSES
from depth import DepthEstimator
from flatness import compute_flatness
from water_detector import WaterDetector

# Drone parameters
ALTITUDE_M = 30.0
FOV_DEG = 70.0
TILT_DEG = 0.0
PACKAGE_RADIUS_M = 0.5
MIN_ZONE_AREA_M2 = 1.5
MAX_ZONE_AREA_M2 = 10.0
SCORE_THRESHOLD = 0.3


def pixels_to_m2(n_pixels, img_h, img_w):
    """Convert pixel count to approx square meters given altitude and FOV."""
    gsd_y = (2 * ALTITUDE_M * np.tan(np.radians(FOV_DEG / 2))) / img_h
    gsd_x = gsd_y * (img_w / img_h)
    return n_pixels * gsd_x * gsd_y


def remove_depth_gradient(depth, altitude_m):
    """Fit and subtract a plane from depth map to remove perspective gradient."""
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

    full_xg, full_yg = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    plane = coeffs[0] * full_xg + coeffs[1] * full_yg + coeffs[2]
    return (depth - plane + altitude_m).astype(np.float32)


def compute_elevation_score(depth_map):
    """Score pixels by how close they are to ground level.

    Uses the mode of depth (most common depth bin) rather than median,
    since in aerial views with many rooftops the median can be skewed
    away from true ground level.
    """
    # Estimate ground depth as the tallest peak in the depth histogram
    hist, edges = np.histogram(depth_map.ravel(), bins=100)
    ground_depth = edges[hist.argmax()]
    tolerance = 0.20 * abs(ground_depth)
    deviation = np.abs(depth_map - ground_depth)
    score = np.exp(-0.5 * (deviation / tolerance) ** 2)
    return score.astype(np.float32)


def find_landing_zones(score_map, img_h, img_w):
    """Find contiguous high-score regions that meet area constraints."""
    binary = (score_map >= SCORE_THRESHOLD).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    labels, n_regions = ndimage.label(closed)
    zones = []
    for i in range(1, n_regions + 1):
        region = labels == i
        area_px = region.sum()
        area_m2 = pixels_to_m2(area_px, img_h, img_w)
        if area_m2 < MIN_ZONE_AREA_M2:
            continue
        ys, xs = np.where(region)
        cy, cx = int(ys.mean()), int(xs.mean())
        mean_score = float(score_map[region].mean())
        zones.append({
            "centroid": (cx, cy),
            "area_m2": area_m2,
            "area_px": area_px,
            "mean_score": mean_score,
            "mask": region,
            "bbox": (xs.min(), ys.min(), xs.max(), ys.max()),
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

    # Downscale large images to avoid OOM
    MAX_DIM = 1024
    h, w = image_rgb.shape[:2]
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        image_rgb = cv2.resize(image_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = image_rgb.shape[:2]
        print(f"Resized to {w}x{h}")

    # --- 1. Segmentation (load, run, free) ---
    print("Loading SegFormer model...")
    segmenter = TerrainSegmenter()
    print("Running segmentation...")
    seg_result = segmenter.segment(image_rgb)
    del segmenter
    import gc, torch
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    safe_terrain = seg_result.safe
    unsafe_terrain = seg_result.unsafe
    marginal = seg_result.marginal

    # --- 2. Depth estimation (load, run, free) ---
    print("Loading Depth Anything V2 model...")
    depth_est = DepthEstimator()
    print("Estimating depth...")
    depth_map = depth_est.estimate_depth(image_rgb, ALTITUDE_M, TILT_DEG, FOV_DEG)
    del depth_est
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    # --- 3. Detrend depth, then compute flatness ---
    print("Detrending depth & computing flatness...")
    detrended = remove_depth_gradient(depth_map, ALTITUDE_M)
    flatness = compute_flatness(detrended, ALTITUDE_M, PACKAGE_RADIUS_M, FOV_DEG, TILT_DEG)

    # --- 4. Elevation score (uses raw depth, not detrended) ---
    elevation_score = compute_elevation_score(depth_map)

    # --- 5. Water detection (multi-signal fusion) ---
    print("Loading flood detection model...")
    water_detector = WaterDetector()
    print("Computing water confidence (flood model + ADE20K + depth)...")
    water_result = water_detector.detect(image_rgb, seg_result.raw_segmentation, depth_map, ALTITUDE_M)
    del water_detector
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()
    water_confidence = water_result.water_confidence
    water = water_confidence > 0.5  # hard mask for scoring and visualization

    print(f"  Water confidence: max={water_confidence.max():.2f} mean={water_confidence.mean():.2f}")
    print(f"  Color signal:     max={water_result.color_signal.max():.2f} mean={water_result.color_signal.mean():.2f}")
    print(f"  Flood model:      max={water_result.flood_model_signal.max():.2f}")
    print(f"  Seg signal:       max={water_result.seg_signal.max():.2f}")
    print(f"  Depth anomaly:    max={water_result.depth_anomaly_signal.max():.2f}")

    # --- 6. Combined score ---
    ambiguous = seg_result.ambiguous
    ambiguous_ground = ambiguous & (elevation_score > 0.5)

    terrain_score = np.zeros((h, w), dtype=np.float32)
    terrain_score[safe_terrain] = 1.0
    terrain_score[marginal] = 0.6
    terrain_score[ambiguous_ground] = 0.8
    terrain_score[water] = 0.0
    terrain_score[unsafe_terrain] = 0.0

    safe_frac = (terrain_score > 0.3).sum() / terrain_score.size
    if safe_frac < 0.05:
        print(f"  Segmentation found only {safe_frac*100:.1f}% usable terrain, using depth-only fallback")
        water_veto = np.where(water, 0.0, 1.0).astype(np.float32)
        terrain_score = water_veto

    water_veto = np.where(water, 0.0, 1.0).astype(np.float32)
    combined = terrain_score * flatness * elevation_score * water_veto

    print(f"  terrain_score  max={terrain_score.max():.2f}  mean={terrain_score.mean():.2f}")
    print(f"  flatness       max={flatness.max():.2f}  mean={flatness.mean():.2f}")
    print(f"  elevation      max={elevation_score.max():.2f}  mean={elevation_score.mean():.2f}")
    print(f"  combined       max={combined.max():.2f}  mean={combined.mean():.2f}")

    # --- 7. Find zones ---
    zones = find_landing_zones(combined, h, w)
    print(f"\nFound {len(zones)} candidate landing zones:")
    for i, z in enumerate(zones):
        cx, cy = z["centroid"]
        x0, y0, x1, y1 = z["bbox"]
        zone_water_conf = float(water_confidence[y0:y1, x0:x1].mean())
        z["water_confidence"] = zone_water_conf
        needs_confirm = 0.3 <= zone_water_conf <= 0.7
        status = " [NEEDS CONFIRMATION]" if needs_confirm else ""
        print(f"  Zone {i+1}: centroid=({cx},{cy})  area={z['area_m2']:.1f} m²  "
              f"score={z['mean_score']:.2f}  water_conf={zone_water_conf:.2f}{status}")

    # --- Visualization (2x4 grid) ---
    fig, axes = plt.subplots(2, 4, figsize=(26, 12))

    # 1) Original
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title("Original")

    # 2) Segmentation overlay
    cat_overlay = np.zeros((h, w, 3), dtype=np.uint8)
    cat_overlay[safe_terrain] = [0, 200, 0]
    cat_overlay[marginal] = [255, 200, 0]
    cat_overlay[unsafe_terrain] = [255, 0, 0]
    cat_overlay[water] = [0, 0, 255]
    cat_blend = cv2.addWeighted(image_rgb, 0.4, cat_overlay, 0.6, 0)
    axes[0, 1].imshow(cat_blend)
    axes[0, 1].set_title("Terrain: safe(grn) marginal(yel) unsafe(red) water(blu)")

    # 3) Depth map
    axes[0, 2].imshow(depth_map, cmap="plasma")
    axes[0, 2].set_title("Metric depth (m)")

    # 4) Water confidence heatmap
    axes[0, 3].imshow(water_confidence, cmap="Blues", vmin=0, vmax=1)
    axes[0, 3].set_title("Water Confidence (fused)")

    # 5) Flatness
    axes[1, 0].imshow(flatness, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1, 0].set_title("Flatness score")

    # 6) Combined score
    axes[1, 1].imshow(combined, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1, 1].set_title("Combined score (terrain x flatness x elevation)")

    # 7) Individual water signals (colour signal is the dominant new one)
    signal_overlay = np.stack([
        water_result.flood_model_signal,      # red  = flood model
        water_result.color_signal,            # green = HSV color (brown/muddy)
        water_result.seg_signal,              # blue  = ADE20K seg
    ], axis=-1)
    axes[1, 2].imshow(signal_overlay)
    axes[1, 2].set_title("Water signals (R=flood model, G=color/HSV, B=ADE20K)")

    # 8) Landing zones on image
    annotated = image_rgb.copy()
    for i, z in enumerate(zones):
        contours, _ = cv2.findContours(
            z["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        wc = z.get("water_confidence", 0.0)
        needs_confirm = 0.3 <= wc <= 0.7
        if needs_confirm:
            contour_color = (255, 165, 0)  # orange
        else:
            contour_color = (0, 255, 0)
        cv2.drawContours(annotated, contours, -1, contour_color, 3)
        cx, cy = z["centroid"]
        cv2.circle(annotated, (cx, cy), 12, (255, 0, 0), -1)
        cv2.circle(annotated, (cx, cy), 12, (255, 255, 255), 2)
        label = f"Z{i+1}: {z['mean_score']:.2f} wc={wc:.2f}"
        if needs_confirm:
            label += " [CONFIRM]"
        cv2.putText(annotated, label, (cx + 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
        cv2.putText(annotated, label, (cx + 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)

    axes[1, 3].imshow(annotated)
    axes[1, 3].set_title(f"Landing zones ({len(zones)} found)")

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()

    out_path = "output/water_land_test.png"
    fig.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
