"""
Flood map overlay — georeferences drone water detection and renders flood polygons
on an interactive map.

Key design choices:
  - Reads DJI XMP metadata (GimbalYawDegree, RelativeAltitude) for correct
    georeferencing.  Without the heading correction the image appears rotated
    because a drone heading of e.g. -88° means "up" in the image points west,
    not north.
  - Generates water polygons (GeoJSON) instead of overlaying the raw drone photo
    so only the newly-detected flood areas are added to the map.
  - Uses RelativeAltitude (height above takeoff) not GPS altitude (above sea
    level) for accurate GSD.

Usage:
  python map_overlay.py img/6719.jpg
  python map_overlay.py img/*.jpg --threshold 0.35 --output output/flood_map.html
"""

from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import folium
import numpy as np
import torch
from PIL import Image


# DJI Phantom 4 / FC330 sensor defaults
DJI_SENSOR_W_MM = 6.17
DJI_SENSOR_H_MM = 4.55


# ─────────────────────────────────────────────────────────────────────────────
# GPS / XMP helpers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ImageGeoInfo:
    lat: float
    lon: float
    altitude_m: float     # relative altitude AGL (metres) — used for GSD
    focal_mm: float
    heading_deg: float    # gimbal yaw, degrees clockwise from north
    img_w: int            # original pixel width (for GSD calc)
    img_h: int
    timestamp: str


def _dms_to_decimal(dms: tuple, ref: str) -> float:
    d, m, s = float(dms[0]), float(dms[1]), float(dms[2])
    decimal = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def _parse_xmp(image_path: Path) -> dict:
    """Read DJI XMP fields from JPEG bytes (no extra library needed)."""
    try:
        data = Path(image_path).read_bytes()
        s = data.find(b"<x:xmpmeta")
        if s < 0:
            return {}
        e = data.find(b"</x:xmpmeta>", s) + 12
        xmp = data[s:e].decode("utf-8", errors="ignore")
        out = {}
        for key in ("GimbalYawDegree", "RelativeAltitude", "GimbalPitchDegree"):
            m = re.search(rf'drone-dji:{key}="([+-]?\d+\.?\d*)"', xmp)
            if m:
                out[key] = float(m.group(1))
        return out
    except Exception:
        return {}


def extract_geo_info(image_path: str | Path) -> ImageGeoInfo | None:
    """Return geo info from EXIF + DJI XMP, or None if GPS missing."""
    try:
        img = Image.open(image_path)
        exif = img._getexif()
        if not exif:
            return None
        gps = exif.get(34853)
        if not gps:
            return None

        lat = _dms_to_decimal(gps[2], gps[1])
        lon = _dms_to_decimal(gps[4], gps[3])
        focal_mm = float(exif.get(37386, 3.61) or 3.61)
        timestamp = str(exif.get(36867, ""))

        xmp = _parse_xmp(image_path)
        # RelativeAltitude = AGL; GPS altitude = above sea level — AGL is correct
        altitude_m = xmp.get("RelativeAltitude", float(gps.get(6, 30.0)))
        # GimbalYawDegree = direction camera "up" points, clockwise from north
        heading_deg = xmp.get("GimbalYawDegree", 0.0)

        return ImageGeoInfo(
            lat=lat, lon=lon,
            altitude_m=altitude_m,
            focal_mm=focal_mm,
            heading_deg=heading_deg,
            img_w=img.width, img_h=img.height,
            timestamp=timestamp,
        )
    except Exception as e:
        print(f"  [warn] Could not read GPS from {image_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Pixel → GPS with heading correction
# ─────────────────────────────────────────────────────────────────────────────

def _pixel_to_gps(
    px: float, py: float,
    cx: float, cy: float,
    gsd_w: float, gsd_h: float,
    geo: ImageGeoInfo,
) -> tuple[float, float]:
    """
    Convert image pixel (px, py) to (lat, lon).

    Uses gimbal heading so the result is correct even when the drone
    was flying sideways or at an angle to north.

    heading_deg = 0   → image top points north (standard)
    heading_deg = 90  → image top points east
    heading_deg = -90 → image top points west  ← Harvey dataset case
    """
    heading_rad = np.radians(geo.heading_deg)
    m_per_lat = 111_111.0
    m_per_lon = 111_111.0 * np.cos(np.radians(geo.lat))

    # Offset from image centre in metres (camera frame)
    x_cam = (px - cx) * gsd_w    # positive = right in image
    y_cam = -(py - cy) * gsd_h   # positive = up in image

    # Rotate to geographic (east, north)
    east_m  =  x_cam * np.cos(heading_rad) + y_cam * np.sin(heading_rad)
    north_m = -x_cam * np.sin(heading_rad) + y_cam * np.cos(heading_rad)

    return geo.lat + north_m / m_per_lat, geo.lon + east_m / m_per_lon


# ─────────────────────────────────────────────────────────────────────────────
# Water mask → GPS polygons
# ─────────────────────────────────────────────────────────────────────────────

def water_mask_to_polygons(
    water_confidence: np.ndarray,
    geo: ImageGeoInfo,
    threshold: float = 0.3,
    min_area_px: int = 80,
) -> list[list[tuple[float, float]]]:
    """
    Convert water confidence map to a list of GPS polygon rings.

    GSD is scaled to the working resolution (image may have been resized
    before running models, but geo.img_w/h stores the original dimensions).
    """
    h, w = water_confidence.shape

    # GSD at working resolution
    gsd_w = geo.altitude_m * DJI_SENSOR_W_MM / (geo.focal_mm * geo.img_w) * (geo.img_w / w)
    gsd_h = geo.altitude_m * DJI_SENSOR_H_MM / (geo.focal_mm * geo.img_h) * (geo.img_h / h)
    cx, cy = w / 2.0, h / 2.0

    mask = (water_confidence > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area_px:
            continue
        eps = max(1.5, 0.004 * cv2.arcLength(contour, True))
        simplified = cv2.approxPolyDP(contour, eps, True)
        if len(simplified) < 3:
            continue
        pts = [
            _pixel_to_gps(pt[0][0], pt[0][1], cx, cy, gsd_w, gsd_h, geo)
            for pt in simplified
        ]
        polygons.append(pts)

    return polygons


# ─────────────────────────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────────────────────────

def create_classified_image(
    drone_img: np.ndarray,
    water_confidence: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """Overlay blue water mask on drone image (for local reference output)."""
    water_mask = water_confidence > threshold
    out = drone_img.copy().astype(np.float32)
    alpha = np.where(
        water_mask,
        np.clip((water_confidence - threshold) / (1.0 - threshold + 1e-6) * 0.6 + 0.2, 0.2, 0.75),
        0.0,
    )[:, :, np.newaxis]
    blue = np.array([30, 144, 255], dtype=np.float32)
    return np.clip(out * (1.0 - alpha) + blue * alpha, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Model pipeline (sequential to save VRAM)
# ─────────────────────────────────────────────────────────────────────────────

def run_water_detection(image_path: Path, altitude_m: float, device: str):
    from segmentation import TerrainSegmenter
    from depth import DepthEstimator
    from water_detector import WaterDetector

    pil_img = Image.open(image_path).convert("RGB")
    image = np.array(pil_img)
    h, w = image.shape[:2]

    MAX_DIM = 1024
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        print(f"  Resized to {image.shape[1]}×{image.shape[0]}")

    print("  Running segmentation …")
    seg = TerrainSegmenter(device=device)
    raw_seg = seg.segment(image).raw_segmentation
    del seg
    if device == "cuda":
        torch.cuda.empty_cache()

    print("  Running depth estimation …")
    dep = DepthEstimator(device=device)
    depth_map = dep.estimate_depth(image, altitude_m=altitude_m)
    del dep
    if device == "cuda":
        torch.cuda.empty_cache()

    print("  Running water detection …")
    det = WaterDetector(device=device)
    result = det.detect(image, raw_seg, depth_map, altitude_m)
    del det
    if device == "cuda":
        torch.cuda.empty_cache()

    return image, result


# ─────────────────────────────────────────────────────────────────────────────
# Folium map builder
# ─────────────────────────────────────────────────────────────────────────────

def build_flood_map(entries: list[dict], output_html: str | Path) -> None:
    if not entries:
        print("[warn] No entries — map not created.")
        return

    lats = [e["geo"].lat for e in entries]
    lons = [e["geo"].lon for e in entries]
    m = folium.Map(location=[np.mean(lats), np.mean(lons)], zoom_start=17, control_scale=True)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri WorldImagery",
        name="Satellite",
        overlay=False, control=True,
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map", overlay=False, control=True).add_to(m)

    for entry in entries:
        name = entry["name"]
        geo = entry["geo"]

        fg = folium.FeatureGroup(name=f"Flood: {name}", show=True)
        for poly_pts in entry["water_polygons"]:
            folium.Polygon(
                locations=poly_pts,
                color="#1565C0",
                weight=2,
                fill=True,
                fill_color="#1E90FF",
                fill_opacity=0.55,
                tooltip=f"Flood water — {name}",
            ).add_to(fg)
        fg.add_to(m)

        popup_html = (
            f"<b>{name}</b><br>"
            f"GPS: {geo.lat:.6f}°N, {geo.lon:.6f}°E<br>"
            f"Altitude: {geo.altitude_m:.1f} m AGL<br>"
            f"Heading: {geo.heading_deg:.1f}°<br>"
            f"Water: <b style='color:#1e90ff'>{entry['water_pct']:.1f}%</b><br>"
            f"{geo.timestamp}"
        )
        folium.CircleMarker(
            location=[geo.lat, geo.lon],
            radius=6, color="#1e90ff",
            fill=True, fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{name} — {entry['water_pct']:.1f}% water",
        ).add_to(m)

    m.get_root().html.add_child(folium.Element("""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                background:white;padding:12px 16px;border-radius:8px;
                border:2px solid #aaa;font-size:13px;line-height:1.8">
      <b>Flood map</b><br>
      <span style="display:inline-block;width:14px;height:14px;
                   background:#1E90FF;opacity:0.7;vertical-align:middle"></span>
      Detected flood water<br>
      <span style="color:#666;font-size:11px">Click markers for details</span>
    </div>
    """))

    folium.LayerControl(collapsed=False).add_to(m)
    Path(output_html).parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_html))
    print(f"\nMap saved → {output_html}")


# ─────────────────────────────────────────────────────────────────────────────
# Main processing
# ─────────────────────────────────────────────────────────────────────────────

def process_images(
    image_paths: list,
    output_dir: str | Path = "output",
    threshold: float = 0.3,
    map_output: str | Path = "output/flood_map.html",
    device: str | None = None,
) -> list[dict]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []

    for img_path in [Path(p) for p in image_paths]:
        name = img_path.stem
        print(f"\n[{name}] {img_path}")

        geo = extract_geo_info(img_path)
        if geo is None:
            print("  [skip] No GPS metadata.")
            continue

        print(f"  GPS: {geo.lat:.6f}°N, {geo.lon:.6f}°E  "
              f"alt={geo.altitude_m:.1f}m AGL  heading={geo.heading_deg:.1f}°")

        try:
            image_rgb, water_result = run_water_detection(img_path, geo.altitude_m, device)
        except Exception as e:
            print(f"  [error] {e}")
            continue

        classified = create_classified_image(image_rgb, water_result.water_confidence, threshold)
        classified_path = output_dir / f"classified_{name}.jpg"
        Image.fromarray(classified).save(classified_path, quality=90)
        shutil.copy2(img_path, output_dir / f"raw_{name}.jpg")

        polygons = water_mask_to_polygons(water_result.water_confidence, geo, threshold)
        water_pct = float(np.mean(water_result.water_confidence > threshold) * 100)
        print(f"  Water: {water_pct:.1f}%  polygons: {len(polygons)}")

        entries.append({
            "name": name,
            "geo": geo,
            "water_polygons": polygons,
            "water_pct": water_pct,
        })

    if entries:
        build_flood_map(entries, map_output)
    return entries


def main():
    p = argparse.ArgumentParser(description="Flood polygon map for drone imagery")
    p.add_argument("images", nargs="+")
    p.add_argument("--output", default="output/flood_map.html")
    p.add_argument("--outdir", default="output")
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    process_images(args.images, args.outdir, args.threshold, args.output, args.device)


if __name__ == "__main__":
    main()
