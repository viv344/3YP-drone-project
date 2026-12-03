"""
Landing Zone Assessment Pipeline — main orchestrator.

Combines semantic segmentation, depth estimation, and flatness analysis
to identify safe drone delivery drop zones from aerial imagery.

Usage:
    python pipeline.py --input image.jpg --altitude 30
    python pipeline.py --input video.mp4 --altitude 30 --output results/
"""

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from depth import DepthEstimator
from flatness import compute_flatness
from segmentation import TerrainSegmenter, UNSAFE_CLASSES
from water_detector import WaterDetector

# Water-related ADE20K classes used as a veto mask
WATER_CLASSES = {21, 26, 60}  # water, sea, river


@dataclass
class CandidateZone:
    """A candidate landing/drop zone."""
    centroid: tuple[int, int]  # (x, y) in image coords
    area_px: int               # area in pixels
    area_m2: float             # estimated area in square meters
    mean_score: float          # average combined score in zone
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    water_confidence: float = 0.0    # 0=dry, 1=water
    needs_confirmation: bool = False  # True if water confidence is uncertain


@dataclass
class LandingZoneResult:
    """Full result of the landing zone assessment."""
    input_image: np.ndarray
    depth_map: np.ndarray
    flatness_map: np.ndarray
    elevation_mask: np.ndarray  # bool, True = ground level
    water_mask: np.ndarray      # bool, True = water detected
    combined_score: np.ndarray
    candidate_zones: list[CandidateZone] = field(default_factory=list)
    water_confidence_map: np.ndarray | None = None
    pass_number: int = 1
    zones_needing_confirmation: list[int] = field(default_factory=list)


@dataclass
class TwoPassResult:
    """Result of the two-pass survey+confirm pipeline."""
    survey_result: LandingZoneResult
    confirmation_results: dict[int, LandingZoneResult]  # zone_idx -> Pass 2
    final_candidates: list[CandidateZone]
    confirmation_positions: list[dict] = field(default_factory=list)


class LandingZonePipeline:
    """End-to-end pipeline for assessing drone delivery landing zones."""

    def __init__(
        self,
        device: str | None = None,
        score_threshold: float = 0.7,
        min_zone_area_m2: float = 1.0,
        max_zone_area_m2: float = 5.0,
        water_confidence_threshold: float = 0.3,
    ):
        self.depth_estimator = DepthEstimator(device=device)
        self.segmenter = TerrainSegmenter(device=device)
        self.water_detector = WaterDetector(device=device)
        self.score_threshold = score_threshold
        self.min_zone_area_m2 = min_zone_area_m2
        self.max_zone_area_m2 = max_zone_area_m2
        self.water_confidence_threshold = water_confidence_threshold

    def assess(
        self,
        image: np.ndarray,
        altitude_m: float,
        package_radius_m: float = 0.5,
        fov_deg: float = 70.0,
        tilt_deg: float = 0.0,
    ) -> LandingZoneResult:
        """
        Assess an image for safe landing zones using depth + flatness only.

        Two criteria:
        1. Flatness — surface must be flat (low depth variance, normal facing up)
        2. Elevation — surface must be at ground level (depth ≈ altitude),
           not elevated (rooftops, vehicles, etc.)

        Args:
            image: HxWx3 uint8 RGB image
            altitude_m: drone altitude above ground in meters
            package_radius_m: package footprint radius in meters
            fov_deg: camera vertical field of view in degrees
            tilt_deg: camera tilt from vertical in degrees (0 = nadir)

        Returns:
            LandingZoneResult with all intermediate maps and candidate zones
        """
        # Step 1: Depth estimation (with tilt correction)
        depth_map = self.depth_estimator.estimate_depth(image, altitude_m, tilt_deg, fov_deg)

        # Step 2: Flatness analysis
        # Remove large-scale depth gradient before computing flatness.
        # Depth Anything V2 often produces a smooth gradient even on flat
        # ground. We fit and subtract a plane so flatness only sees real
        # terrain variation. Elevation filter uses the raw depth (below).
        detrended = self._remove_depth_gradient(depth_map, altitude_m)
        flatness_map = compute_flatness(detrended, altitude_m, package_radius_m, fov_deg, tilt_deg)

        # Step 3: Elevation filter (uses raw depth, not detrended)
        # The raw depth preserves real height differences (buildings vs ground).
        # Global median works because most pixels in aerial views are ground.
        ground_depth = np.median(depth_map)
        depth_dev = np.abs(depth_map - ground_depth)
        tolerance = 0.15 * abs(ground_depth)
        elevation_score = np.exp(-(depth_dev**2) / (2 * tolerance**2))
        elevation_mask = depth_dev < tolerance  # for visualization

        # Step 4: Water detection (multi-signal fusion)
        seg_result = self.segmenter.segment(image)
        water_result = self.water_detector.detect(
            image, seg_result.raw_segmentation, depth_map, altitude_m
        )
        water_confidence_map = water_result.water_confidence
        water_mask = water_confidence_map > 0.5
        water_score = np.where(water_mask, 0.0, 1.0).astype(np.float32)

        # Step 5: Combine — flat AND ground-level AND not water
        combined = flatness_map * elevation_score * water_score

        # Step 6: Find candidate zones
        candidates = self._find_candidates(combined, altitude_m, fov_deg, image.shape[1])

        # Step 7: Per-zone water confidence and confirmation flags
        for cand in candidates:
            x, y, w_box, h_box = cand.bbox
            zone_slice = water_confidence_map[y:y + h_box, x:x + w_box]
            cand.water_confidence = float(zone_slice.mean())
            cand.needs_confirmation = (
                self.water_confidence_threshold <= cand.water_confidence <= 0.7
            )

        zones_needing_confirmation = [
            i for i, c in enumerate(candidates) if c.needs_confirmation
        ]

        return LandingZoneResult(
            input_image=image,
            depth_map=depth_map,
            flatness_map=flatness_map,
            elevation_mask=elevation_mask,
            water_mask=water_mask,
            combined_score=combined,
            candidate_zones=candidates,
            water_confidence_map=water_confidence_map,
            zones_needing_confirmation=zones_needing_confirmation,
        )

    @staticmethod
    def _remove_depth_gradient(depth: np.ndarray, altitude_m: float) -> np.ndarray:
        """Fit and subtract a plane from the depth map to remove global gradient.

        Depth Anything V2 produces smooth gradients on flat ground from
        perspective cues. We fit z = ax + by + c using robust least-squares
        (inliers only) and subtract it, leaving only local terrain variation.
        """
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

    def _find_candidates(
        self,
        score_map: np.ndarray,
        altitude_m: float,
        fov_deg: float,
        image_width_px: int,
    ) -> list[CandidateZone]:
        """Find connected regions above the score threshold."""
        binary = (score_map >= self.score_threshold).astype(np.uint8)

        # Small morphological close — just bridge tiny gaps, don't merge big areas
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        labeled, num_features = ndimage.label(binary)

        # Meters per pixel for area conversion
        fov_rad = np.radians(fov_deg)
        ground_width_m = 2.0 * altitude_m * np.tan(fov_rad / 2.0)
        mpp = ground_width_m / image_width_px
        m2_per_px = mpp ** 2
        max_area_px = int(self.max_zone_area_m2 / m2_per_px)

        candidates = []
        for i in range(1, num_features + 1):
            region = (labeled == i)
            area_px = int(region.sum())
            area_m2 = area_px * m2_per_px

            if area_m2 < self.min_zone_area_m2:
                continue

            if area_m2 <= self.max_zone_area_m2:
                # Region is within size limits — use as-is
                ys, xs = np.where(region)
                cx, cy = int(xs.mean()), int(ys.mean())
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                mean_score = float(score_map[region].mean())
                candidates.append(CandidateZone(
                    centroid=(cx, cy), area_px=area_px, area_m2=area_m2,
                    mean_score=mean_score, bbox=(x0, y0, x1 - x0, y1 - y0),
                ))
            else:
                # Region too large — find the best sub-window within it
                sub_zones = self._extract_best_subzones(
                    score_map, region, max_area_px, m2_per_px
                )
                candidates.extend(sub_zones)

        # Sort by score descending
        candidates.sort(key=lambda z: z.mean_score, reverse=True)
        return candidates

    def _extract_best_subzones(
        self,
        score_map: np.ndarray,
        region: np.ndarray,
        max_area_px: int,
        m2_per_px: float,
    ) -> list[CandidateZone]:
        """From an oversized region, extract the best-scoring sub-windows."""
        # Determine a square window size that fits max_area
        win = max(3, int(np.sqrt(max_area_px)))
        if win % 2 == 0:
            win += 1
        half = win // 2

        # Mask scores outside the region
        masked_scores = np.where(region, score_map, 0.0)

        # Use a uniform filter to find the best-scoring window center
        from scipy.ndimage import uniform_filter
        local_mean = uniform_filter(masked_scores, size=win, mode="constant")
        # Only consider centers inside the region with enough coverage
        local_count = uniform_filter(region.astype(np.float32), size=win, mode="constant")
        # Require at least 50% of the window to be in-region
        valid = local_count > 0.5
        local_mean[~valid] = 0.0

        zones = []
        used = np.zeros_like(region, dtype=bool)
        # Extract up to 3 sub-zones from one oversized region
        for _ in range(3):
            if local_mean.max() < self.score_threshold:
                break

            cy, cx = np.unravel_index(local_mean.argmax(), local_mean.shape)
            y0 = max(0, cy - half)
            x0 = max(0, cx - half)
            y1 = min(score_map.shape[0], cy + half + 1)
            x1 = min(score_map.shape[1], cx + half + 1)

            sub_region = region[y0:y1, x0:x1] & ~used[y0:y1, x0:x1]
            area_px = int(sub_region.sum())
            area_m2 = area_px * m2_per_px

            if area_m2 >= self.min_zone_area_m2:
                mean_score = float(score_map[y0:y1, x0:x1][sub_region].mean())
                zones.append(CandidateZone(
                    centroid=(int(cx), int(cy)),
                    area_px=area_px, area_m2=area_m2,
                    mean_score=mean_score,
                    bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                ))

            # Zero out this area so we find the next best spot
            used[y0:y1, x0:x1] = True
            local_mean[max(0, cy - win):cy + win, max(0, cx - win):cx + win] = 0.0

        return zones


    def assess_two_pass(
        self,
        image: np.ndarray,
        survey_altitude_m: float = 30.0,
        confirm_altitude_m: float = 15.0,
        get_confirmation_image=None,
        **kwargs,
    ) -> TwoPassResult:
        """
        Two-pass landing zone assessment for flood scenarios.

        Pass 1: Survey at survey_altitude_m — identify candidates, flag uncertain water.
        Pass 2: For flagged candidates, re-assess at confirm_altitude_m.

        Args:
            image: Survey image from survey_altitude_m
            survey_altitude_m: Altitude for initial survey (default 30m)
            confirm_altitude_m: Altitude for confirmation pass (default 15m)
            get_confirmation_image: Optional callback providing a new image for
                confirmation. Signature: (zone: CandidateZone, altitude: float) -> np.ndarray.
                If None, simulates by cropping and upscaling the survey image.
            **kwargs: Passed to assess() (package_radius_m, fov_deg, tilt_deg)
        """
        survey_result = self.assess(image, survey_altitude_m, **kwargs)

        confirmation_results = {}
        confirmation_positions = []

        for idx in survey_result.zones_needing_confirmation:
            zone = survey_result.candidate_zones[idx]
            cx, cy = zone.centroid

            confirmation_positions.append({
                "zone_index": idx,
                "centroid_px": (cx, cy),
                "descend_to_altitude_m": confirm_altitude_m,
                "water_confidence_survey": zone.water_confidence,
            })

            if get_confirmation_image is not None:
                confirm_image = get_confirmation_image(zone, confirm_altitude_m)
            else:
                confirm_image = self._simulate_lower_altitude_crop(
                    image, zone, survey_altitude_m, confirm_altitude_m
                )

            confirm_result = self.assess(confirm_image, confirm_altitude_m, **kwargs)
            confirm_result.pass_number = 2
            confirmation_results[idx] = confirm_result

        final_candidates = []
        for i, zone in enumerate(survey_result.candidate_zones):
            if i in confirmation_results:
                confirm = confirmation_results[i]
                if confirm.candidate_zones:
                    best = confirm.candidate_zones[0]
                    best.needs_confirmation = False
                    final_candidates.append(best)
                # else: zone rejected by confirmation (all water)
            else:
                final_candidates.append(zone)

        return TwoPassResult(
            survey_result=survey_result,
            confirmation_results=confirmation_results,
            final_candidates=final_candidates,
            confirmation_positions=confirmation_positions,
        )

    @staticmethod
    def _simulate_lower_altitude_crop(image, zone, survey_alt, confirm_alt):
        """Crop and upscale area around a zone to simulate lower altitude."""
        scale = survey_alt / confirm_alt
        h, w = image.shape[:2]
        cx, cy = zone.centroid
        crop_half_w = int(w / (2 * scale))
        crop_half_h = int(h / (2 * scale))
        x0 = max(0, cx - crop_half_w)
        y0 = max(0, cy - crop_half_h)
        x1 = min(w, cx + crop_half_w)
        y1 = min(h, cy + crop_half_h)
        cropped = image[y0:y1, x0:x1]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)


def visualize(result: LandingZoneResult, output_path: str | None = None):
    """Draw annotated visualization of the landing zone assessment."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Original image
    axes[0, 0].imshow(result.input_image)
    axes[0, 0].set_title("Input Image")

    # Depth map
    im_depth = axes[0, 1].imshow(result.depth_map, cmap="plasma")
    axes[0, 1].set_title("Metric Depth (m)")
    fig.colorbar(im_depth, ax=axes[0, 1], fraction=0.046)

    # Elevation + water confidence view
    mask_colors = np.zeros((*result.elevation_mask.shape, 3), dtype=np.uint8)
    mask_colors[result.elevation_mask] = [0, 200, 0]    # green = ground level
    mask_colors[~result.elevation_mask] = [200, 0, 0]   # red = elevated
    if result.water_confidence_map is not None:
        water_blue = np.clip((result.water_confidence_map * 255), 0, 255).astype(np.uint8)
        mask_colors[:, :, 2] = np.maximum(mask_colors[:, :, 2], water_blue)
    else:
        mask_colors[result.water_mask] = [0, 0, 200]
    axes[0, 2].imshow(mask_colors)
    axes[0, 2].set_title("Masks (green=ground, red=elevated, blue=water conf)")

    # Flatness map
    im_flat = axes[1, 0].imshow(result.flatness_map, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1, 0].set_title("Flatness Score")
    fig.colorbar(im_flat, ax=axes[1, 0], fraction=0.046)

    # Combined score
    im_comb = axes[1, 1].imshow(result.combined_score, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1, 1].set_title("Combined Score (flatness x elevation)")
    fig.colorbar(im_comb, ax=axes[1, 1], fraction=0.046)

    # Final annotated image with zones
    annotated = result.input_image.copy()
    for i, zone in enumerate(result.candidate_zones):
        x, y, w, h = zone.bbox
        if zone.needs_confirmation:
            color = (255, 165, 0)   # orange = needs confirmation
        elif zone.water_confidence > 0.5:
            color = (255, 0, 0)     # red = likely water
        elif zone.mean_score >= 0.8:
            color = (0, 255, 0)
        else:
            color = (0, 255, 255)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
        label = f"#{i+1} s={zone.mean_score:.2f} wc={zone.water_confidence:.2f}"
        if zone.needs_confirmation:
            label += " [CONFIRM]"
        cv2.putText(annotated, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.circle(annotated, zone.centroid, 8, (255, 0, 0), -1)

    axes[1, 2].imshow(annotated)
    axes[1, 2].set_title(f"Candidate Zones ({len(result.candidate_zones)} found)")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {output_path}")
    else:
        plt.show()

    plt.close(fig)


def process_image(pipeline: LandingZonePipeline, image_path: str, altitude_m: float,
                  package_radius_m: float, fov_deg: float, tilt_deg: float, output_dir: str):
    """Process a single image."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Error: Could not read image {image_path}")
        return
    image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print(f"Processing {image_path} ({image.shape[1]}x{image.shape[0]})")
    result = pipeline.assess(image, altitude_m, package_radius_m, fov_deg, tilt_deg)

    print(f"  Found {len(result.candidate_zones)} candidate zone(s):")
    for i, zone in enumerate(result.candidate_zones):
        status = " [NEEDS CONFIRMATION]" if zone.needs_confirmation else ""
        print(f"    #{i+1}: score={zone.mean_score:.3f}, water_conf={zone.water_confidence:.2f}, "
              f"area={zone.area_m2:.1f} m², center={zone.centroid}{status}")

    stem = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{stem}_assessment.png")
    visualize(result, out_path)


def process_video(pipeline: LandingZonePipeline, video_path: str, altitude_m: float,
                  package_radius_m: float, fov_deg: float, tilt_deg: float,
                  output_dir: str, frame_interval: int = 30):
    """Process a video file, sampling every `frame_interval` frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Processing video {video_path} ({total_frames} frames, {fps:.1f} fps)")
    print(f"  Sampling every {frame_interval} frames")

    frame_idx = 0
    processed = 0
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = pipeline.assess(image, altitude_m, package_radius_m, fov_deg, tilt_deg)

            n_zones = len(result.candidate_zones)
            best = result.candidate_zones[0].mean_score if n_zones > 0 else 0.0
            print(f"  Frame {frame_idx}: {n_zones} zone(s), best score={best:.3f}")

            out_path = os.path.join(output_dir, f"frame_{frame_idx:06d}_assessment.png")
            visualize(result, out_path)
            processed += 1

        frame_idx += 1

    cap.release()
    print(f"Processed {processed} frames from video.")


def process_two_pass(pipeline: LandingZonePipeline, image_path: str,
                     survey_altitude_m: float, confirm_altitude_m: float,
                     package_radius_m: float, fov_deg: float, tilt_deg: float,
                     output_dir: str):
    """Process a single image with two-pass survey+confirm mode."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Error: Could not read image {image_path}")
        return
    image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print(f"Two-pass mode: {image_path} ({image.shape[1]}x{image.shape[0]})")
    print(f"  Survey altitude: {survey_altitude_m}m, Confirm altitude: {confirm_altitude_m}m")

    result = pipeline.assess_two_pass(
        image, survey_altitude_m, confirm_altitude_m,
        package_radius_m=package_radius_m, fov_deg=fov_deg, tilt_deg=tilt_deg,
    )

    print(f"\nPass 1 (survey at {survey_altitude_m}m): "
          f"{len(result.survey_result.candidate_zones)} candidate(s)")
    for i, zone in enumerate(result.survey_result.candidate_zones):
        status = " [NEEDS CONFIRMATION]" if zone.needs_confirmation else ""
        print(f"  #{i+1}: score={zone.mean_score:.3f}, water_conf={zone.water_confidence:.2f}, "
              f"area={zone.area_m2:.1f} m²{status}")

    for pos in result.confirmation_positions:
        print(f"\nPass 2: Descend to {pos['descend_to_altitude_m']}m "
              f"at pixel {pos['centroid_px']} for zone #{pos['zone_index']+1} "
              f"(survey water_conf={pos['water_confidence_survey']:.2f})")

    print(f"\nFinal candidates after confirmation: {len(result.final_candidates)}")
    for i, zone in enumerate(result.final_candidates):
        print(f"  #{i+1}: score={zone.mean_score:.3f}, water_conf={zone.water_confidence:.2f}, "
              f"area={zone.area_m2:.1f} m²")

    stem = Path(image_path).stem
    visualize(result.survey_result, os.path.join(output_dir, f"{stem}_pass1.png"))
    for idx, confirm_result in result.confirmation_results.items():
        visualize(confirm_result, os.path.join(output_dir, f"{stem}_pass2_zone{idx+1}.png"))


def main():
    parser = argparse.ArgumentParser(
        description="Assess drone landing zones from aerial imagery"
    )
    parser.add_argument("--input", required=True, help="Path to image or video file")
    parser.add_argument("--altitude", type=float, required=True,
                        help="Drone altitude above ground in meters")
    parser.add_argument("--package-radius", type=float, default=0.5,
                        help="Package footprint radius in meters (default: 0.5)")
    parser.add_argument("--fov", type=float, default=70.0,
                        help="Camera vertical FOV in degrees (default: 70)")
    parser.add_argument("--tilt", type=float, default=0.0,
                        help="Camera tilt from vertical in degrees (default: 0, i.e. nadir)")
    parser.add_argument("--output", default="output",
                        help="Output directory for results (default: output/)")
    parser.add_argument("--score-threshold", type=float, default=0.6,
                        help="Min combined score for a candidate zone (default: 0.6)")
    parser.add_argument("--min-area", type=float, default=1.0,
                        help="Min zone area in m² (default: 1.0)")
    parser.add_argument("--max-area", type=float, default=5.0,
                        help="Max zone area in m² (default: 5.0)")
    parser.add_argument("--frame-interval", type=int, default=30,
                        help="For video: process every N-th frame (default: 30)")
    parser.add_argument("--device", default=None,
                        help="torch device, e.g. 'cuda' or 'cpu' (default: auto)")
    parser.add_argument("--two-pass", action="store_true",
                        help="Enable two-pass survey+confirm mode for flood scenarios")
    parser.add_argument("--survey-altitude", type=float, default=30.0,
                        help="Survey altitude in meters for two-pass mode (default: 30)")
    parser.add_argument("--confirm-altitude", type=float, default=15.0,
                        help="Confirmation altitude in meters for two-pass mode (default: 15)")
    parser.add_argument("--water-threshold", type=float, default=0.3,
                        help="Water confidence threshold for flagging zones (default: 0.3)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print("Loading models...")
    pipeline = LandingZonePipeline(
        device=args.device,
        score_threshold=args.score_threshold,
        min_zone_area_m2=args.min_area,
        max_zone_area_m2=args.max_area,
        water_confidence_threshold=args.water_threshold,
    )
    print("Models loaded.")

    input_path = args.input
    ext = Path(input_path).suffix.lower()
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    if args.two_pass and ext not in video_exts:
        process_two_pass(pipeline, input_path, args.survey_altitude, args.confirm_altitude,
                         args.package_radius, args.fov, args.tilt, args.output)
    elif ext in video_exts:
        if args.two_pass:
            print("Warning: Two-pass mode not supported for video, using single-pass")
        process_video(pipeline, input_path, args.altitude,
                      args.package_radius, args.fov, args.tilt, args.output, args.frame_interval)
    else:
        process_image(pipeline, input_path, args.altitude,
                      args.package_radius, args.fov, args.tilt, args.output)


if __name__ == "__main__":
    main()
