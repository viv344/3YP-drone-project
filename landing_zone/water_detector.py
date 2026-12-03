"""
Multi-signal water detection for flood-aware drone landing zone assessment.

Uses a dedicated flood-trained SegFormer model as the primary water detector,
supplemented by depth anomaly detection and the existing ADE20K segmentation.

The flood model (Tianmu28/segformer-flood-images-finetuned) is a SegFormer-B0
trained specifically on flood imagery — it detects muddy/brown floodwater that
the general-purpose ADE20K model completely misses.

--- Dataset for future fine-tuning ---
FloodNet: drone imagery at ~60m altitude, 1.5cm/pixel GSD, 2343 images
with labels for flooded roads, flooded buildings, water, etc.
See: https://github.com/BinaLab/FloodNet-Challenge-EARTHVISION2021
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

WATER_CLASSES = {21, 26, 60}  # ADE20K: water, sea, river

FLOOD_MODEL_ID = "Tianmu28/segformer-flood-images-finetuned"
# Output: class 0 = background, class 1 = flood/water


@dataclass
class WaterConfidenceResult:
    """Result of multi-signal water detection."""
    water_confidence: np.ndarray       # HxW float32, 0=dry, 1=water
    flood_model_signal: np.ndarray     # HxW float32, dedicated flood model
    color_signal: np.ndarray           # HxW float32, HSV color (brown/muddy water)
    seg_signal: np.ndarray             # HxW float32, ADE20K water classes
    depth_anomaly_signal: np.ndarray   # HxW float32, depth anomaly


class WaterDetector:
    """Detects water/flood using a dedicated flood model + supporting signals."""

    def __init__(
        self,
        device: str | None = None,
        color_weight: float = 0.5,
        flood_model_weight: float = 0.3,
        seg_weight: float = 0.1,
        depth_weight: float = 0.1,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.color_weight = color_weight
        self.flood_model_weight = flood_model_weight
        self.seg_weight = seg_weight
        self.depth_weight = depth_weight

        # Load dedicated flood detection model
        self.flood_processor = SegformerImageProcessor.from_pretrained(FLOOD_MODEL_ID)
        self.flood_model = SegformerForSemanticSegmentation.from_pretrained(FLOOD_MODEL_ID)
        self.flood_model.to(self.device)
        self.flood_model.eval()

    @torch.no_grad()
    def detect(
        self,
        image: np.ndarray,
        raw_segmentation: np.ndarray,
        depth_map: np.ndarray,
        altitude_m: float,
    ) -> WaterConfidenceResult:
        """
        Compute per-pixel water confidence by fusing three signals.

        Args:
            image: HxWx3 uint8 RGB image
            raw_segmentation: HxW int array of ADE20K class IDs
            depth_map: HxW float32 metric depth in meters
            altitude_m: drone altitude above ground in meters

        Returns:
            WaterConfidenceResult with fused confidence and individual signals
        """
        flood_signal = self._compute_flood_model_signal(image)
        color_signal = self._compute_color_signal(image)
        seg_signal = self._compute_seg_signal(raw_segmentation)
        depth_signal = self._compute_depth_anomaly_signal(depth_map, altitude_m)

        water_confidence = (
            self.color_weight * color_signal
            + self.flood_model_weight * flood_signal
            + self.seg_weight * seg_signal
            + self.depth_weight * depth_signal
        )
        water_confidence = np.clip(water_confidence, 0.0, 1.0)

        return WaterConfidenceResult(
            water_confidence=water_confidence,
            flood_model_signal=flood_signal,
            color_signal=color_signal,
            seg_signal=seg_signal,
            depth_anomaly_signal=depth_signal,
        )

    def _compute_flood_model_signal(self, image: np.ndarray) -> np.ndarray:
        """Run the dedicated flood SegFormer and return soft probability map."""
        h, w = image.shape[:2]
        pil_image = Image.fromarray(image)
        inputs = self.flood_processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.flood_model(**inputs)
        logits = outputs.logits  # (1, 2, H/4, W/4)

        # Upsample to original resolution
        upsampled = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )
        # Softmax to get flood probability (class 1)
        probs = torch.softmax(upsampled, dim=1)
        flood_prob = probs[0, 1].cpu().numpy()  # class 1 = flood

        return flood_prob.astype(np.float32)

    @staticmethod
    def _compute_color_signal(image: np.ndarray) -> np.ndarray:
        """Detect brown/muddy/gray floodwater using HSV color + texture smoothness.

        Flood water from drone altitude has distinct visual signatures:
        - Muddy brown water: Hue 10-40°, moderate saturation, medium brightness
        - Silty gray water:  Low saturation, medium brightness
        - Dark water:        Low brightness, low local texture variance
        All flood water is smoother than vegetation/soil/buildings.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        H = hsv[:, :, 0] * 2.0   # OpenCV stores H as 0-180; convert to 0-360
        S = hsv[:, :, 1] / 255.0  # 0-1
        V = hsv[:, :, 2] / 255.0  # 0-1

        # --- Brown/muddy floodwater (most common in Harvey-type floods) ---
        # Hue 10-45° (orange-brown), moderate sat, medium brightness
        brown_hue = ((H >= 10) & (H <= 45)).astype(np.float32)
        brown_sat = np.clip((S - 0.12) / 0.15, 0.0, 1.0) * np.clip((0.80 - S) / 0.15, 0.0, 1.0)
        brown_val = np.clip((V - 0.15) / 0.15, 0.0, 1.0) * np.clip((0.85 - V) / 0.15, 0.0, 1.0)
        brown_score = brown_hue * brown_sat * brown_val

        # --- Gray/silty water (desaturated muddy water) ---
        gray_sat = np.clip((0.22 - S) / 0.12, 0.0, 1.0)
        gray_val = np.clip((V - 0.18) / 0.12, 0.0, 1.0) * np.clip((0.78 - V) / 0.12, 0.0, 1.0)
        gray_score = gray_sat * gray_val

        # --- Blue/clear water (natural lakes, ponds, clean channels) ---
        # Hue 170-230° (cyan → blue), moderate saturation, any brightness
        blue_hue = ((H >= 170) & (H <= 230)).astype(np.float32)
        blue_sat = np.clip((S - 0.08) / 0.10, 0.0, 1.0)
        blue_val = np.clip((V - 0.08) / 0.10, 0.0, 1.0) * np.clip((0.92 - V) / 0.12, 0.0, 1.0)
        blue_score = blue_hue * blue_sat * blue_val

        # --- Smoothness: water has very low local texture variance ---
        gray_img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        local_mean = cv2.blur(gray_img, (25, 25))
        local_sq = cv2.blur(gray_img ** 2, (25, 25))
        local_var = np.maximum(local_sq - local_mean ** 2, 0.0)
        smooth_score = 1.0 - np.clip(local_var / 150.0, 0.0, 1.0)

        combined = np.maximum(np.maximum(brown_score, gray_score), blue_score) * smooth_score
        return np.clip(combined, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _compute_seg_signal(raw_segmentation: np.ndarray) -> np.ndarray:
        """Binary signal from ADE20K water classes (clean water backup)."""
        return np.isin(raw_segmentation, list(WATER_CLASSES)).astype(np.float32)

    @staticmethod
    def _compute_depth_anomaly_signal(depth_map: np.ndarray, altitude_m: float) -> np.ndarray:
        """Depth Anything produces unreliable depth on water (reflective/transparent).

        Two sub-signals, combined multiplicatively so both must be present:
        1. Depth deviates from ground level (water confuses monocular depth)
        2. Local depth is noisy/inconsistent (water causes depth flickering)
        """
        hist, edges = np.histogram(depth_map.ravel(), bins=100)
        ground_depth = edges[hist.argmax()]

        deviation = np.abs(depth_map - ground_depth)
        tolerance = 0.15 * abs(ground_depth)
        deviation_score = np.clip((deviation - 0.5 * tolerance) / (1.5 * tolerance), 0.0, 1.0)

        local_mean = uniform_filter(depth_map, size=15)
        local_sq_mean = uniform_filter(depth_map ** 2, size=15)
        local_var = np.maximum(local_sq_mean - local_mean ** 2, 0.0)
        normalized_var = local_var / (altitude_m ** 2 + 1e-6)
        noise_score = np.clip(normalized_var / 0.01, 0.0, 1.0)

        return (deviation_score * noise_score).astype(np.float32)
