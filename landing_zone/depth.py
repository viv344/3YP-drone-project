"""
Depth estimation module using Depth Anything V2.

Produces metric-scaled depth maps by combining monocular relative depth
with the drone's known altitude.
"""

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image


class DepthEstimator:
    """Estimates metric depth from a single image + known drone altitude."""

    MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.MODEL_ID)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def estimate_depth(
        self,
        image: np.ndarray,
        altitude_m: float,
        tilt_deg: float = 0.0,
        fov_deg: float = 70.0,
    ) -> np.ndarray:
        """
        Estimate metric depth map from a single RGB image.

        The model outputs relative depth (disparity). We scale it so that
        the median depth equals the drone's reported altitude. When the
        camera is tilted from nadir, we remove the expected flat-ground
        depth gradient so downstream flatness analysis only sees real
        terrain variation.

        Args:
            image: HxWx3 uint8 numpy array (RGB)
            altitude_m: drone altitude above ground in meters
            tilt_deg: camera tilt from vertical in degrees (0 = nadir)
            fov_deg: camera vertical field of view in degrees

        Returns:
            depth_map: HxW float32 array, metric depth in meters.
                       Values represent distance from the flat ground plane,
                       with tilt-induced gradient removed.
        """
        h, w = image.shape[:2]

        pil_image = Image.fromarray(image)
        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        raw_depth = outputs.predicted_depth.squeeze().cpu().numpy()

        # Resize to original image dimensions
        if raw_depth.shape != (h, w):
            from scipy.ndimage import zoom
            zoom_h = h / raw_depth.shape[0]
            zoom_w = w / raw_depth.shape[1]
            raw_depth = zoom(raw_depth, (zoom_h, zoom_w), order=1)

        # Scale: set median of raw depth to match drone altitude
        median_depth = np.median(raw_depth)
        if median_depth > 0:
            metric_depth = raw_depth * (altitude_m / median_depth)
        else:
            metric_depth = np.full_like(raw_depth, altitude_m)

        # --- Tilt correction ---
        # When the camera is tilted by `tilt_deg` from vertical, a flat
        # ground plane produces varying depth across image rows. The
        # expected depth at each row for a perfectly flat ground is:
        #
        #   d(row) = altitude / cos(angle_from_vertical_at_row)
        #
        # where the angle varies across the vertical FOV centered on tilt.
        # We compute this expected depth per row and subtract it, so the
        # result only contains actual terrain deviation from flat ground.
        if abs(tilt_deg) > 0.5:
            tilt_rad = np.radians(tilt_deg)
            vfov_rad = np.radians(fov_deg)

            # Angle from vertical for each row: top of image to bottom
            # Row 0 = top of frame, row h-1 = bottom
            row_fractions = np.linspace(0.5 / h, 1.0 - 0.5 / h, h)
            # Angle offset from center of frame for each row
            angle_offsets = (row_fractions - 0.5) * vfov_rad
            # Absolute angle from vertical for each row
            row_angles = tilt_rad + angle_offsets

            # Expected depth to flat ground at each row
            cos_angles = np.cos(row_angles)
            cos_angles = np.clip(cos_angles, 0.05, None)  # avoid division by ~0
            expected_depth = altitude_m / cos_angles  # (h,)

            # Broadcast to full image (same across columns)
            expected_depth_map = np.broadcast_to(
                expected_depth[:, np.newaxis], (h, w)
            ).astype(np.float32)

            # Deviation from flat ground (positive = lower, negative = higher)
            metric_depth = metric_depth - expected_depth_map + altitude_m

        return metric_depth.astype(np.float32)
