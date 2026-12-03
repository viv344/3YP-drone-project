"""
Semantic segmentation module for landing zone safety classification.

Uses SegFormer (ADE20K) to classify terrain into SAFE / MARGINAL / UNSAFE
categories for drone package delivery.
"""

import numpy as np
import torch
from dataclasses import dataclass
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
from PIL import Image

# ADE20K class index -> simplified safety category
# Full ADE20K has 150 classes; we map the relevant ones.
# Reference: https://groups.csail.mit.edu/vision/datasets/ADE20K/

SAFE_CLASSES = {
    3,   # floor
    6,   # road
    9,   # grass
    11,  # sidewalk
    13,  # earth/ground
    29,  # field
    46,  # sand
    52,  # path
    53,  # stairs (flat steps)
    59,  # runway
    68,  # hill
    91,  # dirt track
    94,  # land
}

# Classes that are ambiguous from aerial views — SegFormer often labels
# flat ground as "building" (class 1) from above. These are resolved
# using depth: ground-level = safe, elevated = unsafe.
DEPTH_AMBIGUOUS_CLASSES = {
    1,   # building — could be road (ground-level) or rooftop (elevated)
}

UNSAFE_CLASSES = {
    4,   # tree
    5,   # ceiling
    7,   # bed
    12,  # person
    17,  # plant (often trees/bushes from above)
    20,  # car
    21,  # water
    25,  # house
    26,  # sea
    34,  # rock
    36,  # lamp
    60,  # river
    61,  # bridge
    72,  # palm tree
    76,  # boat
    80,  # bus
    83,  # truck
    84,  # tower
    90,  # airplane
    93,  # pole
    102, # van
    103, # ship
    127, # powerline
}

# Everything not explicitly SAFE or UNSAFE is treated as MARGINAL


@dataclass
class SafetyMask:
    """Result of semantic segmentation safety analysis."""
    safe: np.ndarray        # bool mask, True = safe to land
    unsafe: np.ndarray      # bool mask, True = definitely unsafe
    marginal: np.ndarray    # bool mask, True = uncertain
    ambiguous: np.ndarray   # bool mask, True = needs depth to resolve (e.g. "building")
    category_map: np.ndarray  # 0=safe, 1=marginal, 2=unsafe, 3=ambiguous per pixel
    raw_segmentation: np.ndarray  # original ADE20K class IDs


class TerrainSegmenter:
    """Segments aerial imagery into safe/unsafe terrain categories."""

    MODEL_ID = "nvidia/segformer-b2-finetuned-ade-512-512"

    def __init__(self, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.processor = SegformerImageProcessor.from_pretrained(self.MODEL_ID)
        self.model = SegformerForSemanticSegmentation.from_pretrained(self.MODEL_ID)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def segment(self, image: np.ndarray) -> SafetyMask:
        """
        Run segmentation on a BGR (OpenCV) or RGB numpy image.

        Args:
            image: HxWx3 uint8 numpy array (RGB)

        Returns:
            SafetyMask with per-pixel safety classification
        """
        h, w = image.shape[:2]

        pil_image = Image.fromarray(image)
        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        logits = outputs.logits  # (1, num_classes, H/4, W/4)

        # Upsample to original resolution
        upsampled = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )
        seg_map = upsampled.argmax(dim=1).squeeze().cpu().numpy()  # (H, W)

        # Build safety masks
        safe = np.isin(seg_map, list(SAFE_CLASSES))
        unsafe = np.isin(seg_map, list(UNSAFE_CLASSES))
        ambiguous = np.isin(seg_map, list(DEPTH_AMBIGUOUS_CLASSES))
        marginal = ~safe & ~unsafe & ~ambiguous

        category_map = np.ones_like(seg_map, dtype=np.uint8)  # default marginal=1
        category_map[safe] = 0
        category_map[unsafe] = 2
        category_map[ambiguous] = 3

        return SafetyMask(
            safe=safe,
            unsafe=unsafe,
            marginal=marginal,
            ambiguous=ambiguous,
            category_map=category_map,
            raw_segmentation=seg_map,
        )
