"""
Thermal Person Detection using YOLOv8
Optimized for CPU inference with optional GPU support
"""

from ultralytics import YOLO
from pathlib import Path
import numpy as np


class ThermalDetector:
    # COCO class ID for person
    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.4,
        device: str = "cpu"
    ):
        """
        Initialize the thermal person detector.

        Args:
            model_path: Path to YOLO model weights (.pt file)
            confidence: Minimum confidence threshold for detections
            device: 'cpu' or 'cuda' (or device id like '0')
        """
        self.confidence = confidence
        self.device = device
        self.model = YOLO(model_path)

        # Optimize for CPU if needed
        if device == "cpu":
            self.model.fuse()

    def detect(self, frame: np.ndarray) -> dict:
        """
        Detect people in a thermal frame.

        Args:
            frame: Input image as numpy array (BGR or grayscale)

        Returns:
            dict with 'boxes', 'confidences', and 'count'
        """
        results = self.model.predict(
            frame,
            conf=self.confidence,
            classes=[self.PERSON_CLASS_ID],  # Only detect people
            device=self.device,
            verbose=False
        )[0]

        boxes = results.boxes.xyxy.cpu().numpy() if len(results.boxes) > 0 else np.array([])
        confidences = results.boxes.conf.cpu().numpy() if len(results.boxes) > 0 else np.array([])

        return {
            "boxes": boxes,  # [[x1, y1, x2, y2], ...]
            "confidences": confidences,
            "count": len(boxes)
        }

    def detect_with_tracking(self, frame: np.ndarray, persist: bool = True) -> dict:
        """
        Detect and track people across frames.

        Args:
            frame: Input image as numpy array
            persist: Whether to persist tracks between calls

        Returns:
            dict with 'boxes', 'confidences', 'track_ids', and 'count'
        """
        results = self.model.track(
            frame,
            conf=self.confidence,
            classes=[self.PERSON_CLASS_ID],
            device=self.device,
            persist=persist,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        boxes = results.boxes.xyxy.cpu().numpy() if len(results.boxes) > 0 else np.array([])
        confidences = results.boxes.conf.cpu().numpy() if len(results.boxes) > 0 else np.array([])

        # Get track IDs if available
        track_ids = None
        if results.boxes.id is not None:
            track_ids = results.boxes.id.cpu().numpy().astype(int)

        return {
            "boxes": boxes,
            "confidences": confidences,
            "track_ids": track_ids,
            "count": len(boxes)
        }


def get_model_recommendation(use_gpu: bool = False) -> str:
    """Get recommended model based on hardware."""
    if use_gpu:
        return "yolov8m.pt"  # Medium model for GPU - better accuracy
    return "yolov8n.pt"  # Nano model for CPU - faster inference
