"""
Visualization utilities for thermal detection results
"""

import cv2
import numpy as np
from typing import Optional


# Colors for visualization (BGR format)
BOX_COLOR = (0, 255, 0)  # Green
TEXT_COLOR = (255, 255, 255)  # White
ALERT_COLOR = (0, 0, 255)  # Red for high-confidence detections


def draw_detections(
    frame: np.ndarray,
    boxes: np.ndarray,
    confidences: np.ndarray,
    track_ids: Optional[np.ndarray] = None,
    show_confidence: bool = True
) -> np.ndarray:
    """
    Draw detection boxes and labels on frame.

    Args:
        frame: Input image
        boxes: Detection boxes [[x1, y1, x2, y2], ...]
        confidences: Confidence scores
        track_ids: Optional tracking IDs
        show_confidence: Whether to show confidence scores

    Returns:
        Annotated frame
    """
    annotated = frame.copy()

    for i, (box, conf) in enumerate(zip(boxes, confidences)):
        x1, y1, x2, y2 = map(int, box)

        # Use alert color for high confidence detections
        color = ALERT_COLOR if conf > 0.7 else BOX_COLOR

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Build label
        label_parts = ["Person"]
        if track_ids is not None:
            label_parts.append(f"ID:{track_ids[i]}")
        if show_confidence:
            label_parts.append(f"{conf:.2f}")
        label = " ".join(label_parts)

        # Draw label background
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - label_h - 10), (x1 + label_w + 5, y1), color, -1)

        # Draw label text
        cv2.putText(
            annotated, label, (x1 + 2, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1
        )

    return annotated


def draw_stats(frame: np.ndarray, count: int, fps: float = 0) -> np.ndarray:
    """Add statistics overlay to frame."""
    annotated = frame.copy()

    # Draw semi-transparent background for stats
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (200, 70), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)

    # Draw text
    cv2.putText(annotated, f"Detected: {count}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
    cv2.putText(annotated, f"FPS: {fps:.1f}", (20, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

    return annotated


def apply_thermal_colormap(frame: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """
    Apply thermal colormap to grayscale image for better visualization.

    Args:
        frame: Grayscale thermal image
        colormap: OpenCV colormap constant

    Returns:
        Colorized thermal image
    """
    if len(frame.shape) == 2:
        return cv2.applyColorMap(frame, colormap)
    elif len(frame.shape) == 3 and frame.shape[2] == 1:
        return cv2.applyColorMap(frame[:, :, 0], colormap)
    return frame  # Already color
