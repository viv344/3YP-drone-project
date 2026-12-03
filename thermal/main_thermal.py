#!/usr/bin/env python3
"""
Thermal Survivor Detection System
Detects and tracks people in thermal drone footage for disaster response.

Usage:
    python main_thermal.py --source video.mp4          # Video file
    python main_thermal.py --source image.jpg          # Single image
    python main_thermal.py --source 0                  # Webcam/thermal camera
    python main_thermal.py --source rtsp://...         # RTSP stream
    python main_thermal.py --source images/            # Directory of images
"""

import argparse
import cv2
import time
import sys
from pathlib import Path

from detector import ThermalDetector, get_model_recommendation
from visualizer import draw_detections, draw_stats, apply_thermal_colormap


def process_image(detector: ThermalDetector, image_path: str, output_dir: str, use_colormap: bool):
    """Process a single image."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image {image_path}")
        return

    if use_colormap:
        display_frame = apply_thermal_colormap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    else:
        display_frame = frame.copy()

    results = detector.detect(frame)

    annotated = draw_detections(
        display_frame,
        results["boxes"],
        results["confidences"]
    )
    annotated = draw_stats(annotated, results["count"])

    # Save output
    output_path = Path(output_dir) / f"detected_{Path(image_path).name}"
    cv2.imwrite(str(output_path), annotated)
    print(f"Detected {results['count']} person(s). Saved to {output_path}")

    # Display
    cv2.imshow("Thermal Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(
    detector: ThermalDetector,
    source,
    output_dir: str,
    use_colormap: bool,
    enable_tracking: bool,
    save_output: bool
):
    """Process video file or stream."""
    # Handle different source types
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Setup video writer if saving
    writer = None
    if save_output:
        output_path = Path(output_dir) / "output_detection.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"Saving output to {output_path}")

    frame_count = 0
    fps_counter = 0
    fps_start = time.time()
    current_fps = 0

    print("Processing... Press 'q' to quit, 's' to save current frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Apply colormap for visualization if needed
        if use_colormap:
            display_frame = apply_thermal_colormap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        else:
            display_frame = frame.copy()

        # Detect (with or without tracking)
        if enable_tracking:
            results = detector.detect_with_tracking(frame)
            track_ids = results.get("track_ids")
        else:
            results = detector.detect(frame)
            track_ids = None

        # Visualize
        annotated = draw_detections(
            display_frame,
            results["boxes"],
            results["confidences"],
            track_ids
        )
        annotated = draw_stats(annotated, results["count"], current_fps)

        # Calculate FPS
        fps_counter += 1
        if fps_counter >= 10:
            current_fps = fps_counter / (time.time() - fps_start)
            fps_counter = 0
            fps_start = time.time()

        # Save frame if writer active
        if writer:
            writer.write(annotated)

        # Display
        cv2.imshow("Thermal Survivor Detection", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_path = Path(output_dir) / f"snapshot_{frame_count}.jpg"
            cv2.imwrite(str(save_path), annotated)
            print(f"Saved snapshot to {save_path}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames")


def process_directory(detector: ThermalDetector, dir_path: str, output_dir: str, use_colormap: bool):
    """Process all images in a directory."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = [f for f in Path(dir_path).iterdir() if f.suffix.lower() in image_extensions]

    print(f"Found {len(images)} images")

    for img_path in sorted(images):
        process_image(detector, str(img_path), output_dir, use_colormap)


def main():
    parser = argparse.ArgumentParser(
        description="Thermal Survivor Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--source", "-s",
        required=True,
        help="Input source: video file, image, camera index (0), RTSP URL, or directory"
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Path to YOLO model weights (default: auto-select based on device)"
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.4,
        help="Detection confidence threshold (default: 0.4)"
    )
    parser.add_argument(
        "--device", "-d",
        default="cpu",
        choices=["cpu", "cuda", "0", "1"],
        help="Inference device (default: cpu)"
    )
    parser.add_argument(
        "--output", "-o",
        default="output",
        help="Output directory for saved results"
    )
    parser.add_argument(
        "--tracking", "-t",
        action="store_true",
        help="Enable object tracking (recommended for video)"
    )
    parser.add_argument(
        "--colormap",
        action="store_true",
        help="Apply thermal colormap to grayscale input"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save output video"
    )

    args = parser.parse_args()

    # Create output directory
    Path(args.output).mkdir(exist_ok=True)

    # Select model
    use_gpu = args.device != "cpu"
    model_path = args.model or get_model_recommendation(use_gpu)

    print(f"Initializing detector...")
    print(f"  Model: {model_path}")
    print(f"  Device: {args.device}")
    print(f"  Confidence: {args.confidence}")
    print(f"  Tracking: {'enabled' if args.tracking else 'disabled'}")

    detector = ThermalDetector(
        model_path=model_path,
        confidence=args.confidence,
        device=args.device
    )

    source_path = Path(args.source)

    # Determine source type and process
    if source_path.is_file():
        if source_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}:
            process_image(detector, args.source, args.output, args.colormap)
        else:
            process_video(detector, args.source, args.output, args.colormap, args.tracking, args.save)
    elif source_path.is_dir():
        process_directory(detector, args.source, args.output, args.colormap)
    else:
        # Assume it's a camera index or stream URL
        process_video(detector, args.source, args.output, args.colormap, args.tracking, args.save)


if __name__ == "__main__":
    main()
