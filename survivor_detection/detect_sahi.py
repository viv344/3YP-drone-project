#!/usr/bin/env python3
"""
Aerial People Detector (SAHI AutoDetectionModel + YOLOv8)
--------------------------------------------------------
Uses SAHI's AutoDetectionModel interface (no direct import of sahi.models.yolov8)
for robust compatibility across SAHI versions. Great for ~100 m AGL aerial footage.

Dependencies:
    pip install "sahi>=0.11.14" "ultralytics>=8.0.0" opencv-python numpy torch

Usage:
    python detect_sahi.py --source path/to/video.mp4 --view --annotate-count
    python detect_sahi.py --source rtsp://... --save-vid out.mp4 --save-csv out.csv
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
except ImportError:
    print("SAHI not installed. Try: pip install -U sahi ultralytics", file=sys.stderr)
    raise

def parse_args():
    p = argparse.ArgumentParser(description="Aerial People Detector (SAHI AutoDetectionModel + YOLOv8)")
    p.add_argument("--source", type=str, default="0",
                   help="Video source: path/rtsp URL or camera index (e.g., '0')")
    p.add_argument("--model", type=str, default="yolov8s.pt",
                   help="YOLOv8 model path or name (yolov8n/s/m/l/x[.pt]) or a fine-tuned .pt")
    p.add_argument("--imgsz", type=int, default=640, help="Base inference image size for the model head")
    p.add_argument("--slice", type=int, default=640, help="Slice size (pixels) for SAHI tiling (height=width)")
    p.add_argument("--overlap", type=float, default=0.25,
                   help="Overlap ratio (0-1) between tiles; 0.25–0.35 recommended for tiny objects")
    p.add_argument("--conf", type=float, default=0.15, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="IoU threshold for cross-tile merge")
    p.add_argument("--device", type=str, default="auto",
                   help="cuda:0, cpu, or 'auto' to pick cuda if available")
    p.add_argument("--view", action="store_true", help="Show a live window")
    p.add_argument("--display-scale", type=float, default=0.6,
                   help="Scale factor for the preview window (e.g., 0.5 = half size)")
    p.add_argument("--show-fps", action="store_true", help="Overlay FPS on the preview")
    p.add_argument("--process-scale", type=float, default=1.0,
                   help="Downscale frame before detection (e.g., 0.75, 0.5). Speeds up but hurts small-object recall.")
    p.add_argument("--save-vid", type=str, default="",
                   help="Output video file path (mp4). If empty, no video is saved")
    p.add_argument("--save-csv", type=str, default="",
                   help="Write detections to CSV (time, x1,y1,x2,y2,conf)")
    p.add_argument("--max-fps", type=float, default=0.0,
                   help="Max processing FPS (0 = unlimited); useful to reduce load")
    p.add_argument("--class-name", type=str, default="person",
                   help="Which class to keep (default: 'person')")
    p.add_argument("--annotate-count", action="store_true",
                   help="Draw total person count at top-left")
    p.add_argument("--skip", type=int, default=0,
                   help="Skip this many frames between inferences (e.g., 2 => process every 3rd frame)")
    return p.parse_args()

def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def open_video(source: str):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def init_writer_like(frame, out_path: str, fps_hint: float):
    if not out_path:
        return None
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    h, w = frame.shape[:2]
    fps = fps_hint if (fps_hint is not None and fps_hint > 0) else 20.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {out_path}")
    return writer


def init_writer(cap, out_path: str):
    if not out_path:
        return None
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 20.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {out_path}")
    return writer

def init_csv(out_path: str):
    if not out_path:
        return None, None
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    f = open(out_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["timestamp_iso", "frame_index", "x1", "y1", "x2", "y2", "conf"])
    return f, writer


def show_frame(window_name, frame, scale=1.0, show_fps=False, fps_val=None):
    disp = frame
    if scale != 1.0:
        h, w = frame.shape[:2]
        disp = cv2.resize(frame, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    if show_fps and fps_val is not None:
        txt = f"FPS: {fps_val:.1f}"
        cv2.putText(disp, txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 4, cv2.LINE_AA)
        cv2.putText(disp, txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, disp)


def draw_box(img, x1, y1, x2, y2, color=(0, 255, 0), label=None):
    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label is not None:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

def main():
    args = parse_args()
    device = pick_device(args.device)
    print(f"[INFO] Using device: {device} | model={args.model} | slice={args.slice} | overlap={args.overlap}")

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=args.model,
        confidence_threshold=args.conf,
        device=device,
        image_size=args.imgsz,
    )

    cap = open_video(args.source)
    writer = None  # lazy init after first processed frame
    csv_file, csv_writer = init_csv(args.save_csv)

    frame_index = 0
    last_time = time.time()
    frame_interval = 0.0 if args.max_fps <= 0 else 1.0 / float(args.max_fps)
    fps_ema = None

    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            # Optional pre-scale for faster processing (hurts recall on tiny targets)
            if ok and args.process_scale != 1.0:
                frame = cv2.resize(frame, (int(frame.shape[1]*args.process_scale), int(frame.shape[0]*args.process_scale)), interpolation=cv2.INTER_AREA)
            if not ok:
                break
            frame_index += 1

            if args.skip > 0 and (frame_index % (args.skip + 1) != 1):
                if writer is not None:
                    writer.write(frame)
                if args.view:
                    show_frame("Aerial People Detector (SAHI)", frame, scale=args.display_scale, show_fps=args.show_fps, fps_val=fps_ema)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                continue

            if frame_interval > 0:
                now = time.time()
                elapsed = now - last_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                last_time = time.time()

            result = get_sliced_prediction(
                frame,
                detection_model,
                slice_height=args.slice,
                slice_width=args.slice,
                overlap_height_ratio=args.overlap,
                overlap_width_ratio=args.overlap,
                postprocess_type="NMS",
                postprocess_match_threshold=args.iou,
                postprocess_class_agnostic=True,
                verbose=0,
            )

            people = []
            for obj in result.object_prediction_list:
                cname = getattr(obj.category, "name", None)
                keep = (cname is None) or (cname.lower() == args.class_name.lower())
                if not keep:
                    continue

                x1, y1 = obj.bbox.minx, obj.bbox.miny
                x2, y2 = obj.bbox.maxx, obj.bbox.maxy
                conf = float(obj.score.value) if obj.score is not None else 0.0
                people.append((x1, y1, x2, y2, conf))

            for (x1, y1, x2, y2, conf) in people:
                draw_box(frame, x1, y1, x2, y2, label=f"person {conf:.2f}")

            if args.annotate_count:
                txt = f"People: {len(people)}"
                cv2.putText(frame, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

            if csv_writer is not None:
                ts = datetime.utcnow().isoformat()
                for (x1, y1, x2, y2, conf) in people:
                    csv_writer.writerow([ts, frame_index, int(x1), int(y1), int(x2), int(y2), f"{conf:.4f}"])

            if writer is None and args.save_vid:
                writer = init_writer_like(frame, args.save_vid, cap.get(cv2.CAP_PROP_FPS))
            if writer is not None:
                writer.write(frame)

            # update FPS EMA
            dt = max(1e-6, time.time() - t0)
            fps_inst = 1.0 / dt
            if fps_ema is None:
                fps_ema = fps_inst
            else:
                fps_ema = 0.9 * fps_ema + 0.1 * fps_inst

            if args.view:
                show_frame("Aerial People Detector (SAHI)", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.view:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
