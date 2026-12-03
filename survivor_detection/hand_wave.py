import argparse
import math
import time
from collections import deque, defaultdict
from typing import Deque, Dict, Tuple, Optional

import cv2
import numpy as np
from ultralytics import YOLO

# COCO keypoint indices used by YOLO pose (17 kpts)
KPT = {
    "nose": 0,
    "l_eye": 1, "r_eye": 2,
    "l_ear": 3, "r_ear": 4,
    "l_sho": 5, "r_sho": 6,
    "l_elb": 7, "r_elb": 8,
    "l_wri": 9, "r_wri": 10,
    "l_hip": 11, "r_hip": 12,
    "l_kne": 13, "r_kne": 14,
    "l_ank": 15, "r_ank": 16
}

# Pairs for drawing skeleton lines
SKELETON = [
    (KPT["l_sho"], KPT["l_elb"]), (KPT["l_elb"], KPT["l_wri"]),
    (KPT["r_sho"], KPT["r_elb"]), (KPT["r_elb"], KPT["r_wri"]),
    (KPT["l_sho"], KPT["r_sho"]),
    (KPT["l_sho"], KPT["l_hip"]), (KPT["r_sho"], KPT["r_hip"]),
    (KPT["l_hip"], KPT["r_hip"]),
    (KPT["l_hip"], KPT["l_kne"]), (KPT["l_kne"], KPT["l_ank"]),
    (KPT["r_hip"], KPT["r_kne"]), (KPT["r_kne"], KPT["r_ank"]),
]

def angle_deg(a, b, c) -> float:
    """
    Angle ABC in degrees given 2D points a,b,c (numpy arrays/tuples).
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return float("nan")
    cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def draw_skeleton(img, kpts_xy: np.ndarray, confs: Optional[np.ndarray] = None, kpt_thresh=0.35):
    """
    Draw keypoints and skeleton lines.
    """
    # keypoints
    for i, (x, y) in enumerate(kpts_xy):
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if confs is not None and confs[i] < kpt_thresh:
            continue
        cv2.circle(img, (int(x), int(y)), 3, (255, 255, 255), -1)
        cv2.circle(img, (int(x), int(y)), 2, (0, 0, 0), -1)

    # bones
    for i, j in SKELETON:
        if confs is not None and (confs[i] < kpt_thresh or confs[j] < kpt_thresh):
            continue
        xi, yi = kpts_xy[i]
        xj, yj = kpts_xy[j]
        if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(xj) and np.isfinite(yj)):
            continue
        cv2.line(img, (int(xi), int(yi)), (int(xj), int(yj)), (200, 200, 200), 2)

class PersonState:
    def __init__(self, window_sec: float = 1.8, maxlen: int = 150):
        self.left_hist: Deque[Tuple[float, float, float]] = deque(maxlen=maxlen)   # (t, x, y) wrist-L
        self.right_hist: Deque[Tuple[float, float, float]] = deque(maxlen=maxlen)  # (t, x, y) wrist-R
        self.last_wave_time: float = 0.0
        self.window_sec = window_sec

    def _prune(self, hist: Deque[Tuple[float, float, float]], now: float):
        while hist and (now - hist[0][0] > self.window_sec):
            hist.popleft()

    @staticmethod
    def _crossings(xs: np.ndarray, mean: float, min_step: float) -> int:
        # Count sign changes around mean with sufficient step
        s = np.sign(xs - mean)
        s[s == 0] = 1
        crossings = 0
        for i in range(1, len(xs)):
            if s[i] != s[i-1] and abs(xs[i] - xs[i-1]) >= min_step:
                crossings += 1
        return crossings

    def _wave_logic(self, hist: Deque[Tuple[float, float, float]],
                    shoulder_w: float,
                    y_wrist_series: np.ndarray,
                    y_shoulder: float,
                    elbow_angle: float,
                    now: float,
                    min_cross: int,
                    amp_factor: float,
                    y_stability: float,
                    elbow_min: float,
                    elbow_max: float,
                    cooldown: float) -> bool:
        if len(hist) < 6:
            return False

        ts = np.array([t for (t, x, y) in hist])
        xs = np.array([x for (t, x, y) in hist])
        ys = np.array([y for (t, x, y) in hist])

        # Temporal window stats
        mean_x = float(np.mean(xs))
        amp = float(np.max(xs) - np.min(xs))
        min_amp = amp_factor * shoulder_w

        # Wrist must be above shoulder for most of the window
        above_ratio = float(np.mean(y_wrist_series < (y_shoulder - 0.02 * shoulder_w)))
        if above_ratio < 0.6:
            return False

        # Vertical movement should be relatively stable (waving is mostly lateral)
        y_range = float(np.max(ys) - np.min(ys))
        if y_range > y_stability * shoulder_w:
            return False

        # Elbow angle within a plausible waving range
        if not (elbow_min <= elbow_angle <= elbow_max):
            return False

        # Lateral oscillations across mean
        crossings = self._crossings(xs, mean_x, min_step=0.15 * shoulder_w)

        # Enough amplitude & crossings and cooldown passed
        if amp >= min_amp and crossings >= min_cross and (now - self.last_wave_time) > cooldown:
            self.last_wave_time = now
            return True
        return False

    def update_and_check(self,
                         hand: str,
                         wrist_xy: Tuple[float, float],
                         shoulder_xy: Tuple[float, float],
                         elbow_xy: Tuple[float, float],
                         shoulder_w: float,
                         now: float,
                         params: dict) -> bool:
        """
        Update histories and decide if waving with this hand.
        """
        wx, wy = wrist_xy
        if not (np.isfinite(wx) and np.isfinite(wy)):
            return False
        hist = self.left_hist if hand == "left" else self.right_hist
        hist.append((now, float(wx), float(wy)))
        self._prune(hist, now)

        # build recent y series aligned to hist
        y_wrist_series = np.array([y for (_, _, y) in hist])
        y_shoulder = shoulder_xy[1]

        elbow_angle = angle_deg(shoulder_xy, elbow_xy, wrist_xy)

        return self._wave_logic(
            hist=hist,
            shoulder_w=shoulder_w,
            y_wrist_series=y_wrist_series,
            y_shoulder=y_shoulder,
            elbow_angle=elbow_angle,
            now=now,
            min_cross=params["min_crossings"],
            amp_factor=params["amp_factor"],
            y_stability=params["y_stability"],
            elbow_min=params["elbow_min"],
            elbow_max=params["elbow_max"],
            cooldown=params["cooldown_sec"],
        )


def draw_label(img, text, xy, color=(0, 255, 0)):
    (x, y) = xy
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y - 4), font, scale, color, thickness, cv2.LINE_AA)

def process_stream(model_path: str,
                   source,
                   conf: float,
                   iou: float,
                   save_path: Optional[str],
                   show: bool,
                   params: dict):
    model = YOLO(model_path)

    # Prepare video writer if saving
    writer = None
    out_fps = 25
    out_size = None

    # Use built-in tracker to maintain IDs across frames
    stream = model.track(
        source=source,
        conf=conf,
        iou=iou,
        persist=True,
        stream=True,
        tracker="bytetrack.yaml",  # comes with ultralytics
        verbose=False
    )

    people_states: Dict[int, PersonState] = defaultdict(lambda: PersonState(window_sec=params["window_sec"]))

    print("[INFO] Press 'q' to quit.")
    last_frame_time = time.time()

    for result in stream:
        frame = result.orig_img.copy()
        now = time.time()

        if out_size is None:
            out_size = (frame.shape[1], frame.shape[0])
            if save_path:
                # Try to match input FPS if known
                if hasattr(result, "speed") and "fps" in result.__dict__:
                    out_fps = result.fps or out_fps
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(save_path, fourcc, out_fps, out_size)

        boxes = result.boxes
        ids = None
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.cpu().numpy().astype(int)
        kpts = result.keypoints

        if kpts is not None and len(kpts) > 0:
            kpts_xy = kpts.xy.cpu().numpy()         # (N, 17, 2)
            kpts_conf = None
            if hasattr(kpts, "conf") and kpts.conf is not None:
                kpts_conf = kpts.conf.cpu().numpy() # (N, 17)

            for i in range(kpts_xy.shape[0]):
                pid = int(ids[i]) if ids is not None and i < len(ids) else i
                xy = kpts_xy[i]
                confs = kpts_conf[i] if kpts_conf is not None else None

                # Draw skeleton/joints
                draw_skeleton(frame, xy, confs, kpt_thresh=params["kpt_conf"])

                # Landmarks we need
                l_sho, r_sho = xy[KPT["l_sho"]], xy[KPT["r_sho"]]
                l_elb, r_elb = xy[KPT["l_elb"]], xy[KPT["r_elb"]]
                l_wri, r_wri = xy[KPT["l_wri"]], xy[KPT["r_wri"]]

                # Confidence checks
                def ok(idx):
                    return (confs is None) or (confs[idx] >= params["kpt_conf"])

                if not (ok(KPT["l_sho"]) and ok(KPT["r_sho"])):
                    continue

                shoulder_w = float(np.linalg.norm(l_sho - r_sho))
                if shoulder_w < 10:  # too small / far person
                    continue

                # Angle overlays (for debugging/visualization)
                l_angle = angle_deg(l_sho, l_elb, l_wri) if ok(KPT["l_elb"]) and ok(KPT["l_wri"]) else float("nan")
                r_angle = angle_deg(r_sho, r_elb, r_wri) if ok(KPT["r_elb"]) and ok(KPT["r_wri"]) else float("nan")
                if np.isfinite(l_angle):
                    draw_label(frame, f"L-elbow: {int(l_angle)}°",
                               (int(l_elb[0]) - 30, int(l_elb[1]) - 12), (255, 255, 255))
                if np.isfinite(r_angle):
                    draw_label(frame, f"R-elbow: {int(r_angle)}°",
                               (int(r_elb[0]) - 30, int(r_elb[1]) - 12), (255, 255, 255))

                # Wave detection per hand
                ps = people_states[pid]
                waved_left = False
                waved_right = False

                if ok(KPT["l_elb"]) and ok(KPT["l_wri"]):
                    waved_left = ps.update_and_check(
                        hand="left",
                        wrist_xy=tuple(l_wri),
                        shoulder_xy=tuple(l_sho),
                        elbow_xy=tuple(l_elb),
                        shoulder_w=shoulder_w,
                        now=now,
                        params=params
                    )

                if ok(KPT["r_elb"]) and ok(KPT["r_wri"]):
                    waved_right = ps.update_and_check(
                        hand="right",
                        wrist_xy=tuple(r_wri),
                        shoulder_xy=tuple(r_sho),
                        elbow_xy=tuple(r_elb),
                        shoulder_w=shoulder_w,
                        now=now,
                        params=params
                    )

                # Draw bbox if available and label
                if boxes is not None and i < len(boxes.xyxy):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                    color = (0, 200, 0) if (waved_left or waved_right) else (80, 80, 80)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID {pid}"
                    if waved_left and waved_right:
                        label += "  WAVING (BOTH)"
                    elif waved_left:
                        label += "  WAVING (LEFT)"
                    elif waved_right:
                        label += "  WAVING (RIGHT)"
                    draw_label(frame, label, (x1 + 4, y1 + 22), (0, 255, 0) if (waved_left or waved_right) else (255, 255, 255))

                    if waved_left or waved_right:
                        print(f"[{time.strftime('%H:%M:%S')}] Person {pid} waving: {'LEFT' if waved_left else 'RIGHT'}")

        # Show / Save
        if show:
            cv2.imshow("Waving Hand Detector (YOLO Pose)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if writer is not None:
            writer.write(frame)

        last_frame_time = now

    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser(description="Wave detection using YOLO pose keypoints + joint angles")
    p.add_argument("--model", type=str, default="Fine_Tuned_model.pt", help="Path to YOLO pose model (.pt)")
    p.add_argument("--source", type=str, default="0",
                   help="Video source: integer webcam index (e.g., 0) or path/URL")
    p.add_argument("--conf", type=float, default=0.5, help="Confidence threshold for detections")
    p.add_argument("--iou", type=float, default=0.7, help="IOU threshold for tracking")
    p.add_argument("--save", type=str, default="", help="Optional output video path (e.g., out.mp4)")
    p.add_argument("--noshow", action="store_true", help="Disable live window display")
    # Tuning params
    p.add_argument("--window-sec", type=float, default=1.8, help="Time window for motion analysis")
    p.add_argument("--min-crossings", type=int, default=3, help="Min lateral crossings within window")
    p.add_argument("--amp-factor", type=float, default=0.35, help="Min lateral amplitude as factor of shoulder width")
    p.add_argument("--y-stability", type=float, default=0.25, help="Max vertical range as factor of shoulder width")
    p.add_argument("--elbow-min", type=float, default=40.0, help="Min elbow angle for a wave")
    p.add_argument("--elbow-max", type=float, default=170.0, help="Max elbow angle for a wave")
    p.add_argument("--cooldown-sec", type=float, default=1.0, help="Cooldown between wave events per person")
    p.add_argument("--kpt-conf", type=float, default=0.35, help="Min keypoint confidence to use")
    return p.parse_args()

def main():
    args = parse_args()

    # Parse numeric webcam index if simple integer string
    source = args.source
    if source.isdigit() and len(source) < 4:
        source = int(source)

    params = {
        "window_sec": args.window_sec,
        "min_crossings": args.min_crossings,
        "amp_factor": args.amp_factor,
        "y_stability": args.y_stability,
        "elbow_min": args.elbow_min,
        "elbow_max": args.elbow_max,
        "cooldown_sec": args.cooldown_sec,
        "kpt_conf": args.kpt_conf
    }

    process_stream(
        model_path=args.model,
        source=source,
        conf=args.conf,
        iou=args.iou,
        save_path=args.save if args.save else None,
        show=not args.noshow,
        params=params
    )

if __name__ == "__main__":
    main()
