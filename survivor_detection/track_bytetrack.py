
#!/usr/bin/env python3
"""
track_bytetrack.py
----------------------------------------
Purpose: Make it *as good as possible* for aerial SAR over water using Ultralytics ByteTrack.
Behavior: Once a person is CONFIRMED, the system keeps following them (predicts through short
dropouts, preserves a stable global ID across ByteTrack ID flips near occlusion/edges).

Key ideas
- Always use Ultralytics ByteTrack (model.track with persist=True).
- Maintain our own "global IDs" and map ByteTrack IDs -> global IDs.
- Once confirmed (>= --confirm-hits), we keep drawing & predicting for up to --pred-max-misses frames.
- Prediction: constant-velocity; box/center use EMA smoothing.
- Optional size prior from GSD to reject tiny water glints.
- Trails: draw motion history for situational awareness.
- Tuned ByteTrack params written to a local YAML (override via CLI).

Requires:
  pip install ultralytics opencv-python numpy

Example:
  python track_bytetrack.py \
    --source drone_footage.mp4 \
    --model yolov8n.pt \
    --det-conf 0.2 --confirm-hits 2 \
    --pred-max-misses 90 --trail-len 32 \
    --size-prior-min-factor 0.25 \
    --save-video out_follow.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None
    print("[WARN] Ultralytics not available. Install with: pip install ultralytics")


# ------------------------------- Camera Model ---------------------------------
@dataclass
class CameraConfig:
    altitude_m: float = 100.0
    tilt_deg: float = 10.0
    heading_deg: float = 0.0
    sensor_w_mm: float = 6.4
    sensor_h_mm: float = 4.8
    focal_mm: float = 4.5
    image_w: Optional[int] = None
    image_h: Optional[int] = None

    def gsd(self) -> Tuple[float, float]:
        assert self.image_w and self.image_h, "image_w/h required for GSD"
        fx_px = (self.focal_mm / self.sensor_w_mm) * self.image_w
        fy_px = (self.focal_mm / self.sensor_h_mm) * self.image_h
        gsd_x = self.altitude_m / fx_px
        gsd_y = self.altitude_m / fy_px
        tilt = math.radians(self.tilt_deg)
        scale = 1.0 / max(0.5, math.cos(tilt))
        return gsd_x * scale, gsd_y * scale

    def pixels_to_local_m(self, u: float, v: float) -> Tuple[float, float]:
        assert self.image_w and self.image_h
        cx, cy = self.image_w/2.0, self.image_h/2.0
        gsdx, gsdy = self.gsd()
        dx, dy = (u - cx) * gsdx, (v - cy) * gsdy
        ex, ny = dx, -dy
        yaw = math.radians(self.heading_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        return ex * c - ny * s, ex * s + ny * c


# ----------------------------- Track Structures -------------------------------
@dataclass
class Track:
    gid: int                              # Global, stable ID (our own)
    bt_id: Optional[int] = None           # ByteTrack-assigned ID seen most recently
    last_update: float = field(default_factory=time.time)
    hits: int = 0
    misses: int = 0
    confirmed: bool = False
    suspected: bool = False               # for stranded heuristic
    label: str = ""

    # Geometry
    last_box: Optional[np.ndarray] = None # smoothed box (xyxy)
    positions: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=64))
    vx: float = 0.0
    vy: float = 0.0
    score_ema: float = 0.0

    # Visuals
    color: Tuple[int, int, int] = (0, 255, 0)


@dataclass
class RescueHeuristics:
    stationary_seconds: float = 8.0
    motion_px_threshold: float = 8.0
    min_confidence: float = 0.15

    def is_stationary(self, trk: Track) -> bool:
        if len(trk.positions) < 10:
            return False
        steps = [math.hypot(trk.positions[i][0]-trk.positions[i-1][0],
                            trk.positions[i][1]-trk.positions[i-1][1])
                 for i in range(1, len(trk.positions))]
        if not steps:
            return False
        return (sum(steps) / len(steps)) < self.motion_px_threshold


EARTH_R_M = 6371000.0
def en_to_latlon(lat0: float, lon0: float, east_m: float, north_m: float) -> Tuple[float, float]:
    dlat = (north_m / EARTH_R_M) * (180.0 / math.pi)
    dlon = (east_m / (EARTH_R_M * math.cos(math.radians(lat0)))) * (180.0 / math.pi)
    return lat0 + dlat, lon0 + dlon


# ------------------------------ Utility funcs ---------------------------------
def _box_center(xyxy: np.ndarray) -> Tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)

def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0.0, ix2-ix1), max(0.0, iy2-iy1)
    inter = iw*ih
    ua = max(1e-6, (ax2-ax1)*(ay2-ay1))
    ub = max(1e-6, (bx2-bx1)*(by2-by1))
    return float(inter / (ua + ub - inter + 1e-6))

def _ema(prev: float, val: float, a: float) -> float:
    return a*float(val) + (1.0-a)*float(prev)

def _smooth_box(prev: Optional[np.ndarray], cur: np.ndarray, a: float) -> np.ndarray:
    if prev is None:
        return cur.astype(float)
    return a * cur.astype(float) + (1.0 - a) * prev.astype(float)

def _hash_color(gid: int) -> Tuple[int, int, int]:
    np.random.seed(gid * 9973)
    return tuple(int(c) for c in np.random.randint(60, 255, size=3))


# ------------------------------- Main App -------------------------------------
class AerialRescueDetector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cfg = CameraConfig(
            altitude_m=args.altitude_m, tilt_deg=args.tilt_deg, heading_deg=args.heading_deg,
            sensor_w_mm=args.sensor_w_mm, sensor_h_mm=args.sensor_h_mm, focal_mm=args.focal_mm
        )
        self.model = YOLO(args.model) if YOLO is not None else None

        # Create tuned ByteTrack YAML if not provided
        self.tracker_yaml_path = args.tracker_yaml or self._write_tracker_yaml(
            track_high=args.bt_high, track_low=args.bt_low, new_track=args.bt_new,
            match_thresh=args.bt_match, track_buffer=args.bt_buffer, min_box_area=args.bt_min_area
        )

        self.heur = RescueHeuristics(
            stationary_seconds=args.stationary_s,
            motion_px_threshold=args.motion_px,
            min_confidence=args.det_conf,
        )

        # Global track registry + ByteTrack ID mapping
        self.next_gid = 1
        self.tracks: Dict[int, Track] = {}            # gid -> Track
        self.bt2gid: Dict[int, int] = {}              # ByteTrack id -> global id

        self.writer = None
        self.alerts: List[dict] = []
        self._expected_person_px_cache: Optional[float] = None

    # -------------------- ByteTrack YAML writer --------------------
    def _write_tracker_yaml(self, *, track_high: float, track_low: float, new_track: float,
                            match_thresh: float, track_buffer: int, min_box_area: float) -> str:
        yaml_text = f"""# Auto-generated ByteTrack config for Ultralytics
tracker_type: bytetrack
track_high_thresh: {track_high}
track_low_thresh: {track_low}
new_track_thresh: {new_track}
match_thresh: {match_thresh}
track_buffer: {track_buffer}
min_box_area: {min_box_area}
fuse_score: True
mot20: False
"""
        path = os.path.join(os.path.dirname(__file__) if '__file__' in globals() else '.', "bytetrack_follow.yaml")
        with open(path, "w") as f:
            f.write(yaml_text)
        return path

    # -------------------------- Size prior --------------------------
    def expected_person_px(self) -> float:
        if self._expected_person_px_cache is None:
            if not (self.cfg.image_h and self.cfg.image_w):
                return 1.0
            _, gsdy = self.cfg.gsd()
            self._expected_person_px_cache = max(1.0, float(self.args.person_h_m / max(1e-6, gsdy)))
        return self._expected_person_px_cache

    def size_prior_ok(self, xyxy: np.ndarray) -> bool:
        if self.args.size_prior_min_factor <= 0:
            return True
        h = float(xyxy[3]-xyxy[1]); exp_h = self.expected_person_px()
        return h >= (self.args.size_prior_min_factor * exp_h)

    # -------------------------- Video I/O ---------------------------
    def _init_video(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        if not self.cfg.image_w:
            self.cfg.image_w, self.cfg.image_h = int(w), int(h)
        if self.args.save_video and self.writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.args.save_video, fourcc, self.args.fps_out or 25.0, (w, h))

    def _draw_hud(self, frame: np.ndarray):
        gsdx, gsdy = self.cfg.gsd()
        txt = (f"Alt {self.cfg.altitude_m:.0f}m  Tilt {self.cfg.tilt_deg:.0f}°  Head {self.cfg.heading_deg:.0f}°  "
               f"GSD~{gsdx:.2f}x{gsdy:.2f} m/px  exp_person≈{self.expected_person_px():.0f}px")
        cv2.rectangle(frame, (10,10), (10 + 11*len(txt), 40), (0,0,0), -1)
        cv2.putText(frame, txt, (15,33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

    def _resize_for_display(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        if self.args.display_scale and self.args.display_scale > 0:
            s = float(self.args.display_scale)
            if s == 1.0: return frame, 1.0
            return cv2.resize(frame, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA), s
        max_w, max_h = int(self.args.display_max_width), int(self.args.display_max_height)
        s = min(max_w/float(w), max_h/float(h), 1.0)
        if s < 1.0:
            return cv2.resize(frame, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA), s
        return frame, 1.0

    # ---------------------------- Alerts ---------------------------
    def _record_alert(self, trk: Track, status: str):
        if trk.last_box is None:
            return
        cx, cy = _box_center(trk.last_box)
        east_m, north_m = self.cfg.pixels_to_local_m(cx, cy)
        alert = {"time": time.time(), "track_id": trk.gid, "status": status,
                 "pixel": {"u": float(cx), "v": float(cy)},
                 "local_m": {"east": float(east_m), "north": float(north_m)}}
        if self.args.origin_lat is not None and self.args.origin_lon is not None:
            lat, lon = en_to_latlon(self.args.origin_lat, self.args.origin_lon, east_m, north_m)
            alert["latlon"] = {"lat": lat, "lon": lon}
        self.alerts.append(alert)

    def _maybe_flag_tracks(self):
        now = time.time()
        for trk in self.tracks.values():
            if self.heur.is_stationary(trk):
                if not trk.suspected:
                    trk.suspected = True; trk.label = "POSSIBLE STRANDED"
            else:
                trk.suspected = False; trk.label = ""

    # ---------------------- Global ID management -------------------
    def _new_track(self, bt_id: int, xyxy: np.ndarray, conf: float) -> Track:
        gid = self.next_gid; self.next_gid += 1
        trk = Track(gid=gid, bt_id=bt_id, hits=1, misses=0,
                    last_box=xyxy.astype(float), score_ema=conf, color=_hash_color(gid))
        cx, cy = _box_center(xyxy); trk.positions.append((cx, cy))
        self.tracks[gid] = trk
        self.bt2gid[bt_id] = gid
        return trk

    def _bind_bt_to_gid(self, bt_id: int, gid: int):
        # Remove any existing mapping of this bt_id
        if bt_id in self.bt2gid and self.bt2gid[bt_id] != gid:
            # shouldn't happen often; ensure uniqueness
            pass
        self.bt2gid[bt_id] = gid
        self.tracks[gid].bt_id = bt_id

    def _predict_track(self, trk: Track):
        if trk.last_box is None or len(trk.positions) == 0:
            return
        if len(trk.positions) >= 2:
            (x2, y2) = trk.positions[-1]
            (x1, y1) = trk.positions[-2]
            trk.vx, trk.vy = (x2 - x1), (y2 - y1)
        dx, dy = trk.vx, trk.vy
        trk.last_box = trk.last_box + np.array([dx, dy, dx, dy], dtype=float)
        cx, cy = _box_center(trk.last_box)
        trk.positions.append((cx, cy))

    def _handover_to_global(self, bt_id: int, xyxy: np.ndarray) -> Optional[int]:
        """If a new ByteTrack ID appears, try to attach it to an existing *lost* confirmed track
        whose predicted box overlaps strongly, preserving the stable global ID."""
        best_gid, best_score = None, -1.0
        for gid, trk in self.tracks.items():
            if trk.bt_id == bt_id:
                return gid  # already bound
            # consider only tracks that are confirmed and currently missing
            if not trk.confirmed or trk.misses == 0 or trk.last_box is None:
                continue
            # use IoU primarily, fallback to center distance
            iou = _iou(trk.last_box, xyxy)
            if iou > best_score:
                best_score = iou; best_gid = gid
        if best_gid is not None and best_score >= self.args.handover_iou:
            self._bind_bt_to_gid(bt_id, best_gid)
            return best_gid
        return None

    # ------------------------------ Run loop -----------------------
    def run(self):
        if self.model is None:
            raise RuntimeError("Ultralytics is not installed. Run: pip install ultralytics")

        cap = cv2.VideoCapture(0 if self.args.source is None else self.args.source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open source: {self.args.source}")

        warmup = True
        last_alert_dump = time.time()

        try:
            cv2.namedWindow("AerialRescueDetector", cv2.WINDOW_NORMAL)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if warmup:
                    self._init_video(frame)
                    warmup = False

                # --- ByteTrack (people only) ---
                results = self.model.track(
                    frame,
                    conf=self.args.det_conf,
                    classes=[0],
                    persist=True,
                    verbose=False,
                    tracker=self.tracker_yaml_path,
                )

                dets = []  # (bt_id, xyxy, conf)
                for r in results:
                    if r.boxes is None:
                        continue
                    for b in r.boxes:
                        bt_id = int(b.id[0].item()) if getattr(b, "id", None) is not None else None
                        if bt_id is None:
                            continue
                        conf = float(b.conf[0].item()) if b.conf is not None else 0.0
                        xyxy = b.xyxy[0].cpu().numpy()
                        if self.args.size_prior_min_factor > 0 and not self.size_prior_ok(xyxy):
                            continue
                        dets.append((bt_id, xyxy, conf))

                now = time.time()
                seen_gids = set()
                seen_bt_ids = set()

                # 1) Update by direct mapping first
                for bt_id, xyxy, conf in dets:
                    if bt_id in self.bt2gid:
                        gid = self.bt2gid[bt_id]
                        trk = self.tracks.get(gid)
                        if trk is None:
                            # stale mapping; create anew
                            trk = self._new_track(bt_id, xyxy, conf)
                        trk.last_update = now
                        trk.hits += 1
                        trk.misses = 0
                        trk.score_ema = _ema(trk.score_ema, conf, self.args.ema_alpha)
                        trk.last_box = _smooth_box(trk.last_box, xyxy.astype(float), self.args.smooth_box_alpha)
                        cx, cy = _box_center(trk.last_box); trk.positions.append((cx, cy))
                        if not trk.confirmed and trk.hits >= self.args.confirm_hits:
                            trk.confirmed = True
                        seen_gids.add(gid); seen_bt_ids.add(bt_id)

                # 2) Attach new bt_ids to existing *lost confirmed* tracks (handover)
                for bt_id, xyxy, conf in dets:
                    if bt_id in seen_bt_ids:
                        continue
                    gid = self._handover_to_global(bt_id, xyxy)
                    if gid is not None:
                        trk = self.tracks[gid]
                        trk.last_update = now
                        trk.hits += 1
                        trk.misses = 0
                        trk.score_ema = _ema(trk.score_ema, conf, self.args.ema_alpha)
                        trk.last_box = _smooth_box(trk.last_box, xyxy.astype(float), self.args.smooth_box_alpha)
                        cx, cy = _box_center(trk.last_box); trk.positions.append((cx, cy))
                        trk.confirmed = True
                        seen_gids.add(gid); seen_bt_ids.add(bt_id)

                # 3) Create brand new tracks for remaining bt_ids
                for bt_id, xyxy, conf in dets:
                    if bt_id in seen_bt_ids:
                        continue
                    trk = self._new_track(bt_id, xyxy, conf)
                    if trk.hits >= self.args.confirm_hits:
                        trk.confirmed = True
                    seen_gids.add(trk.gid); seen_bt_ids.add(bt_id)

                # 4) Handle missing tracks: predict forward; remove if too stale
                for gid, trk in list(self.tracks.items()):
                    if gid in seen_gids:
                        continue
                    trk.misses += 1
                    if trk.confirmed and trk.misses <= self.args.pred_max_misses:
                        self._predict_track(trk)  # keep following!
                    if (not trk.confirmed and trk.misses > max(10, self.args.confirm_hits * 3)) or \
                       (trk.confirmed and trk.misses > self.args.pred_max_misses):
                        # drop mapping
                        if trk.bt_id is not None and trk.bt_id in self.bt2gid and self.bt2gid[trk.bt_id] == gid:
                            del self.bt2gid[trk.bt_id]
                        del self.tracks[gid]

                # --- Heuristics (stationary -> stranded) ---
                self._maybe_flag_tracks()

                # --- Overlay ---
                self._overlay(frame)

                # Save/preview
                if self.writer is not None:
                    self.writer.write(frame)
                disp, _ = self._resize_for_display(frame)
                cv2.imshow("AerialRescueDetector", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break

        finally:
            cap.release()
            if self.writer is not None:
                self.writer.release()
            cv2.destroyAllWindows()
            # outputs
            if self.args.alerts_csv:
                import csv
                with open(self.args.alerts_csv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["time","track_id","status","pixel","local_m","latlon"])
                    w.writeheader(); [w.writerow(a) for a in self.alerts]
            if self.args.alerts_geojson:
                feats = []
                for a in self.alerts:
                    if "latlon" not in a: continue
                    feats.append({"type":"Feature",
                                  "geometry":{"type":"Point","coordinates":[a["latlon"]["lon"], a["latlon"]["lat"]]},
                                  "properties":{k:v for k,v in a.items() if k!="latlon"}})
                with open(self.args.alerts_geojson, "w") as f:
                    json.dump({"type":"FeatureCollection","features":feats}, f, indent=2)

    # ------------------------------ Overlay ------------------------
    def _overlay(self, frame: np.ndarray):
        # HUD
        self._draw_hud(frame)
        # Draw each confirmed track (and optionally candidates if --show-candidates)
        for trk in self.tracks.values():
            if not trk.confirmed and not self.args.show_candidates:
                continue
            if trk.last_box is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in trk.last_box]
            color = trk.color if trk.misses == 0 else (128, 128, 128)  # gray if predicted
            thick = 2 if trk.confirmed else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            east_m, north_m = self.cfg.pixels_to_local_m(cx, cy)
            tag = f"ID {trk.gid}  {east_m:+.0f}E {north_m:+.0f}N m"
            if trk.misses > 0:
                tag += f"  [predict x{trk.misses}]"
            if trk.suspected:
                tag += "  POSSIBLE STRANDED"
            cv2.putText(frame, tag, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 3, color, -1)

            # Trails
            if self.args.trail_len > 1 and len(trk.positions) >= 2:
                pts = np.array([[int(px), int(py)] for (px, py) in list(trk.positions)[-self.args.trail_len:]], dtype=np.int32)
                for i in range(1, len(pts)):
                    cv2.line(frame, tuple(pts[i-1]), tuple(pts[i]), color, 2)

# --------------------------------- CLI ----------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aerial Rescue Detector - ByteTrack follow mode")
    p.add_argument("--source", type=str, default=None, help="Video path or camera index (omit for webcam)")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="Ultralytics model weights")

    # Camera
    p.add_argument("--altitude-m", type=float, default=100.0, dest="altitude_m")
    p.add_argument("--tilt-deg", type=float, default=10.0, dest="tilt_deg")
    p.add_argument("--heading-deg", type=float, default=0.0, dest="heading_deg")
    p.add_argument("--sensor-w-mm", type=float, default=6.4, dest="sensor_w_mm")
    p.add_argument("--sensor-h-mm", type=float, default=4.8, dest="sensor_h_mm")
    p.add_argument("--focal-mm", type=float, default=4.5, dest="focal_mm")

    # Geo (optional)
    p.add_argument("--origin-lat", type=float, default=None)
    p.add_argument("--origin-lon", type=float, default=None)

    # Detection / smoothing
    p.add_argument("--det-conf", type=float, default=0.2, help="Detector threshold (ByteTrack handles association)")
    p.add_argument("--smooth-box-alpha", type=float, default=0.6, help="EMA alpha for box smoothing [0..1]")
    p.add_argument("--ema-alpha", type=float, default=0.5, help="EMA alpha for per-track confidence [0..1]")

    # Confirmation & persistence
    p.add_argument("--confirm-hits", type=int, default=2, help="Frames required to confirm a person")
    p.add_argument("--pred-max-misses", type=int, default=90, help="Keep predicting this many frames after loss")
    p.add_argument("--trail-len", type=int, default=32, help="How many recent centers to draw as a trail")
    p.add_argument("--show-candidates", action="store_true", help="Also draw unconfirmed tracks")

    # ByteTrack tuning (used to auto-write a tracker yaml unless --tracker-yaml is provided)
    p.add_argument("--bt-high", type=float, default=0.6, help="track_high_thresh")
    p.add_argument("--bt-low", type=float, default=0.1, help="track_low_thresh")
    p.add_argument("--bt-new", type=float, default=0.3, help="new_track_thresh")
    p.add_argument("--bt-match", type=float, default=0.8, help="match_thresh")
    p.add_argument("--bt-buffer", type=int, default=90, help="track_buffer (frames to keep memory)")
    p.add_argument("--bt-min-area", type=float, default=0.0, help="min_box_area for filtering")
    p.add_argument("--tracker-yaml", type=str, default=None, help="Path to a custom ByteTrack YAML")

    # Handover logic (bind new ByteTrack IDs to old global IDs after occlusion)
    p.add_argument("--handover-iou", type=float, default=0.5, help="IoU threshold to re-bind a new bt_id to an old gid")

    # Heuristics / alerts
    p.add_argument("--stationary-s", type=float, default=8.0, dest="stationary_s",
                   help="Seconds of low motion to flag as possible stranded")
    p.add_argument("--motion-px", type=float, default=8.0, dest="motion_px",
                   help="Avg pixel step below this = stationary")
    p.add_argument("--alert-cadence-s", type=float, default=5.0,
                   help="Write a new alert for an active suspected track every N seconds")
    p.add_argument("--alerts-csv", type=str, default=None)
    p.add_argument("--alerts-geojson", type=str, default=None)

    # Size prior
    p.add_argument("--person-h-m", type=float, default=1.7, dest="person_h_m")
    p.add_argument("--size-prior-min-factor", type=float, default=0.25,
                   help="Require box height >= this * expected person height in pixels (0=disable)")

    # Output
    p.add_argument("--save-video", type=str, default=None)
    p.add_argument("--fps-out", type=float, default=None)

    # Display
    p.add_argument("--display-max-width", type=int, default=1280)
    p.add_argument("--display-max-height", type=int, default=720)
    p.add_argument("--display-scale", type=float, default=None)

    return p

def main():
    args = build_argparser().parse_args()
    app = AerialRescueDetector(args)
    app.run()

if __name__ == "__main__":
    main()
