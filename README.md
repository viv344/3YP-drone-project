# Computer vision for a multi-drone flood search-and-rescue system

The computer vision code from our Oxford 3rd-year engineering group project (3YP, Team D, 2026). The project designed a fleet of drones for flood response, using the 2024 Valencia DANA floods as a case study. A surveillance VTOL aircraft, a heavy-lift delivery hexacopter and a relay aircraft work together.

I led the computer vision part. The drones stream RGB and thermal video to a ground station, which:

1. **finds survivors** in the water and tracks them across frames, including people waving for help,
2. **chooses safe landing and drop zones** for the delivery drone, and
3. **maps the flooded area** onto an interactive map for ground crews.

![SAHI comparison](docs/figures/sahi_comparison.png)
*Left: full-frame YOLOv8 misses the survivor isolated in the floodwater. Right: with SAHI tiling the same survivor is detected.*

## Results

| Module | Metric (test set) | Off-the-shelf | This work |
|---|---|---|---|
| Person detection | mAP@0.5 (SAR-in-Floods) | 0.38 (COCO weights) | **0.71** |
| Person detection | Recall (SAR-in-Floods) | 0.74 (no SAHI) | **0.88** (SAHI) |
| Thermal, street level | Recall (LLVIP) | 48.7% (COCO) | **87.6%** |
| Low-light detection | Recall (LLVIP, low light) | 49.7% (RGB only) | **92.3%** (RGB + thermal fused) |
| Terrain segmentation | mIoU (FloodNet) | 0.29 (ADE20K) | **0.61** |

The two-stage thermal detector reaches 72.6% recall on HIT-UAV aerial imagery, a harder overhead test. The de-rainer reaches 24 dB PSNR on Raindrop validation. On one RTX 4090 the full surveillance branch runs in about 250 ms per 4K frame and uses about 3.8 GB of VRAM.

## Pipeline

```
Drone (RGB + thermal) ──► Ground station ──► De-rain ──┬──► YOLOv8l + SAHI ──► ByteTrack ──► Hand-wave detection ──► Survivor tracks (GPS, ID, stationary flag)
                                                       │                       ▲ thermal YOLOv8 fusion
                                                       └──► Depth ──► Segmentation ──► Water detection ──► Landing-zone scoring ──► Ranked drop zones
                                                                                              └──► Flood mapping ──► Interactive flood map
```

## Repository layout

| Folder | What it does | Report section |
|---|---|---|
| [`survivor_detection/`](survivor_detection) | `detect_sahi.py`: YOLOv8 with SAHI tiling (640 px tiles, 0.25 overlap) for people who are small in the frame at altitude. `track_bytetrack.py`: ByteTrack tracking that keeps a stable ID and a stationary flag through occlusions. `hand_wave.py`: distress-wave detection from YOLOv8-pose wrist keypoints, normalised by shoulder width, using a 1.8 s window and five geometric rules. No gesture training data is needed. | Survivor Detection, SAHI, Hand Wave Gesture Recognition |
| [`thermal/`](thermal) | Two-stage thermal person detector: YOLOv8l fine-tuned on LLVIP (`train_thermal.py`), then on HIT-UAV aerial thermal images (`hit_uav_trainer.py`). `main_thermal.py` runs it live on video or RTSP. `evaluate.py` gives recall and precision. | Thermal Detection |
| [`derain/`](derain) | A U-Net de-rainer that removes raindrops from the lens before detection. Includes the model, the training script and inference. | De-Raining Pre-Processing |
| [`landing_zone/`](landing_zone) | `pipeline.py` combines Depth Anything V2 (anchored to the drone's altitude and corrected for camera tilt) and a flatness score (`depth.py`, `flatness.py`), SegFormer terrain segmentation (`segmentation.py`) and a four-signal water detector (`water_detector.py`). It ranks drop zones with connected components and a sliding window. | Depth, Terrain Segmentation, Water Detection, Landing Site Ranking |
| [`flood_mapping/`](flood_mapping) | `finetune_floodnet_segformer.ipynb` fine-tunes SegFormer on FloodNet. `map_overlay.py` georeferences detected water using DJI XMP metadata (altitude, gimbal yaw) and writes an interactive Folium map. | Flood Mapping |

## Running it

```bash
pip install -r requirements.txt

# Survivor detection with SAHI on a video
python survivor_detection/detect_sahi.py --source flood_video.mp4 --model <weights.pt> --view

# Tracking and hand-wave detection
python survivor_detection/track_bytetrack.py --source flood_video.mp4 --model <weights.pt>
python survivor_detection/hand_wave.py --source 0 --model yolov8m-pose.pt

# Rank landing zones in an aerial image taken at 50 m
python landing_zone/pipeline.py --input aerial.jpg --altitude 50

# Flood map from geotagged DJI images
python flood_mapping/map_overlay.py dji_images/*.JPG --output output/flood_map.html
```

The training scripts (`thermal/train_thermal.py`, `thermal/hit_uav_trainer.py`, `derain/train_derainer.py`) were written for Google Colab GPUs and use Colab paths and `!` shell cells. The fine-tuned weights are not in the repo because they are too large.

## Context

This is my part of a group report. The airframe, control, path-planning and communications sections were written by teammates and are not included here.
