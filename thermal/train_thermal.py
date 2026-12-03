#!/usr/bin/env python3
"""
Fine-tune YOLOv8 on Thermal Dataset
Run this in Google Colab with GPU for faster training.

Colab Setup:
    !pip install ultralytics
    !git clone <your-repo> or upload this file

Recommended Datasets (see download instructions below):
    1. FLIR ADAS - Free thermal driving dataset
    2. LLVIP - Visible-infrared paired pedestrian dataset
    3. KAIST - Multispectral pedestrian detection
"""

from ultralytics import YOLO
from pathlib import Path
import argparse


def create_dataset_yaml(data_dir: str, output_path: str = "thermal_dataset.yaml"):
    """
    Create a YOLO dataset configuration file.

    Expected directory structure:
        data_dir/
            images/
                train/
                val/
            labels/
                train/
                val/
    """
    yaml_content = f"""# Thermal Person Detection Dataset
path: {data_dir}
train: images/train
val: images/val

# Class names
names:
  0: person
"""

    with open(output_path, "w") as f:
        f.write(yaml_content)

    print(f"Created dataset config: {output_path}")
    return output_path


def train(
    data_yaml: str,
    model_size: str = "n",
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    device: str = "0",
    project: str = "thermal_training",
    name: str = "thermal_person"
):
    """
    Fine-tune YOLO on thermal data.

    Args:
        data_yaml: Path to dataset YAML config
        model_size: YOLO model size (n, s, m, l, x)
        epochs: Number of training epochs
        batch_size: Batch size (reduce if OOM)
        img_size: Input image size
        device: Training device ('0' for GPU, 'cpu' for CPU)
        project: Output project directory
        name: Experiment name
    """
    # Load pretrained model
    model_name = f"yolov8{model_size}.pt"
    model = YOLO(model_name)

    print(f"Starting training...")
    print(f"  Base model: {model_name}")
    print(f"  Dataset: {data_yaml}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Device: {device}")

    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        project=project,
        name=name,
        # Augmentation settings good for thermal
        hsv_h=0.0,  # No hue augmentation for thermal
        hsv_s=0.0,  # No saturation augmentation
        hsv_v=0.3,  # Some brightness variation
        degrees=10,  # Slight rotation
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.1,
        # Training settings
        patience=20,
        save=True,
        plots=True,
    )

    # Export best model
    best_model_path = Path(project) / name / "weights" / "best.pt"
    print(f"\nTraining complete!")
    print(f"Best model saved to: {best_model_path}")

    return best_model_path


def validate(model_path: str, data_yaml: str, device: str = "0"):
    """Validate a trained model."""
    model = YOLO(model_path)
    results = model.val(data=data_yaml, device=device)
    return results


# ==============================================================================
# DATASET DOWNLOAD INSTRUCTIONS
# ==============================================================================

DATASET_INFO = """
=============================================================================
RECOMMENDED THERMAL DATASETS FOR FINE-TUNING
=============================================================================

1. FLIR ADAS Dataset (FREE - Recommended to start)
   - 14,452 thermal images with annotations
   - Includes pedestrians, vehicles, bicycles
   - Download: https://www.flir.com/oem/adas/adas-dataset-form/
   - After download, filter for 'person' class only

2. LLVIP Dataset (FREE - High quality)
   - 15,488 visible-infrared image pairs
   - Focused on pedestrians
   - Download: https://bupt-ai-cz.github.io/LLVIP/
   - Paper: https://arxiv.org/abs/2108.10831

3. KAIST Multispectral Pedestrian Dataset (FREE)
   - 95,000 color-thermal pairs
   - Day and night pedestrian detection
   - Download: https://soonminhwang.github.io/rgbt-ped-detection/

4. CVC-14 Pedestrian Dataset (FREE)
   - Thermal pedestrian detection focused
   - Day and night sequences
   - Download: http://adas.cvc.uab.es/elektra/enigma-portfolio/cvc-14-visible-fir-day-night-pedestrian-sequence-dataset/

=============================================================================
PREPARING DATA FOR TRAINING
=============================================================================

Your dataset should be in YOLO format:
    data/
        images/
            train/
                image001.jpg
                image002.jpg
            val/
                image101.jpg
        labels/
            train/
                image001.txt  # Same name as image
                image002.txt
            val/
                image101.txt

Label format (one line per object):
    <class_id> <x_center> <y_center> <width> <height>

Example (person = class 0):
    0 0.5 0.5 0.2 0.4

Use these tools to convert datasets:
    - FLIR: https://github.com/datasetconverters/flir-yolo
    - Roboflow: https://roboflow.com (upload & export as YOLOv8)

=============================================================================
QUICK START IN GOOGLE COLAB
=============================================================================

# 1. Setup
!pip install ultralytics

# 2. Mount Google Drive (to save models)
from google.colab import drive
drive.mount('/content/drive')

# 3. Upload or download your dataset
# Option A: Upload manually to Colab
# Option B: Download from URL
!wget <dataset_url>
!unzip dataset.zip -d /content/data

# 4. Create dataset config
from train_thermal import create_dataset_yaml
create_dataset_yaml("/content/data", "thermal.yaml")

# 5. Train
from train_thermal import train
train(
    data_yaml="thermal.yaml",
    model_size="s",      # small model, good balance
    epochs=100,
    batch_size=16,       # reduce to 8 if OOM
    device="0"           # GPU
)

# 6. Copy best model to Drive
!cp thermal_training/thermal_person/weights/best.pt /content/drive/MyDrive/

=============================================================================
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO on thermal data")

    parser.add_argument("--data", help="Path to dataset YAML or directory")
    parser.add_argument("--model-size", default="s", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--info", action="store_true", help="Show dataset info and exit")

    args = parser.parse_args()

    if args.info or not args.data:
        print(DATASET_INFO)
    else:
        # Check if data is a directory or yaml file
        data_path = Path(args.data)
        if data_path.is_dir():
            yaml_path = create_dataset_yaml(str(data_path))
        else:
            yaml_path = args.data

        train(
            data_yaml=yaml_path,
            model_size=args.model_size,
            epochs=args.epochs,
            batch_size=args.batch,
            device=args.device
        )
