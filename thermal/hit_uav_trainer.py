"""
HIT-UAV fine-tuning for the thermal person detector.

Run cell-by-cell in Google Colab. Cells are separated by `# %%` markers
(Colab/VS Code recognise these automatically).

Recipe:
  1. Start from your LLVIP-fine-tuned YOLOv8l weights.
  2. Continue fine-tuning on HIT-UAV (aerial drone thermal, 60-130 m altitude).
  3. Evaluate on both HIT-UAV test split and LLVIP test split.
     The LLVIP evaluation is the catastrophic-forgetting check: if recall
     drops by more than ~3 pp, lower the learning rate or train fewer epochs.
"""

# %% [markdown]
# ## Setup

# %%
# !pip install ultralytics kaggle pyyaml -q

import os, glob, yaml, shutil, subprocess
from pathlib import Path
import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## Upload your LLVIP-fine-tuned weights
#
# Upload the `best.pt` from your earlier LLVIP training run.

# %%
from google.colab import files
print("Upload your LLVIP-fine-tuned YOLOv8l weights (best.pt):")
uploaded = files.upload()
LLVIP_WEIGHTS = list(uploaded.keys())[0]
print(f"Starting from: {LLVIP_WEIGHTS}")

# %% [markdown]
# ## Download HIT-UAV via Kaggle
#
# Already in YOLO format — no conversion needed.
# Get an API token at https://www.kaggle.com/settings/account
# (Account -> Create New Token). The key prints hidden via getpass.

# %%
from getpass import getpass
os.environ["KAGGLE_USERNAME"] = input("Kaggle username: ").strip()
os.environ["KAGGLE_KEY"] = getpass("Kaggle API key (hidden): ").strip()

# Find the canonical HIT-UAV dataset ref (owner/slug)
search = subprocess.check_output(
    ["kaggle", "datasets", "list", "-s", "hituav-a-highaltitude-infrared-thermal-dataset"],
    text=True,
)
print(search)
# Take the first ref column from the search output
DATASET_REF = search.strip().splitlines()[2].split()[0]
print(f"Using dataset: {DATASET_REF}")

# Download and unzip
os.makedirs("/content/hituav", exist_ok=True)
subprocess.run(
    ["kaggle", "datasets", "download", "-d", DATASET_REF, "-p", "/content/hituav", "--unzip"],
    check=True,
)
# The dataset extracts to a `hit-uav/` subfolder
HITUAV_DIR = "/content/hituav/hit-uav"
assert os.path.isdir(HITUAV_DIR), f"Expected {HITUAV_DIR} to exist; check the unzip output above"
print(f"Downloaded HIT-UAV to: {HITUAV_DIR}")
print("Contents:", os.listdir(HITUAV_DIR))

# %% [markdown]
# ## Filter to person-only class
#
# HIT-UAV ships with 5 classes (Person, Car, Bicycle, OtherVehicle, DontCare).
# We strip everything except Person to match the LLVIP single-class setup.

# %%
def filter_to_person(labels_dir, person_class_id=0):
    """Keep only Person (class 0) labels; rewrite each .txt with class index 0."""
    if not os.path.isdir(labels_dir):
        return 0
    count = 0
    for label_file in glob.glob(f"{labels_dir}/**/*.txt", recursive=True):
        with open(label_file) as f:
            lines = f.readlines()
        kept = []
        for ln in lines:
            parts = ln.strip().split()
            if len(parts) >= 5 and int(float(parts[0])) == person_class_id:
                kept.append(" ".join(["0"] + parts[1:]) + "\n")
        with open(label_file, "w") as f:
            f.writelines(kept)
        count += 1
    return count

# Kaggle HIT-UAV layout: labels/{train,val,test}/*.txt
for split in ["train", "val", "test"]:
    n = filter_to_person(f"{HITUAV_DIR}/labels/{split}")
    print(f"Filtered {split}: {n} label files")

# Write a fresh single-class data.yaml (don't rely on whatever ships with the dataset)
yaml_path = f"{HITUAV_DIR}/data.yaml"
with open(yaml_path, "w") as f:
    yaml.safe_dump({
        "path": HITUAV_DIR,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": ["person"],
        "nc": 1,
    }, f)
print("data.yaml written for single-class person")

# %% [markdown]
# ## Fine-tune
#
# Low learning rate (1e-5) and short schedule (30 epochs) to avoid
# catastrophic forgetting of the LLVIP features. AdamW + cosine schedule.
# Hue and saturation augmentations are zeroed because thermal is grayscale.

# %%
from ultralytics import YOLO

model = YOLO(LLVIP_WEIGHTS)

results = model.train(
    data=f"{HITUAV_DIR}/data.yaml",
    epochs=50,
    imgsz=640,         # HIT-UAV native is 640x512; no gain from upscaling
    batch=16,
    lr0=1e-5,          # low: protect LLVIP features
    lrf=0.1,           # final LR multiplier
    patience=10,
    optimizer="AdamW",
    weight_decay=1e-2,
    cos_lr=True,
    hsv_h=0.0,         # no hue aug on thermal
    hsv_s=0.0,         # no sat aug on thermal
    hsv_v=0.3,         # mild brightness aug
    fliplr=0.5,
    flipud=0.5,        # top-down aerial: vertical flip is valid
    degrees=15,        # drones yaw/tilt
    mosaic=0.5,        # heavy mosaic destroys small aerial targets
    close_mosaic=10,   # disable mosaic for final 10 epochs
    seed=42,
    project="hituav_runs",
    name="llvip_to_hituav",
    save=True,
    plots=True,
)
BEST_WEIGHTS = str(Path(results.save_dir) / "weights" / "best.pt")
print(f"Best weights saved to: {BEST_WEIGHTS}")

# %% [markdown]
# ## Evaluate on HIT-UAV test split

# %%
model_final = YOLO(BEST_WEIGHTS)
hituav_test = model_final.val(
    data=f"{HITUAV_DIR}/data.yaml",
    split="test",
    conf=0.4,
    iou=0.5,
)
print()
print("=== HIT-UAV test split ===")
print(f"  Precision : {hituav_test.box.mp:.3f}")
print(f"  Recall    : {hituav_test.box.mr:.3f}")
print(f"  mAP@0.5   : {hituav_test.box.map50:.3f}")
print(f"  mAP@0.5:0.95 : {hituav_test.box.map:.3f}")

# %% [markdown]
# ## Catastrophic-forgetting check on LLVIP
#
# Upload your LLVIP `data.yaml` (or skip if not available).
# If LLVIP recall drops by more than about 3 pp from the LLVIP-only number
# (which was R=0.876 in your original run), back off: lower lr0 to 5e-6
# or reduce epochs to 20.

# %%
print("Upload your LLVIP data.yaml (or cancel to skip):")
try:
    llvip_yaml_upload = files.upload()
    LLVIP_YAML = list(llvip_yaml_upload.keys())[0]
    llvip_test = model_final.val(
        data=LLVIP_YAML,
        split="test",
        conf=0.4,
        iou=0.5,
    )
    print()
    print("=== LLVIP test split (after HIT-UAV fine-tune) ===")
    print(f"  Precision : {llvip_test.box.mp:.3f}")
    print(f"  Recall    : {llvip_test.box.mr:.3f}")
    print(f"  mAP@0.5   : {llvip_test.box.map50:.3f}")
    print()
    print("Compare against LLVIP-only baseline (your earlier numbers):")
    print("  P=0.813, R=0.876, mAP@0.5 ~= you reported 84.3 F1")
    drop = 0.876 - llvip_test.box.mr
    print(f"Recall drop on LLVIP: {drop*100:+.1f} pp")
    if drop > 0.03:
        print("WARNING: drop exceeds 3 pp. Consider lowering lr0 to 5e-6 or fewer epochs.")
    else:
        print("OK: LLVIP performance preserved within tolerance.")
except Exception as e:
    print(f"Skipped LLVIP eval: {e}")

# %% [markdown]
# ## Download the final weights

# %%
files.download(BEST_WEIGHTS)
print("Done. Use these weights as the thermal detector in the deployed pipeline.")
