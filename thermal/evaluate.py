#!/usr/bin/env python3
"""
Evaluate thermal detection model on LLVIP test set.
Computes precision, recall, F1, and mAP metrics.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
import numpy as np
from ultralytics import YOLO


def parse_xml_annotation(xml_path: Path) -> list[dict]:
    """Parse Pascal VOC XML annotation file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    boxes = []
    for obj in root.findall('object'):
        name = obj.find('name').text.lower()
        if name != 'person':
            continue

        bbox = obj.find('bndbox')
        box = {
            'xmin': int(bbox.find('xmin').text),
            'ymin': int(bbox.find('ymin').text),
            'xmax': int(bbox.find('xmax').text),
            'ymax': int(bbox.find('ymax').text),
        }
        boxes.append(box)

    return boxes


def compute_iou(box1: dict, box2: dict) -> float:
    """Compute Intersection over Union between two boxes."""
    x1 = max(box1['xmin'], box2['xmin'])
    y1 = max(box1['ymin'], box2['ymin'])
    x2 = min(box1['xmax'], box2['xmax'])
    y2 = min(box1['ymax'], box2['ymax'])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1['xmax'] - box1['xmin']) * (box1['ymax'] - box1['ymin'])
    area2 = (box2['xmax'] - box2['xmin']) * (box2['ymax'] - box2['ymin'])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def evaluate_image(gt_boxes: list, pred_boxes: list, pred_confs: list, iou_threshold: float = 0.5) -> dict:
    """
    Evaluate predictions for a single image.
    Returns TP, FP, FN counts and matched confidences.
    """
    matched_gt = set()
    matched_pred = set()

    # Sort predictions by confidence (highest first)
    sorted_indices = np.argsort(pred_confs)[::-1]

    tp_confs = []

    for pred_idx in sorted_indices:
        pred_box = pred_boxes[pred_idx]
        best_iou = 0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue

            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            matched_gt.add(best_gt_idx)
            matched_pred.add(pred_idx)
            tp_confs.append(pred_confs[pred_idx])

    tp = len(matched_pred)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tp_confs': tp_confs,
        'fp_confs': [pred_confs[i] for i in range(len(pred_boxes)) if i not in matched_pred],
        'num_gt': len(gt_boxes)
    }


def compute_ap(precisions: list, recalls: list) -> float:
    """Compute Average Precision using 11-point interpolation."""
    ap = 0
    for t in np.arange(0, 1.1, 0.1):
        precisions_at_recall = [p for p, r in zip(precisions, recalls) if r >= t]
        if precisions_at_recall:
            ap += max(precisions_at_recall)
    return ap / 11


def evaluate_model(
    model_path: str,
    images_dir: str,
    annotations_dir: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    max_images: int = None
):
    """
    Full evaluation of model on dataset.
    """
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    images_path = Path(images_dir)
    annot_path = Path(annotations_dir)

    # Get test images that have annotations
    test_images = []
    for img in sorted(images_path.glob("*.jpg")):
        xml_file = annot_path / f"{img.stem}.xml"
        if xml_file.exists():
            test_images.append((img, xml_file))

    if max_images:
        test_images = test_images[:max_images]

    print(f"Evaluating on {len(test_images)} images with annotations\n")

    # Collect all predictions and ground truths
    all_results = []
    all_confs = []
    all_labels = []  # 1 for TP, 0 for FP

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for img_path, xml_path in test_images:
        # Get ground truth
        gt_boxes = parse_xml_annotation(xml_path)
        total_gt += len(gt_boxes)

        # Get predictions
        results = model.predict(str(img_path), conf=conf_threshold, verbose=False)[0]

        pred_boxes = []
        pred_confs = []

        if len(results.boxes) > 0:
            for box, conf in zip(results.boxes.xyxy, results.boxes.conf):
                x1, y1, x2, y2 = box.tolist()
                pred_boxes.append({
                    'xmin': int(x1), 'ymin': int(y1),
                    'xmax': int(x2), 'ymax': int(y2)
                })
                pred_confs.append(float(conf))

        # Evaluate this image
        img_results = evaluate_image(gt_boxes, pred_boxes, pred_confs, iou_threshold)

        total_tp += img_results['tp']
        total_fp += img_results['fp']
        total_fn += img_results['fn']

        # Collect for AP calculation
        all_confs.extend(img_results['tp_confs'])
        all_labels.extend([1] * len(img_results['tp_confs']))
        all_confs.extend(img_results['fp_confs'])
        all_labels.extend([0] * len(img_results['fp_confs']))

    # Compute metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Compute AP (mAP for single class)
    if all_confs:
        sorted_indices = np.argsort(all_confs)[::-1]
        sorted_labels = [all_labels[i] for i in sorted_indices]

        precisions = []
        recalls = []
        tp_cumsum = 0
        fp_cumsum = 0

        for label in sorted_labels:
            if label == 1:
                tp_cumsum += 1
            else:
                fp_cumsum += 1

            prec = tp_cumsum / (tp_cumsum + fp_cumsum)
            rec = tp_cumsum / total_gt if total_gt > 0 else 0

            precisions.append(prec)
            recalls.append(rec)

        ap = compute_ap(precisions, recalls)
    else:
        ap = 0

    # Print results
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nDataset Statistics:")
    print(f"  Images evaluated:     {len(test_images)}")
    print(f"  Ground truth boxes:   {total_gt}")
    print(f"  Predicted boxes:      {total_tp + total_fp}")

    print(f"\nDetection Counts (IoU >= {iou_threshold}):")
    print(f"  True Positives (TP):  {total_tp}")
    print(f"  False Positives (FP): {total_fp}")
    print(f"  False Negatives (FN): {total_fn}")

    print(f"\nMetrics:")
    print(f"  Precision:            {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:               {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1 Score:             {f1:.4f} ({f1*100:.2f}%)")
    print(f"  AP@{iou_threshold}:              {ap:.4f} ({ap*100:.2f}%)")

    print("=" * 60)

    # Also compute at different IoU thresholds
    print(f"\nAP at different IoU thresholds:")
    for iou_t in [0.5, 0.75]:
        total_tp_t = 0
        total_fp_t = 0
        all_confs_t = []
        all_labels_t = []

        for img_path, xml_path in test_images:
            gt_boxes = parse_xml_annotation(xml_path)
            results = model.predict(str(img_path), conf=conf_threshold, verbose=False)[0]

            pred_boxes = []
            pred_confs = []
            if len(results.boxes) > 0:
                for box, conf in zip(results.boxes.xyxy, results.boxes.conf):
                    x1, y1, x2, y2 = box.tolist()
                    pred_boxes.append({
                        'xmin': int(x1), 'ymin': int(y1),
                        'xmax': int(x2), 'ymax': int(y2)
                    })
                    pred_confs.append(float(conf))

            img_results = evaluate_image(gt_boxes, pred_boxes, pred_confs, iou_t)
            all_confs_t.extend(img_results['tp_confs'])
            all_labels_t.extend([1] * len(img_results['tp_confs']))
            all_confs_t.extend(img_results['fp_confs'])
            all_labels_t.extend([0] * len(img_results['fp_confs']))

        if all_confs_t:
            sorted_indices = np.argsort(all_confs_t)[::-1]
            sorted_labels = [all_labels_t[i] for i in sorted_indices]
            precisions = []
            recalls = []
            tp_cumsum = 0
            fp_cumsum = 0
            for label in sorted_labels:
                if label == 1:
                    tp_cumsum += 1
                else:
                    fp_cumsum += 1
                precisions.append(tp_cumsum / (tp_cumsum + fp_cumsum))
                recalls.append(tp_cumsum / total_gt if total_gt > 0 else 0)
            ap_t = compute_ap(precisions, recalls)
        else:
            ap_t = 0

        print(f"  AP@{iou_t}:              {ap_t:.4f} ({ap_t*100:.2f}%)")

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'ap50': ap,
        'total_gt': total_gt,
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate thermal model")
    parser.add_argument("--model", default="models/best_thermal.pt", help="Model path")
    parser.add_argument("--images", default="LLVIP/infrared/test", help="Test images directory")
    parser.add_argument("--annotations", default="LLVIP/Annotations", help="Annotations directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--max-images", type=int, default=None, help="Max images to evaluate")

    args = parser.parse_args()

    evaluate_model(
        args.model,
        args.images,
        args.annotations,
        args.conf,
        args.iou,
        args.max_images
    )
