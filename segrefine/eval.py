"""
Evaluation metrics for person segmentation.

Computes IoU, mIoU, Boundary IoU, Boundary F1, Dice, Precision, Recall,
and Pixel Accuracy for comparing predicted masks against ground truth.
"""

import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


def safe_div(numer: float, denom: float, empty_value: float = float("nan")) -> float:
    if denom == 0:
        return empty_value
    return float(numer) / float(denom)


def mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """Convert binary mask to boundary mask."""
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape[:2]
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    img_diag = np.sqrt(h * h + w * w)
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    kernel = np.ones((3, 3), dtype=np.uint8)
    pad = dilation
    padded = np.pad(mask, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    eroded = cv2.erode(padded, kernel, iterations=dilation)
    eroded = eroded[pad : pad + h, pad : pad + w]
    return (mask - eroded > 0).astype(np.uint8)


def compute_binary_seg_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict:
    """Compute binary segmentation metrics (person vs background)."""
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)

    tp = np.logical_and(pred_bool, gt_bool).sum()
    fp = np.logical_and(pred_bool, ~gt_bool).sum()
    fn = np.logical_and(~pred_bool, gt_bool).sum()
    tn = np.logical_and(~pred_bool, ~gt_bool).sum()

    iou_person = safe_div(tp, tp + fp + fn)
    iou_bg = safe_div(tn, tn + fp + fn)
    miou = np.nanmean([iou_person, iou_bg])
    dice = safe_div(2 * tp, 2 * tp + fp + fn)
    precision = safe_div(tp, tp + fp, empty_value=0.0)
    recall = safe_div(tp, tp + fn, empty_value=0.0)
    pixel_acc = safe_div(tp + tn, tp + fp + fn + tn)

    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "iou_person": float(iou_person), "iou_background": float(iou_bg),
        "miou": float(miou), "dice_person": float(dice),
        "precision": float(precision), "recall": float(recall),
        "pixel_acc": float(pixel_acc),
        "pred_area": int(pred_bool.sum()), "gt_area": int(gt_bool.sum()),
    }


def compute_boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Compute Boundary IoU for the person class."""
    pred_b = mask_to_boundary(pred, dilation_ratio).astype(bool)
    gt_b = mask_to_boundary(gt, dilation_ratio).astype(bool)
    inter = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    return 1.0 if union == 0 else float(inter) / float(union)


def compute_boundary_f1(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> Dict:
    """Compute Boundary Precision, Recall, and F1."""
    pred_b = mask_to_boundary(pred, dilation_ratio).astype(np.uint8)
    gt_b = mask_to_boundary(gt, dilation_ratio).astype(np.uint8)

    pred_area = int(pred_b.sum())
    gt_area = int(gt_b.sum())

    if pred_area == 0 and gt_area == 0:
        return {"boundary_precision": 1.0, "boundary_recall": 1.0, "boundary_f1": 1.0}
    if pred_area == 0 or gt_area == 0:
        return {"boundary_precision": 0.0, "boundary_recall": 0.0, "boundary_f1": 0.0}

    h, w = gt.shape[:2]
    img_diag = np.sqrt(h * h + w * w)
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    kernel = np.ones((3, 3), dtype=np.uint8)

    gt_b_dilated = cv2.dilate(gt_b, kernel, iterations=dilation)
    pred_b_dilated = cv2.dilate(pred_b, kernel, iterations=dilation)

    matched_pred = np.logical_and(pred_b > 0, gt_b_dilated > 0).sum()
    matched_gt = np.logical_and(gt_b > 0, pred_b_dilated > 0).sum()

    bp = safe_div(matched_pred, pred_area, empty_value=0.0)
    br = safe_div(matched_gt, gt_area, empty_value=0.0)
    bf1 = safe_div(2 * bp * br, bp + br, empty_value=0.0)

    return {"boundary_precision": float(bp), "boundary_recall": float(br), "boundary_f1": float(bf1)}


def read_gt_person_mask(gt_path: str, person_label_id: int = 1) -> np.ndarray:
    """Read ground truth mask and convert to binary person mask."""
    arr = np.array(Image.open(gt_path))
    if arr.ndim == 2:
        return (arr == person_label_id).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return ((arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)).astype(np.uint8)
    raise ValueError(f"Unsupported GT mask shape: {arr.shape}")


def read_pred_binary_mask(pred_path: str) -> np.ndarray:
    """Read predicted mask and convert to binary."""
    arr = np.array(Image.open(pred_path))
    if arr.ndim == 2:
        return (arr > 0).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        if alpha.max() > 0 and alpha.min() == 0:
            return (alpha > 0).astype(np.uint8)
        return (arr[:, :, :3].max(axis=2) > 0).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return (arr[:, :, :3].max(axis=2) > 0).astype(np.uint8)
    raise ValueError(f"Unsupported pred mask shape: {arr.shape}")


def evaluate_mask(pred_path: str, gt_path: str, boundary_dilation_ratio: float = 0.02) -> Dict:
    """Evaluate a single predicted mask against ground truth."""
    gt = read_gt_person_mask(gt_path)
    pred = read_pred_binary_mask(pred_path)

    # Resize pred to GT if needed
    if pred.shape != gt.shape:
        h, w = gt.shape[:2]
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        pred = (pred > 0).astype(np.uint8)

    metrics = compute_binary_seg_metrics(pred, gt)
    metrics["biou_person"] = compute_boundary_iou(pred, gt, boundary_dilation_ratio)
    metrics.update(compute_boundary_f1(pred, gt, boundary_dilation_ratio))
    return metrics


def write_csv(path: str, rows: List[Dict], fieldnames: Optional[List[str]] = None):
    """Write rows to a CSV file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames or [])
            writer.writeheader()
        return
    if fieldnames is None:
        seen = set()
        fieldnames = []
        for row in rows:
            for k in row:
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
