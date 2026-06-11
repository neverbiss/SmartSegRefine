import os
import csv
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


# ============================================================
# MaSS13K 配置
# ============================================================

PERSON_LABEL_ID = 1


# ============================================================
# 读取 GT 和预测 mask
# ============================================================

def read_gt_person_mask(gt_path: Path, person_label_id: int = PERSON_LABEL_ID) -> np.ndarray:
    """
    读取 MaSS13K GT annotation，转成 person 二值 mask。

    MaSS13K annotation 正常是单通道 label map:
        0 = background / others
        1 = person
        2 = building
        3 = tree
        4 = ground
        5 = sky
        6 = water

    返回:
        uint8 二值 mask，person=1, background=0
    """
    arr = np.array(Image.open(gt_path))

    # 正常情况：单通道 label id
    if arr.ndim == 2:
        return (arr == person_label_id).astype(np.uint8)

    # 兼容 RGB 可视化标签图：person 通常是红色 [255, 0, 0]
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3]
        person_mask = (
            (rgb[:, :, 0] == 255)
            & (rgb[:, :, 1] == 0)
            & (rgb[:, :, 2] == 0)
        )
        return person_mask.astype(np.uint8)

    raise ValueError(f"Unsupported GT mask shape: {arr.shape}, path={gt_path}")


def read_pred_binary_mask(pred_path: Path) -> np.ndarray:
    """
    读取 SAM3 输出的二值 mask。

    本脚本只读取：
        first_stage/first_stage_merged_mask.png
        final_merged_mask.png

    不读取：
        final_merged_mask_vis.png
    """
    arr = np.array(Image.open(pred_path))

    # 灰度 mask: 0/1 或 0/255
    if arr.ndim == 2:
        return (arr > 0).astype(np.uint8)

    # RGBA mask
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

        # 透明背景 mask，优先用 alpha
        if alpha.max() > 0 and alpha.min() == 0:
            return (alpha > 0).astype(np.uint8)

        return (rgb.max(axis=2) > 0).astype(np.uint8)

    # RGB mask: 黑底白色 / 黑底彩色 mask
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3]
        return (rgb.max(axis=2) > 0).astype(np.uint8)

    raise ValueError(f"Unsupported pred mask shape: {arr.shape}, path={pred_path}")


def resize_pred_to_gt(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    如果预测 mask 和 GT 尺寸不同，将预测 mask 用最近邻插值 resize 到 GT 尺寸。
    """
    if pred.shape == gt.shape:
        return pred.astype(np.uint8)

    h, w = gt.shape[:2]
    pred_resized = cv2.resize(
        pred.astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
    return (pred_resized > 0).astype(np.uint8)


# ============================================================
# 基础指标：IoU / mIoU / Dice / Precision / Recall / Pixel Acc
# ============================================================

def safe_div(numer: float, denom: float, empty_value: float = float("nan")) -> float:
    if denom == 0:
        return empty_value
    return float(numer) / float(denom)


def compute_binary_seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """
    pred / gt 都是 0/1 二值 mask。
    这里计算 person-vs-background 的二分类语义分割指标。
    """
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)

    tp = np.logical_and(pred_bool, gt_bool).sum()
    fp = np.logical_and(pred_bool, ~gt_bool).sum()
    fn = np.logical_and(~pred_bool, gt_bool).sum()
    tn = np.logical_and(~pred_bool, ~gt_bool).sum()

    iou_person = safe_div(tp, tp + fp + fn, empty_value=float("nan"))
    iou_background = safe_div(tn, tn + fp + fn, empty_value=float("nan"))

    miou = np.nanmean([iou_person, iou_background])

    dice_person = safe_div(2 * tp, 2 * tp + fp + fn, empty_value=float("nan"))
    precision = safe_div(tp, tp + fp, empty_value=0.0)
    recall = safe_div(tp, tp + fn, empty_value=0.0)
    pixel_acc = safe_div(tp + tn, tp + fp + fn + tn, empty_value=float("nan"))

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),

        "iou_person": float(iou_person),
        "iou_background": float(iou_background),
        "miou": float(miou),

        "dice_person": float(dice_person),
        "precision": float(precision),
        "recall": float(recall),
        "pixel_acc": float(pixel_acc),

        "pred_area": int(pred_bool.sum()),
        "gt_area": int(gt_bool.sum()),
    }


# ============================================================
# 边界指标：BIoU / Boundary F1
# ============================================================

def mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """
    将二值 mask 转成 boundary mask。

    dilation_ratio:
        边界宽度比例，默认 0.02。
        对高分辨率图像，0.02 会得到相对宽一些的边界。
        若想更严格，可以运行时设置 --boundary-dilation-ratio 0.01。
    """
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape[:2]

    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    img_diag = np.sqrt(h * h + w * w)
    dilation = max(1, int(round(dilation_ratio * img_diag)))

    kernel = np.ones((3, 3), dtype=np.uint8)

    pad = dilation
    padded = np.pad(
        mask,
        ((pad, pad), (pad, pad)),
        mode="constant",
        constant_values=0,
    )

    eroded = cv2.erode(padded, kernel, iterations=dilation)
    eroded = eroded[pad: pad + h, pad: pad + w]

    boundary = mask - eroded
    return (boundary > 0).astype(np.uint8)


def compute_boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """
    计算 person 类 Boundary IoU。
    """
    pred_b = mask_to_boundary(pred, dilation_ratio=dilation_ratio).astype(bool)
    gt_b = mask_to_boundary(gt, dilation_ratio=dilation_ratio).astype(bool)

    inter = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()

    if union == 0:
        return 1.0

    return float(inter) / float(union)


def compute_boundary_f1(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> dict:
    """
    计算 Boundary Precision / Recall / F1。

    做法：
      - 先提取 pred boundary 和 gt boundary
      - 将 gt boundary 膨胀后，统计 pred boundary 有多少落入容忍区域
      - 将 pred boundary 膨胀后，统计 gt boundary 有多少落入容忍区域
    """
    pred_b = mask_to_boundary(pred, dilation_ratio=dilation_ratio).astype(np.uint8)
    gt_b = mask_to_boundary(gt, dilation_ratio=dilation_ratio).astype(np.uint8)

    h, w = gt.shape[:2]
    img_diag = np.sqrt(h * h + w * w)
    dilation = max(1, int(round(dilation_ratio * img_diag)))

    kernel = np.ones((3, 3), dtype=np.uint8)

    pred_b_area = int(pred_b.sum())
    gt_b_area = int(gt_b.sum())

    if pred_b_area == 0 and gt_b_area == 0:
        return {
            "boundary_precision": 1.0,
            "boundary_recall": 1.0,
            "boundary_f1": 1.0,
        }

    if pred_b_area == 0 or gt_b_area == 0:
        return {
            "boundary_precision": 0.0,
            "boundary_recall": 0.0,
            "boundary_f1": 0.0,
        }

    gt_b_dilated = cv2.dilate(gt_b, kernel, iterations=dilation)
    pred_b_dilated = cv2.dilate(pred_b, kernel, iterations=dilation)

    matched_pred = np.logical_and(pred_b > 0, gt_b_dilated > 0).sum()
    matched_gt = np.logical_and(gt_b > 0, pred_b_dilated > 0).sum()

    boundary_precision = safe_div(matched_pred, pred_b_area, empty_value=0.0)
    boundary_recall = safe_div(matched_gt, gt_b_area, empty_value=0.0)

    boundary_f1 = safe_div(
        2 * boundary_precision * boundary_recall,
        boundary_precision + boundary_recall,
        empty_value=0.0,
    )

    return {
        "boundary_precision": float(boundary_precision),
        "boundary_recall": float(boundary_recall),
        "boundary_f1": float(boundary_f1),
    }


# ============================================================
# 路径匹配
# ============================================================

def find_gt_path(gt_dir: Path, case_id: str) -> Path | None:
    """
    根据 case 文件夹名寻找 GT annotation。

    例如：
      case_id:
        03110_b05_20230203_chengdu_id1909

      对应 GT:
        /mnt/sam3_interactive_refine/pictures/annotations/
        03110_b05_20230203_chengdu_id1909.png
    """
    candidates = [
        gt_dir / f"{case_id}.png",
        gt_dir / f"{case_id}.PNG",
    ]

    for p in candidates:
        if p.exists():
            return p

    return None


def evaluate_single_prediction(
    case_id: str,
    method: str,
    pred_path: Path,
    gt_path: Path,
    boundary_dilation_ratio: float,
) -> dict:
    """
    评估单个 prediction mask。
    """
    gt = read_gt_person_mask(gt_path)
    pred = read_pred_binary_mask(pred_path)
    pred = resize_pred_to_gt(pred, gt)

    basic_metrics = compute_binary_seg_metrics(pred, gt)

    biou_person = compute_boundary_iou(
        pred,
        gt,
        dilation_ratio=boundary_dilation_ratio,
    )

    boundary_f1_metrics = compute_boundary_f1(
        pred,
        gt,
        dilation_ratio=boundary_dilation_ratio,
    )

    row = {
        "case_id": case_id,
        "method": method,
        "pred_path": str(pred_path),
        "gt_path": str(gt_path),
        "height": int(gt.shape[0]),
        "width": int(gt.shape[1]),

        **basic_metrics,

        "biou_person": float(biou_person),
        **boundary_f1_metrics,
    }

    return row


# ============================================================
# CSV 工具
# ============================================================

def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        if fieldnames is None:
            fieldnames = []
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return

    if fieldnames is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_ignore_nan(values: list[float]) -> float:
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    if np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def make_summary(rows: list[dict], metric_cols: list[str]) -> list[dict]:
    """
    按 method 求平均。
    """
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["method"]].append(row)

    summary_rows = []

    for method, method_rows in grouped.items():
        out = {
            "method": method,
            "num_cases": len(method_rows),
        }

        for col in metric_cols:
            vals = []
            for r in method_rows:
                v = r.get(col, float("nan"))
                try:
                    vals.append(float(v))
                except Exception:
                    vals.append(float("nan"))
            out[col] = mean_ignore_nan(vals)

        summary_rows.append(out)

    summary_rows = sorted(summary_rows, key=lambda x: x["method"])
    return summary_rows


def make_improvement(rows: list[dict], metric_cols: list[str]) -> list[dict]:
    """
    生成 final - first_stage 的逐 case 提升表。
    只对同时存在 first_stage 和 final 的 case 计算。
    """
    by_case = defaultdict(dict)

    for row in rows:
        case_id = row["case_id"]
        method = row["method"]
        by_case[case_id][method] = row

    improvement_rows = []

    for case_id, methods in sorted(by_case.items()):
        if "first_stage" not in methods or "final" not in methods:
            continue

        first = methods["first_stage"]
        final = methods["final"]

        out = {"case_id": case_id}

        for col in metric_cols:
            first_v = float(first.get(col, float("nan")))
            final_v = float(final.get(col, float("nan")))

            out[f"{col}_first_stage"] = first_v
            out[f"{col}_final"] = final_v
            out[f"{col}_diff"] = final_v - first_v

        improvement_rows.append(out)

    return improvement_rows


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MaSS13K person masks: first_stage vs final."
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default="/mnt/sam3_interactive_refine/output_iter/pipeline_iter_mass13k_0512",
        help="pipeline_iter_mass13k_0512 输出根目录",
    )

    parser.add_argument(
        "--gt-dir",
        type=str,
        default="/mnt/sam3_interactive_refine/pictures/MaSS13K/annotations",
        help="MaSS13K GT annotations 目录",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="/mnt/sam3_interactive_refine/output_iter/pipeline_iter_mass13k_0512_eval",
        help="评估结果保存目录",
    )

    parser.add_argument(
        "--boundary-dilation-ratio",
        type=float,
        default=0.02,
        help="BIoU / Boundary F1 的边界宽度比例，默认 0.02",
    )

    args = parser.parse_args()

    output_root = Path(args.output_root)
    gt_dir = Path(args.gt_dir)
    save_dir = Path(args.save_dir)

    if not output_root.exists():
        raise FileNotFoundError(f"output_root not found: {output_root}")

    if not gt_dir.exists():
        raise FileNotFoundError(f"gt_dir not found: {gt_dir}")

    save_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted([p for p in output_root.iterdir() if p.is_dir()])

    print("=" * 100)
    print("Evaluate MaSS13K person segmentation")
    print(f"output_root: {output_root}")
    print(f"gt_dir:      {gt_dir}")
    print(f"save_dir:    {save_dir}")
    print(f"num cases:   {len(case_dirs)}")
    print(f"boundary_dilation_ratio: {args.boundary_dilation_ratio}")
    print("=" * 100)

    metric_rows = []
    missing_rows = []

    skipped_missing_final = 0

    for case_dir in tqdm(case_dirs, desc="Evaluating cases"):
        case_id = case_dir.name

        first_stage_mask_path = case_dir / "first_stage" / "first_stage_merged_mask.png"
        final_mask_path = case_dir / "final_merged_mask.png"

        # ------------------------------------------------------------
        # 0. 如果没有 final_merged_mask.png，直接略过整个 case
        # ------------------------------------------------------------
        if not final_mask_path.exists():
            skipped_missing_final += 1
            continue

        gt_path = find_gt_path(gt_dir, case_id)

        if gt_path is None:
            missing_rows.append({
                "case_id": case_id,
                "reason": "missing_gt",
                "expected_gt_path": str(gt_dir / f"{case_id}.png"),
            })
            continue

        # ------------------------------------------------------------
        # 1. first_stage
        # ------------------------------------------------------------
        if not first_stage_mask_path.exists():
            missing_rows.append({
                "case_id": case_id,
                "reason": "missing_first_stage_merged_mask",
                "expected_pred_path": str(first_stage_mask_path),
                "gt_path": str(gt_path),
            })
            continue

        try:
            row = evaluate_single_prediction(
                case_id=case_id,
                method="first_stage",
                pred_path=first_stage_mask_path,
                gt_path=gt_path,
                boundary_dilation_ratio=args.boundary_dilation_ratio,
            )
            metric_rows.append(row)
        except Exception as e:
            missing_rows.append({
                "case_id": case_id,
                "reason": f"first_stage_eval_error: {repr(e)}",
                "pred_path": str(first_stage_mask_path),
                "gt_path": str(gt_path),
            })
            continue

        # ------------------------------------------------------------
        # 2. final
        # 注意：这里只使用 final_merged_mask.png
        # 不使用 final_merged_mask_vis.png
        # ------------------------------------------------------------
        try:
            row = evaluate_single_prediction(
                case_id=case_id,
                method="final",
                pred_path=final_mask_path,
                gt_path=gt_path,
                boundary_dilation_ratio=args.boundary_dilation_ratio,
            )
            metric_rows.append(row)
        except Exception as e:
            missing_rows.append({
                "case_id": case_id,
                "reason": f"final_eval_error: {repr(e)}",
                "pred_path": str(final_mask_path),
                "gt_path": str(gt_path),
            })
            continue

    metric_cols = [
        "iou_person",
        "iou_background",
        "miou",
        "biou_person",
        "boundary_f1",
        "boundary_precision",
        "boundary_recall",
        "dice_person",
        "precision",
        "recall",
        "pixel_acc",
        "pred_area",
        "gt_area",
    ]

    metric_fieldnames = [
        "case_id",
        "method",
        "pred_path",
        "gt_path",
        "height",
        "width",
        "tp",
        "fp",
        "fn",
        "tn",
        "pred_area",
        "gt_area",
        "iou_person",
        "iou_background",
        "miou",
        "biou_person",
        "boundary_f1",
        "boundary_precision",
        "boundary_recall",
        "dice_person",
        "precision",
        "recall",
        "pixel_acc",
    ]

    per_case_csv = save_dir / "per_case_metrics_long.csv"
    summary_csv = save_dir / "summary_metrics.csv"
    improvement_csv = save_dir / "per_case_improvement_final_minus_first.csv"
    missing_csv = save_dir / "missing_or_error_cases.csv"

    write_csv(per_case_csv, metric_rows, fieldnames=metric_fieldnames)

    summary_rows = make_summary(metric_rows, metric_cols)
    summary_fieldnames = ["method", "num_cases"] + metric_cols
    write_csv(summary_csv, summary_rows, fieldnames=summary_fieldnames)

    improvement_rows = make_improvement(metric_rows, metric_cols)

    improvement_fieldnames = ["case_id"]
    for col in metric_cols:
        improvement_fieldnames.extend([
            f"{col}_first_stage",
            f"{col}_final",
            f"{col}_diff",
        ])

    write_csv(improvement_csv, improvement_rows, fieldnames=improvement_fieldnames)

    missing_fieldnames = [
        "case_id",
        "reason",
        "expected_gt_path",
        "expected_pred_path",
        "pred_path",
        "gt_path",
    ]
    write_csv(missing_csv, missing_rows, fieldnames=missing_fieldnames)

    print("\n" + "=" * 100)
    print("Evaluation finished.")
    print(f"Valid metric rows:       {len(metric_rows)}")
    print(f"Cases with improvements: {len(improvement_rows)}")
    print(f"Missing/error rows:      {len(missing_rows)}")
    print(f"Skipped missing final:   {skipped_missing_final}")
    print("-" * 100)
    print(f"Per-case metrics: {per_case_csv}")
    print(f"Summary metrics:  {summary_csv}")
    print(f"Improvement CSV:  {improvement_csv}")
    print(f"Missing/errors:   {missing_csv}")
    print("=" * 100)

    print("\nSummary:")
    for row in summary_rows:
        print("-" * 100)
        print(f"method: {row['method']}")
        print(f"num_cases: {row['num_cases']}")
        print(f"iou_person:       {row['iou_person']:.6f}")
        print(f"miou:             {row['miou']:.6f}")
        print(f"biou_person:      {row['biou_person']:.6f}")
        print(f"boundary_f1:      {row['boundary_f1']:.6f}")
        print(f"dice_person:      {row['dice_person']:.6f}")
        print(f"precision:        {row['precision']:.6f}")
        print(f"recall:           {row['recall']:.6f}")
        print(f"pixel_acc:        {row['pixel_acc']:.6f}")

    if improvement_rows:
        print("\nMean improvement: final - first_stage")
        print("-" * 100)

        for col in [
            "iou_person",
            "miou",
            "biou_person",
            "boundary_f1",
            "dice_person",
            "precision",
            "recall",
            "pixel_acc",
        ]:
            diff_key = f"{col}_diff"
            vals = [float(r[diff_key]) for r in improvement_rows]
            mean_diff = mean_ignore_nan(vals)
            print(f"{diff_key}: {mean_diff:.6f}")


if __name__ == "__main__":
    main()