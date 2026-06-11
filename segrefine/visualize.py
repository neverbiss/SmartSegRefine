"""
Visualization tool for VLM evaluation results.

Reads answer.json from case directories and draws instance bboxes,
correction points (positive/negative), and issue boxes onto the
SAM3 visualization images.
"""

import json
import os
from typing import Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

# Color scheme
INSTANCE_COLORS = ["#FF9F1C", "#2EC4B6", "#E94560"]  # orange / teal / red-pink
POS_COLOR = "#00FF7F"
NEG_COLOR = "#FF4444"
BOX_COLOR = "#1E90FF"
FONT_SIZE = 9
MARKER_SIZE = 160


def visualize_case(case_dir: str, output_name: str = "visualization_result.png"):
    """Visualize VLM evaluation results for a single case directory.

    Reads answer.json and draws on the SAM3 visualization image
    (4_vis_sam3.jpg or 5_vis_sam3.jpg).

    Args:
        case_dir: Path to the case directory containing answer.json.
        output_name: Output filename for the visualization.
    """
    json_path = os.path.join(case_dir, "answer.json")
    if not os.path.exists(json_path):
        print(f"Skip {case_dir}: answer.json not found")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Find background image
    bg_path = None
    for name in ["4_vis_sam3.jpg", "5_vis_sam3.jpg", "1_original.jpg"]:
        candidate = os.path.join(case_dir, name)
        if os.path.exists(candidate):
            bg_path = candidate
            break
    if bg_path is None:
        print(f"Skip {case_dir}: no background image found")
        return

    bg = np.array(Image.open(bg_path).convert("RGB"))
    img_h, img_w = bg.shape[:2]

    # Coordinate mapping
    meta_size = data.get("image_size", {})
    ann_w = meta_size.get("W", img_w)
    ann_h = meta_size.get("H", img_h)
    sx = img_w / ann_w if ann_w else 1.0
    sy = img_h / ann_h if ann_h else 1.0

    def map_xy(x, y):
        return x * sx, y * sy

    def map_box(x1, y1, x2, y2):
        return x1 * sx, y1 * sy, x2 * sx, y2 * sy

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    fig.patch.set_facecolor("#1a1a2e")
    ax.imshow(bg)
    ax.axis("off")
    ax.set_facecolor("#1a1a2e")

    grade_colors = {
        "A": "#2ecc71", "B": "#f1c40f", "C": "#e67e22",
        "D": "#e74c3c", "F": "#8e44ad",
    }

    legend_instance = []
    drawn_points = 0
    drawn_boxes = 0

    for inst in data.get("instances", []):
        iid = inst["instance_id"]
        role = inst.get("role", "unknown")
        grade = inst.get("grade", "?")
        ic = INSTANCE_COLORS[iid % len(INSTANCE_COLORS)]
        gc = grade_colors.get(grade, "white")

        # Instance bbox
        ib = inst.get("instance_bbox", {})
        if ib:
            bx1, by1, bx2, by2 = map_box(ib["x1"], ib["y1"], ib["x2"], ib["y2"])
            bw, bh = bx2 - bx1, by2 - by1
            ax.add_patch(mpatches.FancyBboxPatch(
                (bx1, by1), bw, bh, boxstyle="square,pad=0",
                linewidth=2, edgecolor=ic, facecolor="none", zorder=3,
            ))
            ax.text(bx1 + 3, by1 + 2, f"[{iid}] {role}",
                    color="white", fontsize=FONT_SIZE, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc=ic, ec="none", alpha=0.85))
            ax.text(bx1 + bw - 3, by1 + 2, f"Grade: {grade}",
                    color=gc, fontsize=FONT_SIZE, fontweight="bold", ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#1a1a2e", ec=gc, lw=1.2, alpha=0.85))

        # Issues
        for issue in inst.get("issues", []):
            itype = issue.get("type", "issue")

            for pt in issue.get("points", []):
                label = pt.get("label", "negative")
                is_positive = (label == "positive")
                marker = "*" if is_positive else "X"
                color = POS_COLOR if is_positive else NEG_COLOR
                size = MARKER_SIZE if is_positive else MARKER_SIZE - 40
                tag = "pos" if is_positive else "neg"
                px, py = map_xy(pt["x"], pt["y"])

                ax.scatter(px, py, c=color, marker=marker, s=size,
                           edgecolors="white", linewidths=1, zorder=7)
                ax.annotate(f"[{iid}] {tag}", xy=(px, py), xytext=(8, 6),
                            textcoords="offset points", fontsize=FONT_SIZE - 1,
                            color=color, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec="none", alpha=0.7))
                drawn_points += 1

            for box in issue.get("boxes", []):
                x1, y1, x2, y2 = map_box(box["x1"], box["y1"], box["x2"], box["y2"])
                pw, ph = x2 - x1, y2 - y1
                ax.add_patch(mpatches.FancyBboxPatch(
                    (x1, y1), pw, ph, boxstyle="square,pad=0",
                    linewidth=2, edgecolor=BOX_COLOR, facecolor=BOX_COLOR, alpha=0.10, zorder=4,
                ))
                ax.add_patch(mpatches.FancyBboxPatch(
                    (x1, y1), pw, ph, boxstyle="square,pad=0",
                    linewidth=2, edgecolor=BOX_COLOR, facecolor="none", linestyle="--", zorder=5,
                ))
                drawn_boxes += 1

        legend_instance.append(
            mpatches.Patch(color=ic, label=f"[{iid}] {role}  (Grade {grade})")
        )

    # Legend
    legend_symbols = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=POS_COLOR,
               markersize=10, label="Positive point", linestyle="None"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=NEG_COLOR,
               markersize=9, label="Negative point", linestyle="None"),
        mpatches.Patch(facecolor="none", edgecolor=BOX_COLOR,
                       linestyle="--", linewidth=1.5, label="Issue box"),
    ]
    ax.legend(handles=legend_instance + legend_symbols, loc="upper left",
              fontsize=9, facecolor="#2d2d44", edgecolor="white",
              labelcolor="white", framealpha=0.90)

    n = data.get("num_instances", len(data.get("instances", [])))
    ax.set_title(f"Multi-Instance Mask Evaluation  ({n} instances)",
                 color="white", fontsize=14, fontweight="bold", pad=10)

    out_path = os.path.join(case_dir, output_name)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out_path} (points={drawn_points}, boxes={drawn_boxes})")


def visualize_batch(pictures_root: str, output_name: str = "visualization_result.png"):
    """Visualize all case directories under a root folder.

    Args:
        pictures_root: Root directory containing case subdirectories.
        output_name: Output filename for each visualization.
    """
    if not os.path.isdir(pictures_root):
        print(f"Error: directory not found: {pictures_root}")
        return

    subdirs = sorted([
        os.path.join(pictures_root, d)
        for d in os.listdir(pictures_root)
        if os.path.isdir(os.path.join(pictures_root, d))
    ])

    for case_dir in subdirs:
        print(f"\n=== Visualizing {case_dir} ===")
        try:
            visualize_case(case_dir, output_name)
        except Exception as e:
            print(f"Failed {case_dir}: {e}")
