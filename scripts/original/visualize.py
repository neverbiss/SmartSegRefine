import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from PIL import Image

BASE_DIR = "/mnt/sam3_interactive_refine"
if not os.path.isdir(BASE_DIR):
    BASE_DIR = "/mnt/sam3_interactive_refine"
PICTURES_ROOT = os.path.join(BASE_DIR, "pictures")

# ── 每个 instance 的专属颜色 ─────────────────────────────────────────────────
INSTANCE_COLORS = ["#FF9F1C", "#2EC4B6", "#E94560"]   # orange / teal / red-pink
POS_COLOR  = "#00FF7F"
NEG_COLOR  = "#FF4444"
BOX_COLOR  = "#1E90FF"
FONT_SIZE  = 9
MARKER_SIZE = 160

def visualize_one(case_dir: str):
    json_path = os.path.join(case_dir, "answer.json")
    if not os.path.exists(json_path):
        print(f"Skip {case_dir}: answer.json not found")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bg_path = os.path.join(case_dir, "4_vis_sam3.jpg")
    if not os.path.exists(bg_path):
        bg_path = os.path.join(case_dir, "5_vis_sam3.jpg")
    if not os.path.exists(bg_path):
        print(f"Skip {case_dir}: 4_vis_sam3.jpg / 5_vis_sam3.jpg not found")
        return

    bg = np.array(Image.open(bg_path).convert("RGB"))
    img_h, img_w = bg.shape[:2]

    # answer.json 里的坐标基于 image_size，若与背景图尺寸不一致则按比例缩放
    meta_size = data.get("image_size", {})
    ann_w = meta_size.get("W", img_w)
    ann_h = meta_size.get("H", img_h)
    sx = img_w / ann_w if ann_w else 1.0
    sy = img_h / ann_h if ann_h else 1.0

    def map_xy(x, y):
        return x * sx, y * sy

    def map_box(x1, y1, x2, y2):
        mx1, my1 = map_xy(x1, y1)
        mx2, my2 = map_xy(x2, y2)
        return mx1, my1, mx2, my2

    # ── 单张画布 ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    fig.patch.set_facecolor("#1a1a2e")
    ax.imshow(bg)
    ax.axis("off")
    ax.set_facecolor("#1a1a2e")

    grade_colors = {"A": "#2ecc71", "B": "#f1c40f", "C": "#e67e22", "D": "#e74c3c", "F": "#8e44ad"}

    legend_instance = []
    drawn_points = 0
    drawn_boxes = 0

    for inst in data["instances"]:
        iid   = inst["instance_id"]
        role  = inst["role"]
        grade = inst["grade"]
        ic    = INSTANCE_COLORS[iid % len(INSTANCE_COLORS)]
        gc    = grade_colors.get(grade, "white")

        # ── Instance bbox ─────────────────────────────────────────────────────
        ib = inst["instance_bbox"]
        bx1, by1, bx2, by2 = map_box(ib["x1"], ib["y1"], ib["x2"], ib["y2"])
        bx, by = bx1, by1
        bw, bh = bx2 - bx1, by2 - by1
        ax.add_patch(mpatches.FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="square,pad=0",
            linewidth=2, edgecolor=ic, facecolor="none",
            linestyle="-", zorder=3,
        ))
        # Role + Grade 标签（贴在 bbox 左上角）
        ax.text(bx + 3, by + 2, f"[{iid}] {role}",
                color="white", fontsize=FONT_SIZE, fontweight="bold",
                va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc=ic, ec="none", alpha=0.85))
        ax.text(bx + bw - 3, by + 2, f"Grade: {grade}",
                color=gc, fontsize=FONT_SIZE, fontweight="bold",
                ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="#1a1a2e", ec=gc, lw=1.2, alpha=0.85))

        # ── Issues: points & boxes ───────────────────────────────────────────
        for issue in inst.get("issues", []):
            itype = issue.get("type", "issue")

            # points 来自 issue.points，按 label 区分正负点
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
                ax.annotate(f"[{iid}] {tag}", xy=(px, py),
                            xytext=(8, 6), textcoords="offset points",
                            fontsize=FONT_SIZE - 1, color=color, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec="none", alpha=0.7))
                drawn_points += 1

            # boxes 来自 issue.boxes
            for box in issue.get("boxes", []):
                x1, y1, x2, y2 = map_box(box["x1"], box["y1"], box["x2"], box["y2"])
                px, py = x1, y1
                pw, ph = x2 - x1, y2 - y1
                ax.add_patch(mpatches.FancyBboxPatch(
                    (px, py), pw, ph, boxstyle="square,pad=0",
                    linewidth=2, edgecolor=BOX_COLOR, facecolor=BOX_COLOR,
                    alpha=0.10, zorder=4,
                ))
                ax.add_patch(mpatches.FancyBboxPatch(
                    (px, py), pw, ph, boxstyle="square,pad=0",
                    linewidth=2, edgecolor=BOX_COLOR, facecolor="none",
                    linestyle="--", zorder=5,
                ))
                ax.text(px + 2, py + ph - 2, f"[{iid}] {itype} box",
                        color=BOX_COLOR, fontsize=FONT_SIZE - 1, fontweight="bold",
                        va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec="none", alpha=0.7))
                drawn_boxes += 1

        legend_instance.append(
            mpatches.Patch(color=ic, label=f"[{iid}] {role}  (Grade {grade})")
        )

    # ── 图例 ──────────────────────────────────────────────────────────────────
    legend_symbols = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=POS_COLOR,
               markersize=10, label="Positive point", linestyle="None"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=NEG_COLOR,
               markersize=9, label="Negative point", linestyle="None"),
        mpatches.Patch(facecolor="none", edgecolor=BOX_COLOR,
                 linestyle="--", linewidth=1.5, label="Issue box"),
    ]
    all_handles = legend_instance + legend_symbols
    ax.legend(handles=all_handles, loc="upper left",
              fontsize=9, facecolor="#2d2d44", edgecolor="white",
              labelcolor="white", framealpha=0.90)

    # ── 标题 ─────────────────────────────────────────────────────────────────
    n = data.get("num_instances", len(data["instances"]))
    ax.set_title(f"Multi-Instance Mask Evaluation  ({n} instances)",
                 color="white", fontsize=14, fontweight="bold", pad=10)

    out_path = os.path.join(case_dir, "visualization_result5.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved: {out_path}")
    print(f"Drawn points: {drawn_points}, boxes: {drawn_boxes}, scale: ({sx:.3f}, {sy:.3f})")
    plt.close()


def main():
    if not os.path.isdir(PICTURES_ROOT):
        print(f"Error: pictures root not found: {PICTURES_ROOT}")
        return

    subdirs = [
        os.path.join(PICTURES_ROOT, d)
        for d in sorted(os.listdir(PICTURES_ROOT))
        if os.path.isdir(os.path.join(PICTURES_ROOT, d))
    ]
    if not subdirs:
        print(f"No subfolders found under {PICTURES_ROOT}")
        return

    for case_dir in subdirs:
        print(f"\n=== Visualizing {case_dir} ===")
        try:
            visualize_one(case_dir)
        except Exception as e:
            print(f"Failed {case_dir}: {e}")


if __name__ == "__main__":
    main()
