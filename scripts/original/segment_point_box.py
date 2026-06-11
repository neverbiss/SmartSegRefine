import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def _save_visualization(image, mask, point_coords, point_labels, box_coords, vis_output_path):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)

    mask_bool = mask.astype(bool)
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[mask_bool] = np.array([30 / 255, 144 / 255, 255 / 255, 0.6], dtype=np.float32)
    ax.imshow(overlay)

    point_coords = np.asarray(point_coords)
    point_labels = np.asarray(point_labels)

    pos_points = point_coords[point_labels == 1]
    neg_points = point_coords[point_labels == 0]
    if len(pos_points) > 0:
        ax.scatter(
            pos_points[:, 0],
            pos_points[:, 1],
            color="green",
            marker="*",
            s=375,
            edgecolor="white",
            linewidth=1.25,
        )
    if len(neg_points) > 0:
        ax.scatter(
            neg_points[:, 0],
            neg_points[:, 1],
            color="red",
            marker="*",
            s=375,
            edgecolor="white",
            linewidth=1.25,
        )

    x0, y0 = box_coords[0], box_coords[1]
    w, h = box_coords[2] - box_coords[0], box_coords[3] - box_coords[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor="green", facecolor=(0, 0, 0, 0), lw=2))

    ax.axis("off")
    os.makedirs(os.path.dirname(vis_output_path) or ".", exist_ok=True)
    fig.savefig(vis_output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def segment_with_point_and_box_and_save(
    image_path,
    ckpt_path,
    output_path,
    point_coords,
    point_labels,
    box_coords,
    device=None,
    multimask_output=False,
    vis_output_path=None,
):
    """Load SAM3 model, segment with point+box prompts, and save one mask image."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    image = Image.open(image_path).convert("RGB")
    point_coords = np.asarray(point_coords, dtype=np.float32)
    point_labels = np.asarray(point_labels, dtype=np.int32)
    box_coords = np.asarray(box_coords, dtype=np.float32)

    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        enable_inst_interactivity=True,
        device=device,
    )
    model.eval()

    processor = Sam3Processor(model, device=device)
    inference_state = processor.set_image(image)

    masks, scores, _ = model.predict_inst(
        inference_state,
        point_coords=point_coords,
        point_labels=point_labels,
        box=box_coords,
        multimask_output=multimask_output,
    )

    if masks is None or len(masks) == 0:
        raise RuntimeError("No mask was produced by model.predict_inst")

    best_idx = int(np.argmax(scores)) if scores is not None and len(scores) > 0 else 0
    best_score = float(scores[best_idx]) if scores is not None and len(scores) > 0 else float("nan")

    best_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    Image.fromarray(best_mask).save(output_path)

    if vis_output_path is None:
        output_root, output_ext = os.path.splitext(output_path)
        output_ext = output_ext if output_ext else ".png"
        vis_output_path = f"{output_root}_vis{output_ext}"

    _save_visualization(
        image=image,
        mask=best_mask,
        point_coords=point_coords,
        point_labels=point_labels,
        box_coords=box_coords,
        vis_output_path=vis_output_path,
    )

    return {
        "saved_path": output_path,
        "vis_saved_path": vis_output_path,
        "score": best_score,
        "num_masks": int(len(masks)),
        "device": device,
    }


def main():
    # ====== 请在这里填写你的输入 ======
    image_path = "/mnt/sam3_interactive_refine/pictures/00041fde9149efdd/1_original.jpg"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_path = "/mnt/sam3_interactive_refine/test.png"
    # 若不填，默认与 output_path 同目录，文件名自动加 _vis
    vis_output_path = "/mnt/sam3_interactive_refine/test_vis.png"

    # point_coords = [[575, 750]]
    # point_labels = [0]
    point_coords = [[261, 432],[402, 423],[232, 404],[338, 432]]
    point_labels = [0,0,0,0]

    box_coords = [195, 201, 428, 587]

    device = None  # 可选: None / "cpu" / "cuda"
    multimask_output = False
    # ================================

    if len(point_coords) != len(point_labels):
        raise ValueError("point_coords count must match point_labels count")

    result = segment_with_point_and_box_and_save(
        image_path=image_path,
        ckpt_path=ckpt_path,
        output_path=output_path,
        point_coords=point_coords,
        point_labels=point_labels,
        box_coords=box_coords,
        device=device,
        multimask_output=multimask_output,
        vis_output_path=vis_output_path,
    )
    print(result)


if __name__ == "__main__":
    main()
