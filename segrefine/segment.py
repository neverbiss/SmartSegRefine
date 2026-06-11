"""
SAM3 segmentation with point, box, and mask prompts.

Provides a unified interface for SAM3 interactive segmentation
using various prompt combinations.
"""

import os
import sys
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

_sam3_code_path = os.environ.get("SAM3_CODE_PATH", "/mnt/sam3-code")
if _sam3_code_path not in sys.path:
    sys.path.insert(0, _sam3_code_path)

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def prepare_mask_input(mask_path: str, mask_size: int = 288, strength: float = 10.0) -> np.ndarray:
    """Convert a binary mask PNG to SAM3's mask_input format.

    Args:
        mask_path: Path to binary mask image.
        mask_size: Target size (SAM3 uses 288 = 4 * 72).
        strength: Logit amplitude for foreground/background.

    Returns:
        (1, mask_size, mask_size) float32 array.
    """
    mask_img = Image.open(mask_path).convert("L")
    mask_img = mask_img.resize((mask_size, mask_size), Image.NEAREST)
    mask_np = np.array(mask_img)
    mask_bin = mask_np > 127
    return np.where(mask_bin, float(strength), -float(strength)).astype(np.float32)[None, :, :]


def _save_visualization(image, mask, point_coords, point_labels, box_coords, vis_output_path):
    """Save a visualization of the mask overlay with prompts."""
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
        ax.scatter(pos_points[:, 0], pos_points[:, 1], color="green", marker="*",
                   s=375, edgecolor="white", linewidth=1.25)
    if len(neg_points) > 0:
        ax.scatter(neg_points[:, 0], neg_points[:, 1], color="red", marker="*",
                   s=375, edgecolor="white", linewidth=1.25)

    if box_coords is not None:
        x0, y0 = box_coords[0], box_coords[1]
        w, h = box_coords[2] - box_coords[0], box_coords[3] - box_coords[1]
        ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor="green",
                                   facecolor=(0, 0, 0, 0), lw=2))

    ax.axis("off")
    os.makedirs(os.path.dirname(vis_output_path) or ".", exist_ok=True)
    fig.savefig(vis_output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def segment_with_prompts(
    image_path: str,
    ckpt_path: str,
    output_path: str,
    point_coords: Optional[List[List[float]]] = None,
    point_labels: Optional[List[int]] = None,
    box_coords: Optional[List[float]] = None,
    mask_input_path: Optional[str] = None,
    mask_input_strength: float = 10.0,
    device: Optional[str] = None,
    multimask_output: bool = False,
    vis_output_path: Optional[str] = None,
) -> Dict:
    """Segment an image using SAM3 with point, box, and/or mask prompts.

    Args:
        image_path: Path to input image.
        ckpt_path: Path to SAM3 checkpoint.
        output_path: Path to save the output mask.
        point_coords: List of [x, y] coordinates.
        point_labels: List of labels (1=positive, 0=negative).
        box_coords: [x1, y1, x2, y2] bounding box.
        mask_input_path: Path to mask prompt image.
        mask_input_strength: Strength for mask prompt logits.
        device: Target device (auto-detected if None).
        multimask_output: Return multiple mask candidates.
        vis_output_path: Path for visualization (auto-generated if None).

    Returns:
        Dictionary with results (paths, scores, etc.).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    image = Image.open(image_path).convert("RGB")

    # Prepare inputs
    point_coords_np = np.asarray(point_coords, dtype=np.float32) if point_coords else None
    point_labels_np = np.asarray(point_labels, dtype=np.int32) if point_labels else None
    box_coords_np = np.asarray(box_coords, dtype=np.float32) if box_coords else None

    mask_input = None
    if mask_input_path:
        mask_input = prepare_mask_input(mask_input_path, mask_size=288, strength=mask_input_strength)

    # Build model
    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        enable_inst_interactivity=True,
        device=device,
    )
    model.eval()

    processor = Sam3Processor(model, device=device)
    inference_state = processor.set_image(image)

    # Predict
    masks, scores, _ = model.predict_inst(
        inference_state,
        point_coords=point_coords_np,
        point_labels=point_labels_np,
        box=box_coords_np,
        mask_input=mask_input,
        multimask_output=multimask_output,
    )

    if masks is None or len(masks) == 0:
        raise RuntimeError("No mask was produced by model.predict_inst")

    best_idx = int(np.argmax(scores)) if scores is not None and len(scores) > 0 else 0
    best_score = float(scores[best_idx]) if scores is not None and len(scores) > 0 else float("nan")

    best_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    Image.fromarray(best_mask).save(output_path)

    # Visualization
    if vis_output_path is None:
        base, ext = os.path.splitext(output_path)
        vis_output_path = f"{base}_vis{ext or '.png'}"

    _save_visualization(
        image=np.array(image),
        mask=best_mask,
        point_coords=point_coords or [],
        point_labels=point_labels or [],
        box_coords=box_coords_np,
        vis_output_path=vis_output_path,
    )

    return {
        "saved_path": output_path,
        "vis_saved_path": vis_output_path,
        "score": best_score,
        "num_masks": int(len(masks)),
        "device": device,
    }
