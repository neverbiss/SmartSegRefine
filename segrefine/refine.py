"""
Iterative point-based mask refinement using SAM3.

Loads correction points from a VLM-generated answer.json and applies
them sequentially to refine a segmentation mask.
"""

import json
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# Add sam3-code to path
_sam3_code_path = os.environ.get("SAM3_CODE_PATH", "/mnt/sam3-code")
if _sam3_code_path not in sys.path:
    sys.path.insert(0, _sam3_code_path)

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def load_points_from_json(json_path: str) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]]]:
    """Parse correction points from a VLM-generated answer.json.

    The JSON follows the format:
        {
            "image_size": {"W": ..., "H": ...},
            "instances": [
                {
                    "issues": [
                        {
                            "points": [
                                {"x": ..., "y": ..., "label": "positive/negative"}
                            ]
                        }
                    ]
                }
            ]
        }

    Args:
        json_path: Path to the answer.json file.

    Returns:
        coords: (N, 2) float32 array of (x, y) coordinates.
        labels: (N,) int32 array (1=positive, 0=negative).
        ann_size: (W, H) tuple from image_size field, or None.
    """
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        return np.array([]), np.array([]), None

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    coords = []
    labels = []

    image_size = data.get("image_size", {}) if isinstance(data, dict) else {}
    ann_w = image_size.get("W", image_size.get("width", None))
    ann_h = image_size.get("H", image_size.get("height", None))

    instances = data.get("instances", [])
    if not instances:
        print("Warning: No 'instances' found in JSON.")

    for instance in instances:
        issues = instance.get("issues", [])
        for issue in issues:
            points = issue.get("points", [])
            for pt in points:
                x, y = pt.get("x"), pt.get("y")
                if x is not None and y is not None:
                    coords.append([x, y])
                    label_str = pt.get("label", "positive")
                    label = 1 if label_str == "positive" else 0
                    labels.append(label)

    if not coords:
        return np.array([]), np.array([]), (ann_w, ann_h)

    return np.array(coords), np.array(labels), (ann_w, ann_h)


def create_sam3_model(ckpt_path: str, device: str = "cuda"):
    """Create SAM3 model with instance interactivity enabled.

    Args:
        ckpt_path: Path to SAM3 checkpoint (.pt).
        device: Target device.

    Returns:
        model: SAM3 model instance.
        processor: Sam3Processor.
    """
    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        device=device,
        enable_inst_interactivity=True,
    )
    model.eval()
    processor = Sam3Processor(model, device=device)
    return model, processor


def refine_single_image(
    image_path: str,
    mask_path: str,
    answer_json_path: str,
    ckpt_path: str,
    output_path: str,
    device: str = "cuda",
    sequential: bool = True,
    use_mask_input: bool = True,
) -> dict:
    """Refine a single image's mask using correction points from VLM.

    Args:
        image_path: Path to the original image.
        mask_path: Path to the initial SAM3 mask.
        answer_json_path: Path to the VLM-generated answer.json.
        ckpt_path: Path to SAM3 checkpoint.
        output_path: Path to save the refined mask.
        device: Target device.
        sequential: If True, apply points one-by-one; if False, all at once.
        use_mask_input: If True, pass the initial mask as mask_input.

    Returns:
        Dictionary with refinement results.
    """
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {ckpt_path}...")
    model, processor = create_sam3_model(ckpt_path, device)

    # Load image
    image = Image.open(image_path).convert("RGB")
    img_w, img_h = image.size

    # Load points
    print(f"Loading points from {answer_json_path}...")
    point_coords, point_labels, ann_size = load_points_from_json(answer_json_path)

    if len(point_coords) == 0:
        print("No valid points found in JSON.")
        return {"status": "no_points", "refined_mask_path": None}

    # Coordinate mapping
    ann_w, ann_h = ann_size if ann_size is not None else (None, None)
    if ann_w and ann_h and (ann_w != img_w or ann_h != img_h):
        sx = img_w / float(ann_w)
        sy = img_h / float(ann_h)
        point_coords[:, 0] = point_coords[:, 0] * sx
        point_coords[:, 1] = point_coords[:, 1] * sy
        print(f"Mapped coords: ({ann_w},{ann_h}) -> ({img_w},{img_h}), scale=({sx:.4f},{sy:.4f})")

    point_coords = point_coords.astype(np.float32)
    point_labels = point_labels.astype(np.int32)
    print(f"Found {len(point_coords)} points.")

    # Set up processor
    inference_state = processor.set_image(image)

    # Prepare mask input
    fixed_mask_input = None
    if use_mask_input and mask_path and os.path.exists(mask_path):
        low_res_size = model.inst_interactive_predictor.model.low_res_mask_size
        init_mask_img = Image.open(mask_path).convert("L").resize(
            (low_res_size, low_res_size), Image.NEAREST
        )
        init_mask_np = np.array(init_mask_img)
        init_mask_bin = init_mask_np > 127
        fixed_mask_input = np.where(init_mask_bin, 10.0, -10.0).astype(np.float32)[None, :, :]

    # Refine
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if sequential:
        # Point-by-point refinement
        last_mask = None
        for i in range(len(point_coords)):
            curr_coords = point_coords[i : i + 1]
            curr_labels = point_labels[i : i + 1]
            point_type = "positive" if int(curr_labels[0]) == 1 else "negative"
            print(f"  Step {i + 1}/{len(point_coords)}: ({curr_coords[0, 0]:.1f}, {curr_coords[0, 1]:.1f}) -> {point_type}")

            try:
                masks, scores, _ = model.predict_inst(
                    inference_state,
                    point_coords=curr_coords,
                    point_labels=curr_labels,
                    multimask_output=False,
                    mask_input=fixed_mask_input,
                )
            except Exception as e:
                print(f"  Prediction failed at step {i + 1}: {e}")
                break

            if masks is not None and len(masks) > 0:
                last_mask = masks[0]
                score = float(scores[0]) if scores is not None and len(scores) > 0 else float("nan")
                print(f"  Score: {score:.4f}")
    else:
        # All points at once
        masks, scores, _ = model.predict_inst(
            inference_state,
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=False,
            mask_input=fixed_mask_input,
        )
        last_mask = masks[0] if masks is not None and len(masks) > 0 else None

    # Save result
    if last_mask is not None:
        refined_mask = (last_mask > 0).astype(np.uint8) * 255
        Image.fromarray(refined_mask).save(output_path)
        print(f"Refined mask saved to: {output_path}")
        return {"status": "success", "refined_mask_path": output_path}
    else:
        print("No masks generated.")
        return {"status": "no_masks", "refined_mask_path": None}
