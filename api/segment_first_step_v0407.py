import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def _prepare_mask_input(mask_input_path: str, mask_size: int = 288, strength: float = 10.0) -> np.ndarray:
    if not os.path.exists(mask_input_path):
        raise FileNotFoundError(f"Mask input not found: {mask_input_path}")

    mask_img = Image.open(mask_input_path).convert("L")
    mask_img = mask_img.resize((mask_size, mask_size), Image.NEAREST)
    mask_np = np.array(mask_img)
    mask_bin = mask_np > 127

    # SAM3 mask_input expects logits-like values.
    return np.where(mask_bin, float(strength), -float(strength)).astype(np.float32)[None, :, :]


def _resolve_instance_mask_input(mask_input_dir: str, instance_id: int) -> str:
    if not mask_input_dir:
        return ""
    if not os.path.isdir(mask_input_dir):
        return ""

    candidates = [
        f"mask-ins{instance_id}-1.png",
        f"instance_{instance_id:03d}.png",
        f"instance_{instance_id}.png",
        f"mask_{instance_id}.png",
    ]

    for name in candidates:
        p = os.path.join(mask_input_dir, name)
        if os.path.exists(p):
            return p
    return ""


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


def _collect_points_and_labels(instance: Dict, image_w: int, image_h: int) -> Tuple[np.ndarray, np.ndarray]:
    coords: List[List[float]] = []
    labels: List[int] = []

    for issue in instance.get("issues", []):
        for pt in issue.get("points", []):
            x = pt.get("x", None)
            y = pt.get("y", None)
            label_text = str(pt.get("label", "")).strip().lower()
            if x is None or y is None:
                continue

            # Keep coordinates in valid image range.
            x = float(np.clip(float(x), 0, image_w - 1))
            y = float(np.clip(float(y), 0, image_h - 1))
            if label_text not in {"positive", "negative"}:
                continue

            coords.append([x, y])
            labels.append(1 if label_text == "positive" else 0)

    # Also add center_points as positive prompts.
    for pt in instance.get("center_points", []):
        x = pt.get("x", None)
        y = pt.get("y", None)
        if x is None or y is None:
            continue

        x = float(np.clip(float(x), 0, image_w - 1))
        y = float(np.clip(float(y), 0, image_h - 1))
        coords.append([x, y])
        labels.append(1)

    if not coords:
        return np.array([]), np.array([])

    return np.asarray(coords, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def _get_box_from_instance(instance: Dict, image_w: int, image_h: int) -> np.ndarray:
    bbox = instance.get("instance_bbox", {})
    x1 = float(np.clip(float(bbox.get("x1", 0)), 0, image_w - 1))
    y1 = float(np.clip(float(bbox.get("y1", 0)), 0, image_h - 1))
    x2 = float(np.clip(float(bbox.get("x2", image_w - 1)), 0, image_w - 1))
    y2 = float(np.clip(float(bbox.get("y2", image_h - 1)), 0, image_h - 1))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def segment_instances_from_prompt_json(
    prompt_json_path: str,
    image_path: str,
    ckpt_path: str,
    output_dir: str,
    mask_input_path: str = None,
    mask_input_dir: str = None,
    mask_input_strength: float = 10.0,
    device: str = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(prompt_json_path):
        raise FileNotFoundError(f"Prompt JSON not found: {prompt_json_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with open(prompt_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    instances = data.get("instances", [])
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    image_w, image_h = image.size

    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        enable_inst_interactivity=True,
        device=device,
    )
    model.eval()

    processor = Sam3Processor(model, device=device)
    inference_state = processor.set_image(image)

    os.makedirs(output_dir, exist_ok=True)

    results = []
    for instance in instances:
        instance_id = instance.get("instance_id", -1)
        box_coords = _get_box_from_instance(instance, image_w, image_h)
        point_coords, point_labels = _collect_points_and_labels(instance, image_w, image_h)

        # Allow box-only segmentation when no points are available.
        use_points = len(point_coords) > 0
        point_coords_input = point_coords if use_points else None
        point_labels_input = point_labels if use_points else None

        # Optional mask_input: prefer per-instance file from mask_input_dir, fallback to global mask_input_path.
        per_instance_mask_path = _resolve_instance_mask_input(mask_input_dir, int(instance_id))
        selected_mask_path = per_instance_mask_path if per_instance_mask_path else (mask_input_path or "")
        mask_input = None
        if selected_mask_path:
            mask_input = _prepare_mask_input(
                mask_input_path=selected_mask_path,
                mask_size=288,
                strength=mask_input_strength,
            )

        with torch.no_grad():
            masks, scores, _ = model.predict_inst(
                inference_state,
                point_coords=point_coords_input,
                point_labels=point_labels_input,
                box=box_coords,
                mask_input=mask_input,
                multimask_output=False,
            )

        if masks is None or len(masks) == 0:
            print(f"Skip instance {instance_id}: no masks generated")
            continue

        best_idx = int(np.argmax(scores)) if scores is not None and len(scores) > 0 else 0
        best_score = float(scores[best_idx]) if scores is not None and len(scores) > 0 else float("nan")

        refined_mask = (masks[best_idx] > 0).astype(np.uint8) * 255

        mask_out = os.path.join(output_dir, f"instance_{instance_id:03d}_mask.png")
        vis_out = os.path.join(output_dir, f"instance_{instance_id:03d}_vis.png")

        Image.fromarray(refined_mask).save(mask_out)
        _save_visualization(
            image=image_np,
            mask=refined_mask,
            point_coords=point_coords,
            point_labels=point_labels,
            box_coords=box_coords,
            vis_output_path=vis_out,
        )

        results.append(
            {
                "instance_id": int(instance_id),
                "mask_path": mask_out,
                "vis_path": vis_out,
                "score": best_score,
                "num_points": int(len(point_coords)),
                "use_mask_input": bool(selected_mask_path),
                "mask_input_path": selected_mask_path,
            }
        )

        print(
            f"Instance {instance_id} done: mask={mask_out}, vis={vis_out}, "
            f"points={len(point_coords)}, score={best_score:.4f}, "
            f"mask_input={'yes' if selected_mask_path else 'no'}"
        )

    summary_path = os.path.join(output_dir, "instance_segmentation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, ensure_ascii=False, indent=2)

    return {
        "output_dir": output_dir,
        "summary_path": summary_path,
        "processed_instances": len(results),
        "device": device,
    }


def main():
    # ====== Fill your inputs here ======
    prompt_json_path = "/mnt/sam3_interactive_refine/output/router_gpt_0002e94e57eebf97_v9.json"
    image_path = "/mnt/sam3_interactive_refine/pictures/0002e94e57eebf97/1_original.jpg"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_dir = "/mnt/sam3_interactive_refine/output/instance_results_openai_router_0002e94e57eebf97_v9"
    # Optional mask_input for predict_inst:
    # 1) Global one mask file for all instances
    mask_input_path = None
    # 2) Or a directory containing per-instance masks (higher priority than global)
    #    Supported names: mask-ins{instance_id}-1.png / instance_{id:03d}.png / instance_{id}.png / mask_{id}.png
    mask_input_dir = None
    mask_input_strength = 10.0
    device = None  # None / "cpu" / "cuda"
    # ================================

    result = segment_instances_from_prompt_json(
        prompt_json_path=prompt_json_path,
        image_path=image_path,
        ckpt_path=ckpt_path,
        output_dir=output_dir,
        mask_input_path=mask_input_path,
        mask_input_dir=mask_input_dir,
        mask_input_strength=mask_input_strength,
        device=device,
    )
    print(result)


if __name__ == "__main__":
    main()
