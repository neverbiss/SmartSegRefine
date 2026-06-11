import os
import sys
import json
import torch
import numpy as np
from PIL import Image

# add sam3-code to python path
sys.path.append("/mnt/sam3-code")

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# --------------------
# Configuration
# --------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Assuming the checkpoint is in the standard location or user provided one
# The user mentioned CKPT_PATH in demo_image.py is "/mnt/sam3/sam3.pt"
CKPT_PATH = "/mnt/sam3/sam3.pt"

BASE_DIR = "/mnt/sam3_interactive_refine"
if not os.path.isdir(BASE_DIR):
    BASE_DIR = "/mnt/sam3_interactive_refine"
PICTURES_ROOT = os.path.join(BASE_DIR, "pictures")

def load_points_from_json(json_path):
    """
    Parse correction points from answer.json for all instances.
    positive -> 1, negative -> 0
    """
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        return np.array([]), np.array([]), None

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    coords = []
    labels = []

    # optional annotation canvas size (for coordinate mapping)
    image_size = data.get("image_size", {}) if isinstance(data, dict) else {}
    ann_w = image_size.get("W", image_size.get("width", None))
    ann_h = image_size.get("H", image_size.get("height", None))
    
    # Iterate through instances and issues to collect points
    # Note: The user mentioned "instances" -> "issues" -> "points" structure
    instances = data.get("instances", [])
    if not instances:
        print("Warning: No 'instances' found in JSON.")
    
    for instance in instances:
        issues = instance.get("issues", [])
        for issue in issues:
            points = issue.get("points", [])
            for pt in points:
                # Coordinate system: (x, y)
                x, y = pt.get("x"), pt.get("y")
                if x is not None and y is not None:
                    coords.append([x, y])
                    # Label mapping: positive -> 1, negative -> 0
                    label_str = pt.get("label", "positive")
                    label = 1 if label_str == "positive" else 0
                    labels.append(label)
    
    if not coords:
        return np.array([]), np.array([]), (ann_w, ann_h)
        
    return np.array(coords), np.array(labels), (ann_w, ann_h)

def main():
    print(f"Using device: {DEVICE}")
    
    # 1. Load Model
    # enable_inst_interactivity=True is crucial for point-based refinement
    if not os.path.exists(CKPT_PATH):
        print(f"Warning: Checkpoint not found at {CKPT_PATH}. Please check the path.")
    
    print(f"Loading model from {CKPT_PATH}...")
    try:
        model = build_sam3_image_model(
            checkpoint_path=CKPT_PATH,
            device=DEVICE,
            enable_inst_interactivity=True, 
        )
        model.eval()
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # 2. Initialize Processor (for image embedding state)
    processor = Sam3Processor(model, device=DEVICE)

    # 3. Iterate each folder under pictures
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
        img_path = os.path.join(case_dir, "1_original.jpg")
        mask_path = os.path.join(case_dir, "2_mask_sam3.png")
        if not os.path.exists(mask_path):
            candidates = sorted(
                [
                    os.path.join(case_dir, f)
                    for f in os.listdir(case_dir)
                    if f.startswith("2_mask_sam3") and f.endswith(".png")
                ]
            )
            if candidates:
                mask_path = candidates[0]
        step_output_dir = os.path.join(case_dir, "output")
        output_path = os.path.join(step_output_dir, "mask_refined.png")
        local_answer_json = os.path.join(case_dir, "answer.json")

        if not (os.path.exists(img_path) and os.path.exists(mask_path)):
            print(f"Skip {case_dir}: missing 1_original.jpg or 2_mask_sam3.png")
            continue

        if not os.path.exists(local_answer_json):
            print(f"Skip {case_dir}: missing answer.json")
            continue

        point_coords, point_labels, ann_size = load_points_from_json(local_answer_json)

        if len(point_coords) == 0:
            print(f"Skip {case_dir}: no valid points found")
            continue

        point_coords = point_coords.astype(np.float32)
        point_labels = point_labels.astype(np.int32)

        print(f"\n=== Processing {case_dir} ===")
        print(f"Found {len(point_coords)} points.")
        print("All points:")
        for idx, (xy, lb) in enumerate(zip(point_coords, point_labels), start=1):
            point_type = "positive" if int(lb) == 1 else "negative"
            print(f"  #{idx:03d}: ({xy[0]:.1f}, {xy[1]:.1f}) -> {point_type}")

        try:
            image = Image.open(img_path).convert("RGB")
            init_mask_img = Image.open(mask_path).convert("L")
        except Exception as e:
            print(f"Skip {case_dir}: failed to open image/mask: {e}")
            continue

        # Coordinate mapping: map answer.json coordinates to 1_original.jpg coordinates.
        ann_w, ann_h = ann_size if ann_size is not None else (None, None)
        img_w, img_h = image.size
        if ann_w and ann_h and (ann_w != img_w or ann_h != img_h):
            sx = img_w / float(ann_w)
            sy = img_h / float(ann_h)
            point_coords[:, 0] = point_coords[:, 0] * sx
            point_coords[:, 1] = point_coords[:, 1] * sy
            print(
                f"Mapped point coords from annotation size ({ann_w}, {ann_h}) "
                f"to image size ({img_w}, {img_h}), scale=({sx:.4f}, {sy:.4f})"
            )
        else:
            print("Point coords already aligned with image size.")

        print("Setting image for processor...")
        inference_state = processor.set_image(image)

        low_res_size = model.inst_interactive_predictor.model.low_res_mask_size
        init_mask_img = init_mask_img.resize((low_res_size, low_res_size), Image.NEAREST)
        init_mask_np = np.array(init_mask_img)
        init_mask_bin = (init_mask_np > 127)
        fixed_mask_input = np.where(init_mask_bin, 10.0, -10.0).astype(np.float32)[None, :, :]

        print("Running sequential point-based prediction...")
        os.makedirs(step_output_dir, exist_ok=True)
        last_saved_path = None

        for i in range(len(point_coords)):
            curr_coords = point_coords[i : i + 1]
            curr_labels = point_labels[i : i + 1]
            point_type = "positive" if int(curr_labels[0]) == 1 else "negative"
            print(
                f"Step {i + 1}/{len(point_coords)} point: "
                f"({curr_coords[0, 0]:.1f}, {curr_coords[0, 1]:.1f}) -> {point_type}"
            )

            try:
                masks, scores, _ = model.predict_inst(
                    inference_state,
                    point_coords=curr_coords,
                    point_labels=curr_labels,
                    multimask_output=False,
                    mask_input=fixed_mask_input,
                )
            except Exception as e:
                print(f"Prediction failed at step {i + 1}: {e}")
                break

            if masks is None or len(masks) == 0:
                print(f"Step {i + 1}: No masks generated.")
                continue

            refined_mask = (masks[0] > 0).astype(np.uint8) * 255
            step_path = os.path.join(step_output_dir, f"mask_step_{i + 1:03d}.png")
            Image.fromarray(refined_mask).save(step_path)
            last_saved_path = step_path

            step_score = float(scores[0]) if (scores is not None and len(scores) > 0) else float("nan")
            print(f"Step {i + 1}/{len(point_coords)} saved: {step_path}, score={step_score:.4f}")

        if last_saved_path is not None:
            Image.open(last_saved_path).save(output_path)
            print(f"Final refined mask copied to: {output_path}")
        else:
            print("No masks generated in this folder.")

if __name__ == "__main__":
    main()
