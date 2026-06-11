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
IMG_PATH = os.path.join(BASE_DIR, "openimages-2/1_original.jpg")
MASK_SAM3_PATH = os.path.join(BASE_DIR, "openimages-2/2_mask_sam3.png")
ANSWER_JSON_PATH = os.path.join(BASE_DIR, "answer.json")
OUTPUT_PATH = os.path.join(BASE_DIR, "openimages-2/3_mask_refined.png")

def load_points_from_json(json_path):
    """
    Parse correction points from answer.json for all instances.
    positive -> 1, negative -> 0
    """
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        return np.array([]), np.array([])

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    coords = []
    labels = []
    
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
        return np.array([]), np.array([])
        
    return np.array(coords), np.array(labels)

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

    # 3. Load Image and Points
    if not os.path.exists(IMG_PATH):
        print(f"Error: Image not found at {IMG_PATH}")
        return
        
    try:
        image = Image.open(IMG_PATH).convert("RGB")
    except Exception as e:
        print(f"Failed to open image: {e}")
        return

    print(f"Loading points from {ANSWER_JSON_PATH}...")
    point_coords, point_labels = load_points_from_json(ANSWER_JSON_PATH)
    
    if len(point_coords) == 0:
        print("No valid points found in JSON, skipping refinement.")
        return

    point_coords = point_coords.astype(np.float32)
    point_labels = point_labels.astype(np.int32)

    print(f"Found {len(point_coords)} points.")

    # 4. Build inference state from image
    print("Setting image for processor...")
    inference_state = processor.set_image(image)

    # 5. Predict with Points
    # predict() expects point_coords as (N, 2) and point_labels as (N,)
    print("Running prediction...")
    try:
        masks, scores, logits = model.predict_inst(
            inference_state,
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=False, # We want the single best mask for refinement
        )
    except Exception as e:
        print(f"Prediction failed: {e}")
        return

    # 6. Save Result
    # masks shape: (C, H, W), taking the first one
    if masks is not None and len(masks) > 0:
        refined_mask = (masks[0] > 0).astype(np.uint8) * 255
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        
        Image.fromarray(refined_mask).save(OUTPUT_PATH)
        print(f"Refined mask saved to: {OUTPUT_PATH}")
    else:
        print("No masks generated.")

if __name__ == "__main__":
    main()
