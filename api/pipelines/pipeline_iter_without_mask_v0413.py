import os

import numpy as np
import torch
from PIL import Image

import pipeline_iter_v0409 as base


def _segment_candidate_mask_point_box_only(
    image: Image.Image,
    image_np: np.ndarray,
    processor,
    model,
    prompt_instance,
    fallback_instance,
    base_mask_path: str,
    output_mask_path: str,
    output_vis_path: str,
    mask_input_strength: float,
):
    """Point+box refinement only: do not pass mask_input to SAM3."""
    image_w, image_h = image.size
    inference_state = processor.set_image(image)

    box_coords = base._collect_box_prompt(prompt_instance, fallback_instance, image_w, image_h)
    point_coords, point_labels = base._collect_points_and_labels(prompt_instance, image_w, image_h)

    point_coords_input = point_coords if len(point_coords) > 0 else None
    point_labels_input = point_labels if len(point_labels) > 0 else None

    with torch.no_grad():
        masks, scores, _ = model.predict_inst(
            inference_state,
            point_coords=point_coords_input,
            point_labels=point_labels_input,
            box=box_coords,
            mask_input=None,
            multimask_output=False,
        )

    if masks is None or len(masks) == 0:
        raise RuntimeError("No mask generated in iterative refinement (point+box only)")

    best_idx = int(np.argmax(scores)) if scores is not None and len(scores) > 0 else 0
    best_score = float(scores[best_idx]) if scores is not None and len(scores) > 0 else float("nan")

    refined_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
    os.makedirs(os.path.dirname(output_mask_path) or ".", exist_ok=True)
    Image.fromarray(refined_mask).save(output_mask_path)

    base._save_visualization(
        image=image_np,
        mask=refined_mask,
        point_coords=point_coords,
        point_labels=point_labels,
        box_coords=box_coords,
        vis_output_path=output_vis_path,
    )

    return {
        "mask_path": output_mask_path,
        "vis_path": output_vis_path,
        "score": best_score,
        "num_points": int(len(point_coords)),
        "box": [float(v) for v in box_coords.tolist()],
    }


# Override only the iterative candidate segmentation behavior.
base._segment_candidate_mask = _segment_candidate_mask_point_box_only


run_single_instance_iter_pipeline_for_all_cases = base.run_single_instance_iter_pipeline_for_all_cases


def main():
    # ====== Fill your inputs here ======
    pictures_root = "/mnt/sam3_interactive_refine/pictures"
    prompt_first_stage_path = "/mnt/sam3_interactive_refine/prompts/prompt-v9.txt"
    prompt_iteration_path = "/mnt/sam3_interactive_refine/prompts/prompt-iteration.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output_iter/pipeline_iter_v0413"

    api_url = "https://www.dmxapi.cn/v1/responses"
    api_key = "sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s"
    api_model = "gpt-5.4"
    reasoning_effort = "high"
    api_max_retries = 2
    single_case_id = "7b2d8cda4e78a66f6f6f08a8dc1bf6b272d80947e8ea446c94ff53402ff5d6c0"

    # Kept for signature compatibility; ignored in point+box-only mode.
    mask_input_strength = 10.0
    device = None  # None / "cpu" / "cuda"
    # ================================

    result = run_single_instance_iter_pipeline_for_all_cases(
        pictures_root=pictures_root,
        prompt_first_stage_path=prompt_first_stage_path,
        prompt_iteration_path=prompt_iteration_path,
        ckpt_path=ckpt_path,
        output_root=output_root,
        api_url=api_url,
        api_key=api_key,
        api_model=api_model,
        reasoning_effort=reasoning_effort,
        api_max_retries=api_max_retries,
        mask_input_strength=mask_input_strength,
        single_case_id=single_case_id,
        device=device,
    )
    print(result)


if __name__ == "__main__":
    main()
