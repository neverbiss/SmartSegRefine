import json
import os
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

import pipeline_iter_v0409 as base
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def _box_xyxy_to_dict(box_xyxy: np.ndarray, image_w: int, image_h: int) -> Dict[str, int]:
    x1 = int(np.clip(float(box_xyxy[0]), 0, image_w - 1))
    y1 = int(np.clip(float(box_xyxy[1]), 0, image_h - 1))
    x2 = int(np.clip(float(box_xyxy[2]), 0, image_w - 1))
    y2 = int(np.clip(float(box_xyxy[3]), 0, image_h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _auto_segment_instances_from_image(
    image_path: str,
    processor: Sam3Processor,
    output_dir: str,
    text_prompt: str = "person",
    confidence_threshold: float = 0.5,
    min_mask_area: int = 32,
) -> Dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    image_w, image_h = image.size

    state = processor.set_image(image)
    state = processor.set_confidence_threshold(confidence_threshold, state)
    state = processor.set_text_prompt(text_prompt, state)

    masks_t = state.get("masks", None)
    boxes_t = state.get("boxes", None)
    scores_t = state.get("scores", None)

    if masks_t is None or boxes_t is None:
        raise RuntimeError("Automatic first-stage segmentation did not return masks/boxes")

    os.makedirs(output_dir, exist_ok=True)

    results = []
    next_instance_id = 1
    num_pred = int(masks_t.shape[0])

    for idx in range(num_pred):
        mask_t = masks_t[idx]
        if mask_t.ndim == 3:
            mask_t = mask_t[0]

        mask_np = mask_t.detach().cpu().numpy().astype(bool)
        mask_area = int(mask_np.sum())
        if mask_area < int(min_mask_area):
            continue

        box_xyxy = boxes_t[idx].detach().cpu().numpy()
        bbox_dict = _box_xyxy_to_dict(box_xyxy, image_w, image_h)

        mask_u8 = mask_np.astype(np.uint8) * 255
        instance_id = next_instance_id
        next_instance_id += 1

        mask_path = os.path.join(output_dir, f"instance_{instance_id:03d}_mask.png")
        vis_path = os.path.join(output_dir, f"instance_{instance_id:03d}_vis.png")

        Image.fromarray(mask_u8).save(mask_path)
        base._save_visualization(
            image=image_np,
            mask=mask_u8,
            point_coords=np.array([]),
            point_labels=np.array([]),
            box_coords=np.asarray(
                [
                    bbox_dict["x1"],
                    bbox_dict["y1"],
                    bbox_dict["x2"],
                    bbox_dict["y2"],
                ],
                dtype=np.float32,
            ),
            vis_output_path=vis_path,
        )

        score = float(scores_t[idx].detach().cpu().item()) if scores_t is not None else float("nan")

        results.append(
            {
                "instance_id": instance_id,
                "role": f"person_{instance_id}",
                "instance_bbox": bbox_dict,
                "mask_path": mask_path,
                "vis_path": vis_path,
                "score": score,
                "mask_area": mask_area,
            }
        )

    summary_results = []
    for item in results:
        item_out = dict(item)
        item_out.pop("mask_path", None)
        item_out.pop("vis_path", None)
        summary_results.append(item_out)

    summary_path = os.path.join(output_dir, "instance_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": summary_results}, f, ensure_ascii=False, indent=2)

    return {
        "results": results,
        "summary_path": summary_path,
        "processed_instances": len(results),
    }


def _resolve_case_images(
    pictures_root: str,
    single_case_id: str = "",
    image_filename: str = "1_original.jpg",
) -> List[Dict[str, str]]:
    if not os.path.isdir(pictures_root):
        raise FileNotFoundError(f"Pictures root not found: {pictures_root}")

    all_case_dirs = [
        os.path.join(pictures_root, d)
        for d in sorted(os.listdir(pictures_root))
        if os.path.isdir(os.path.join(pictures_root, d))
    ]
    if not all_case_dirs:
        raise RuntimeError(f"No case directories found under pictures_root: {pictures_root}")

    if single_case_id:
        case_dir = os.path.join(pictures_root, single_case_id)
        if not os.path.isdir(case_dir):
            raise FileNotFoundError(f"single_case_id not found under pictures_root: {single_case_id}")
        candidate_case_dirs = [case_dir]
    else:
        candidate_case_dirs = all_case_dirs

    results: List[Dict[str, str]] = []
    for case_dir in candidate_case_dirs:
        case_id = os.path.basename(case_dir)
        image_path = os.path.join(case_dir, image_filename)
        if not os.path.exists(image_path):
            print(f"Skip case {case_id}: image not found: {image_path}")
            continue
        results.append({"case_id": case_id, "image_path": image_path})

    if not results:
        raise RuntimeError("No valid cases found with existing image files")

    return results


def _is_valid_bbox(box: Any) -> bool:
    return isinstance(box, dict) and all(k in box for k in ("x1", "y1", "x2", "y2"))


def _postprocess_prompt_json_with_summary(
    prompt_json_path: str,
    instance_summary_path: str,
) -> Dict[str, int]:
    if not os.path.exists(prompt_json_path):
        raise FileNotFoundError(f"Prompt json not found: {prompt_json_path}")
    if not os.path.exists(instance_summary_path):
        raise FileNotFoundError(f"Instance summary not found: {instance_summary_path}")

    with open(prompt_json_path, "r", encoding="utf-8") as f:
        prompt_data = json.load(f)
    with open(instance_summary_path, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    instances = prompt_data.get("instances", [])
    if not isinstance(instances, list):
        raise ValueError("Invalid prompt json: 'instances' must be a list")

    summary_results = summary_data.get("results", [])
    if not isinstance(summary_results, list):
        summary_results = []

    summary_bbox_map: Dict[int, Dict[str, Any]] = {}
    for item in summary_results:
        if not isinstance(item, dict):
            continue
        box = item.get("instance_bbox")
        if not _is_valid_bbox(box):
            continue
        try:
            sid = int(item.get("instance_id", -1))
        except (TypeError, ValueError):
            continue
        if sid >= 0:
            summary_bbox_map[sid] = {
                "x1": int(box["x1"]),
                "y1": int(box["y1"]),
                "x2": int(box["x2"]),
                "y2": int(box["y2"]),
            }

    filled_bbox_count = 0
    for ins in instances:
        if not isinstance(ins, dict):
            continue

        bbox_source = str(ins.get("bbox_source", "")).strip().lower()
        if bbox_source != "input_json":
            continue

        if _is_valid_bbox(ins.get("instance_bbox")):
            continue

        source_ids = ins.get("source_instance_ids", [])
        if not isinstance(source_ids, list):
            source_ids = [source_ids]

        for source_id in source_ids:
            try:
                source_id_int = int(source_id)
            except (TypeError, ValueError):
                continue

            if source_id_int in summary_bbox_map:
                ins["instance_bbox"] = dict(summary_bbox_map[source_id_int])
                filled_bbox_count += 1
                break

    sortable_instances = []
    for idx, ins in enumerate(instances):
        if isinstance(ins, dict):
            try:
                sort_id = int(ins.get("instance_id", 10**9))
            except (TypeError, ValueError):
                sort_id = 10**9
        else:
            sort_id = 10**9
        sortable_instances.append((sort_id, idx, ins))

    sortable_instances.sort(key=lambda x: (x[0], x[1]))
    sorted_instances = [item[2] for item in sortable_instances if isinstance(item[2], dict)]

    renumbered_count = 0
    for new_id, ins in enumerate(sorted_instances, start=1):
        old_id = ins.get("instance_id")
        try:
            if int(old_id) != new_id:
                renumbered_count += 1
        except (TypeError, ValueError):
            renumbered_count += 1
        ins["instance_id"] = new_id

    prompt_data["instances"] = sorted_instances
    prompt_data["num_instances"] = len(sorted_instances)

    with open(prompt_json_path, "w", encoding="utf-8") as f:
        json.dump(prompt_data, f, ensure_ascii=False, indent=2)

    return {
        "filled_bbox_count": filled_bbox_count,
        "renumbered_count": renumbered_count,
        "num_instances": len(sorted_instances),
    }


def run_pipeline_first_stage_only(
    pictures_root: str,
    single_case_id: str,
    prompt_first_stage_path: str,
    ckpt_path: str,
    output_root: str,
    api_url: str,
    api_key: str,
    api_model: str = "gpt-5.4",
    reasoning_effort: str = "high",
    api_max_retries: int = 2,
    text_prompt: str = "person",
    confidence_threshold: float = 0.5,
    min_mask_area: int = 32,
    image_filename: str = "1_original.jpg",
    device: str = None,
) -> Dict[str, Any]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(prompt_first_stage_path):
        raise FileNotFoundError(f"Prompt not found: {prompt_first_stage_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    resolved_cases = _resolve_case_images(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        image_filename=image_filename,
    )

    sam_model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        enable_inst_interactivity=True,
        device=device,
    )
    sam_model.eval()
    processor = Sam3Processor(sam_model, device=device)

    all_case_results: List[Dict[str, Any]] = []
    for resolved in resolved_cases:
        case_id = resolved["case_id"]
        image_path = resolved["image_path"]

        case_output = os.path.join(output_root, case_id)
        os.makedirs(case_output, exist_ok=True)
        first_stage_dir = os.path.join(case_output, "first_stage")
        first_stage_instance_dir = os.path.join(first_stage_dir, "instance_results")

        print(f"=== Case {case_id}: auto first-stage instance segmentation from image ===")
        first_seg = _auto_segment_instances_from_image(
            image_path=image_path,
            processor=processor,
            output_dir=first_stage_instance_dir,
            text_prompt=text_prompt,
            confidence_threshold=confidence_threshold,
            min_mask_area=min_mask_area,
        )
        if first_seg["processed_instances"] == 0:
            print(f"Skip case {case_id}: no instances found in automatic first-stage segmentation")
            continue

        first_stage_mask_paths = [str(item["mask_path"]) for item in first_seg["results"]]
        first_stage_merged_mask_path = os.path.join(first_stage_dir, "first_stage_merged_mask.png")
        base._merge_masks(first_stage_mask_paths, first_stage_merged_mask_path)

        first_stage_merged_mask_vis_path = os.path.join(first_stage_dir, "first_stage_merged_mask_vis.png")
        base._save_mask_overlay(
            image=np.array(Image.open(image_path).convert("RGB")),
            mask=np.array(Image.open(first_stage_merged_mask_path).convert("L")),
            vis_output_path=first_stage_merged_mask_vis_path,
        )

        print(f"=== Case {case_id}: first-stage LLM evaluation ===")
        first_stage_json_path = os.path.join(first_stage_dir, f"prompt_{case_id}.json")
        first_api = base._call_first_stage_api(
            prompt_path=prompt_first_stage_path,
            image_path=image_path,
            mask_path=first_stage_merged_mask_path,
            output_json_path=first_stage_json_path,
            api_url=api_url,
            api_key=api_key,
            model=api_model,
            reasoning_effort=reasoning_effort,
            max_retries=api_max_retries,
            instance_summary_path=first_seg["summary_path"],
        )

        post_stats = _postprocess_prompt_json_with_summary(
            prompt_json_path=first_stage_json_path,
            instance_summary_path=first_seg["summary_path"],
        )
        print(
            f"[POST] Updated {first_stage_json_path}: "
            f"filled_bbox={post_stats['filled_bbox_count']}, "
            f"renumbered={post_stats['renumbered_count']}, "
            f"num_instances={post_stats['num_instances']}"
        )

        all_case_results.append(
            {
                "case_id": case_id,
                "image_path": image_path,
                "first_stage_summary_path": first_seg["summary_path"],
                "first_stage_json_path": first_stage_json_path,
                "first_stage_api_attempt": first_api["api_attempt"],
                "first_stage_merged_mask_path": first_stage_merged_mask_path,
                "first_stage_merged_mask_vis_path": first_stage_merged_mask_vis_path,
                "first_stage_processed_instances": first_seg["processed_instances"],
            }
        )

    if not all_case_results:
        raise RuntimeError("No case finished successfully")

    os.makedirs(output_root, exist_ok=True)
    final_summary_path = os.path.join(output_root, "pipeline_first_stage_only_summary.json")
    with open(final_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pictures_root": pictures_root,
                "single_case_id": single_case_id,
                "prompt_first_stage_path": prompt_first_stage_path,
                "output_root": output_root,
                "num_cases_processed": len(all_case_results),
                "results": all_case_results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "summary_path": final_summary_path,
        "num_cases_processed": len(all_case_results),
        "results": all_case_results,
        "device": device,
    }


def main():
    # ====== Fill your inputs here ======
    pictures_root = "/mnt/sam3_interactive_refine/pictures"
    # Leave empty to process all cases under pictures_root.
    single_case_id = ""

    prompt_first_stage_path = "/mnt/sam3_interactive_refine/prompts/prompt-v10.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output_iter/pipeline_first_stage_only_v0417_promptv10"

    api_url = "https://www.dmxapi.cn/v1/responses"
    api_key = "sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s"
    api_model = "gpt-5.4"
    reasoning_effort = "high"
    api_max_retries = 2

    # auto first-stage instance segmentation params
    text_prompt = "person"
    confidence_threshold = 0.5
    min_mask_area = 32

    device = None  # None / "cpu" / "cuda"
    # ================================

    result = run_pipeline_first_stage_only(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        prompt_first_stage_path=prompt_first_stage_path,
        ckpt_path=ckpt_path,
        output_root=output_root,
        api_url=api_url,
        api_key=api_key,
        api_model=api_model,
        reasoning_effort=reasoning_effort,
        api_max_retries=api_max_retries,
        text_prompt=text_prompt,
        confidence_threshold=confidence_threshold,
        min_mask_area=min_mask_area,
        device=device,
    )
    print(result)


if __name__ == "__main__":
    main()