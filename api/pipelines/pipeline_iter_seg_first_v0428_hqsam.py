import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

import pipeline_iter_v0409 as base
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def _load_sam_refiner():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.path.join(repo_root, "SAMRefiner"),
        "/home/mnt/SAMRefiner",
        "/mnt/SAMRefiner",
    ]
    path_candidates: List[str] = []

    for base_dir in candidates:
        hq_root = os.path.join(base_dir, "sam-hq")
        seg_dir = os.path.join(base_dir, "segment-anything")
        if os.path.isdir(hq_root):
            path_candidates.append(hq_root)
        if os.path.isdir(base_dir):
            path_candidates.append(base_dir)
        if os.path.isdir(seg_dir):
            path_candidates.append(seg_dir)

    for path in reversed(path_candidates):
        if path not in sys.path:
            sys.path.insert(0, path)

    for mod_name in list(sys.modules.keys()):
        if mod_name == "segment_anything" or mod_name.startswith("segment_anything."):
            sys.modules.pop(mod_name, None)
    sys.modules.pop("sam_refiner", None)

    from segment_anything import sam_model_registry
    from sam_refiner import sam_refiner

    try:
        from segment_anything.modeling import mask_decoder_hq  # noqa: F401
    except Exception as exc:
        raise ImportError(
            "HQ-SAM segment_anything not found. Ensure '/home/mnt/SAMRefiner/sam-hq' is on PYTHONPATH."
        ) from exc

    return sam_model_registry, sam_refiner


sam_model_registry, sam_refiner = _load_sam_refiner()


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
    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

    results: List[Dict[str, str]] = []

    # Mode A: legacy structure with per-case subdirectories.
    if all_case_dirs:
        if single_case_id:
            case_dir = os.path.join(pictures_root, single_case_id)
            if not os.path.isdir(case_dir):
                raise FileNotFoundError(f"single_case_id not found under pictures_root: {single_case_id}")
            candidate_case_dirs = [case_dir]
        else:
            candidate_case_dirs = all_case_dirs

        for case_dir in candidate_case_dirs:
            case_id = os.path.basename(case_dir)
            image_path = os.path.join(case_dir, image_filename)
            if not os.path.exists(image_path):
                print(f"Skip case {case_id}: image not found: {image_path}")
                continue
            results.append({"case_id": case_id, "image_path": image_path})

        if results:
            return results

    # Mode B: flat structure where pictures_root directly contains image files.
    all_image_files = [
        os.path.join(pictures_root, f)
        for f in sorted(os.listdir(pictures_root))
        if os.path.isfile(os.path.join(pictures_root, f))
        and os.path.splitext(f)[1].lower() in image_exts
    ]
    if not all_image_files:
        raise RuntimeError(f"No case directories or image files found under pictures_root: {pictures_root}")

    if single_case_id:
        key = single_case_id.strip()
        filtered = []
        for p in all_image_files:
            name = os.path.basename(p)
            stem, _ = os.path.splitext(name)
            if key == name or key == stem:
                filtered.append(p)
        if not filtered:
            raise FileNotFoundError(f"single_case_id image not found under pictures_root: {single_case_id}")
        candidate_image_files = [filtered[0]]
    else:
        candidate_image_files = all_image_files

    used_case_ids = set()
    for image_path in candidate_image_files:
        image_name = os.path.basename(image_path)
        stem, ext = os.path.splitext(image_name)
        case_id = stem
        if case_id in used_case_ids:
            case_id = f"{stem}_{ext.lstrip('.').lower()}"
        used_case_ids.add(case_id)
        results.append({"case_id": case_id, "image_path": image_path})

    if not results:
        raise RuntimeError("No valid cases found with existing image files")

    return results


def _is_valid_bbox(box: Any) -> bool:
    return isinstance(box, dict) and all(k in box for k in ("x1", "y1", "x2", "y2"))


def _normalize_bbox_dict(box: Any) -> Dict[str, int] | None:
    if not _is_valid_bbox(box):
        return None
    try:
        x1 = int(box["x1"])
        y1 = int(box["y1"])
        x2 = int(box["x2"])
        y2 = int(box["y2"])
    except (TypeError, ValueError):
        return None

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _bbox_from_mask_paths(mask_paths: List[str]) -> Dict[str, int] | None:
    if not mask_paths:
        return None

    merged_mask = None
    expected_shape = None

    for p in mask_paths:
        if not os.path.exists(p):
            continue
        cur = np.array(Image.open(p).convert("L")) > 127
        if expected_shape is None:
            expected_shape = cur.shape
            merged_mask = cur.copy()
        else:
            if cur.shape != expected_shape:
                continue
            merged_mask = np.logical_or(merged_mask, cur)

    if merged_mask is None:
        return None

    ys, xs = np.where(merged_mask)
    if len(xs) == 0 or len(ys) == 0:
        return None

    return {
        "x1": int(xs.min()),
        "y1": int(ys.min()),
        "x2": int(xs.max()),
        "y2": int(ys.max()),
    }


def _postprocess_prompt_json_with_summary(
    prompt_json_path: str,
    instance_summary_path: str,
    auto_mask_map: Dict[int, str] | None = None,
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

    if auto_mask_map is None:
        auto_mask_map = {}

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

    merged_bbox_from_mask_count = 0
    for ins in instances:
        if not isinstance(ins, dict):
            continue

        bbox_source = str(ins.get("bbox_source", "")).strip().lower()
        if bbox_source != "merged_new_box":
            continue

        source_ids = ins.get("source_instance_ids", [])
        if not isinstance(source_ids, list):
            source_ids = [source_ids]

        mask_paths: List[str] = []
        seen_ids = set()
        for source_id in source_ids:
            try:
                source_id_int = int(source_id)
            except (TypeError, ValueError):
                continue
            if source_id_int in seen_ids:
                continue
            seen_ids.add(source_id_int)

            p = auto_mask_map.get(source_id_int, "")
            if p and os.path.exists(p):
                mask_paths.append(p)

        merged_bbox = _bbox_from_mask_paths(mask_paths)
        if merged_bbox is None:
            continue

        ins["instance_bbox"] = merged_bbox
        merged_bbox_from_mask_count += 1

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
        "merged_bbox_from_mask_count": merged_bbox_from_mask_count,
        "renumbered_count": renumbered_count,
        "num_instances": len(sorted_instances),
    }


def _resolve_mask1_for_prompt_instance(
    prompt_instance: Dict[str, Any],
    auto_mask_map: Dict[int, str],
    merged_mask_cache_dir: str,
) -> str:
    source_ids = prompt_instance.get("source_instance_ids", [])
    if not isinstance(source_ids, list):
        source_ids = [source_ids]

    candidate_paths: List[str] = []
    seen_ids = set()
    for source_id in source_ids:
        try:
            sid = int(source_id)
        except (TypeError, ValueError):
            continue
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        path = auto_mask_map.get(sid, "")
        if path and os.path.exists(path):
            candidate_paths.append(path)

    if not candidate_paths:
        try:
            instance_id = int(prompt_instance.get("instance_id", -1))
        except (TypeError, ValueError):
            instance_id = -1
        fallback_path = auto_mask_map.get(instance_id, "")
        if fallback_path and os.path.exists(fallback_path):
            candidate_paths.append(fallback_path)

    if not candidate_paths:
        return ""
    if len(candidate_paths) == 1:
        return candidate_paths[0]

    os.makedirs(merged_mask_cache_dir, exist_ok=True)
    merged_name = f"instance_{int(prompt_instance.get('instance_id', -1)):03d}_mask1_merged_from_sources.png"
    merged_path = os.path.join(merged_mask_cache_dir, merged_name)
    base._merge_masks(candidate_paths, merged_path)
    return merged_path


def _segment_candidate_mask_hqsam(
    image_path: str,
    image: Image.Image,
    image_np: np.ndarray,
    processor: Sam3Processor,
    model,
    hqsam_model,
    prompt_instance: Dict[str, Any],
    fallback_instance: Dict[str, Any],
    base_mask_path: str,
    output_mask_path: str,
    output_vis_path: str,
    mask_input_strength: float,
    hqsam_iters: int,
    hqsam_min_area: int,
) -> Dict[str, Any]:
    image_w, image_h = image.size
    inference_state = processor.set_image(image)

    box_coords = base._collect_box_prompt(prompt_instance, fallback_instance, image_w, image_h)
    point_coords, point_labels = base._collect_points_and_labels(prompt_instance, image_w, image_h)

    mask_input = base._prepare_mask_input(base_mask_path, mask_size=288, strength=mask_input_strength)
    point_coords_input = point_coords if len(point_coords) > 0 else None
    point_labels_input = point_labels if len(point_labels) > 0 else None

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
        raise RuntimeError("No mask generated in iterative refinement")

    best_idx = int(np.argmax(scores)) if scores is not None and len(scores) > 0 else 0
    best_score = float(scores[best_idx]) if scores is not None and len(scores) > 0 else float("nan")

    coarse_mask = (masks[best_idx] > 0).astype(np.uint8)
    refined_mask = coarse_mask
    used_hqsam = False

    if hqsam_model is not None:
        temp_image_path = ""
        try:
            temp_dir = os.path.dirname(output_mask_path) or "."
            temp_image_path = os.path.join(temp_dir, f"{os.path.splitext(os.path.basename(output_mask_path))[0]}_hqsam_tmp.jpg")
            image.save(temp_image_path, format="JPEG", quality=95)
            hq_results = sam_refiner(
                image_path=temp_image_path,
                coarse_masks=[coarse_mask],
                sam=hqsam_model,
                use_samhq=True,
                iters=hqsam_iters,
            )
            refined_masks = hq_results[0]
            if isinstance(refined_masks, np.ndarray) and len(refined_masks) > 0:
                refined_mask = refined_masks[0].astype(np.uint8)
                used_hqsam = True
        except Exception as e:
            print(f"[HQ-SAM] refine failed, fallback to coarse mask: {e}")
        finally:
            if temp_image_path and os.path.exists(temp_image_path):
                try:
                    os.remove(temp_image_path)
                except OSError:
                    pass

    if int(refined_mask.sum()) < int(hqsam_min_area):
        refined_mask = coarse_mask
        used_hqsam = False

    refined_mask_u8 = (refined_mask > 0).astype(np.uint8) * 255
    os.makedirs(os.path.dirname(output_mask_path) or ".", exist_ok=True)
    Image.fromarray(refined_mask_u8).save(output_mask_path)
    print(
        f"[HQ-SAM] saved refined mask: {output_mask_path} "
        f"(used_hqsam={used_hqsam}, temp_image={temp_image_path or 'none'})"
    )
    base._save_visualization(
        image=image_np,
        mask=refined_mask_u8,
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


def _run_single_instance_iteration_q1_init(
    image_path: str,
    prompt_iteration_path: str,
    first_instance: Dict[str, Any],
    mask1_path: str,
    first_stage_json_path: str,
    output_dir: str,
    model,
    processor,
    hqsam_model,
    api_url: str,
    api_key: str,
    api_model: str,
    reasoning_effort: str,
    api_max_retries: int,
    mask_input_strength: float,
    hqsam_iters: int,
    hqsam_min_area: int,
) -> Dict[str, Any]:
    instance_id = int(first_instance.get("instance_id", -1))
    role = str(first_instance.get("role", f"instance_{instance_id}"))

    os.makedirs(output_dir, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    q1_counts = base._issue_counts_from_instance(first_instance)
    q1 = base._score_from_counts(q1_counts)

    reference_bbox_q2 = _normalize_bbox_dict(first_instance.get("instance_bbox"))
    if reference_bbox_q2 is None:
        reference_bbox_q2 = _bbox_from_mask_paths([mask1_path])

    best_mask_path = mask1_path
    best_q = q1
    best_tag = "mask1"

    trace: List[Dict[str, Any]] = [
        {
            "stage": "json1",
            "mask_path": mask1_path,
            "json_path": first_stage_json_path,
            "Q": q1,
            "counts": q1_counts,
            "source": "first_stage_merged_mask_eval",
        }
    ]

    if q1 >= base.A_STOP_Q:
        final_mask_out = os.path.join(output_dir, "final_mask.png")
        final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
        final_mask = np.array(Image.open(mask1_path).convert("L"))
        Image.fromarray(final_mask).save(final_mask_out)
        base._save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
        return {
            "instance_id": instance_id,
            "role": role,
            "Q1": q1,
            "best_Q": best_q,
            "best_from": best_tag,
            "stopped_reason": "q1_reach_A_stop",
            "final_mask_path": final_mask_out,
            "final_mask_vis_path": final_mask_vis_out,
            "trace": trace,
        }

    prompt1_instance = first_instance
    cand2_mask = os.path.join(output_dir, "mask2_candidate.png")
    cand2_vis = os.path.join(output_dir, "mask2_candidate_vis.png")
    seg2 = _segment_candidate_mask_hqsam(
        image_path=image_path,
        image=image,
        image_np=image_np,
        processor=processor,
        model=model,
        hqsam_model=hqsam_model,
        prompt_instance=prompt1_instance,
        fallback_instance=first_instance,
        base_mask_path=best_mask_path,
        output_mask_path=cand2_mask,
        output_vis_path=cand2_vis,
        mask_input_strength=mask_input_strength,
        hqsam_iters=hqsam_iters,
        hqsam_min_area=hqsam_min_area,
    )

    json2_path = os.path.join(output_dir, "json2_eval_mask2.json")
    api2 = base._call_iteration_api(
        prompt_path=prompt_iteration_path,
        image_path=image_path,
        mask_path=cand2_mask,
        target_instance_id=instance_id,
        target_role=role,
        output_json_path=json2_path,
        api_url=api_url,
        api_key=api_key,
        model=api_model,
        reasoning_effort=reasoning_effort,
        max_retries=api_max_retries,
        reference_bbox=reference_bbox_q2,
    )
    json2 = api2["json"]
    q2, q2_counts = base._score_from_single_json(json2, instance_id)
    reference_bbox_q3 = reference_bbox_q2
    json2_instance = base._find_instance(json2, instance_id)
    json2_bbox = _normalize_bbox_dict(json2_instance.get("instance_bbox", {}))
    if json2_bbox is not None:
        reference_bbox_q3 = json2_bbox
    trace.append(
        {
            "stage": "json2",
            "mask_path": cand2_mask,
            "json_path": json2_path,
            "Q": q2,
            "counts": q2_counts,
            "api_attempt": api2["api_attempt"],
            "seg_score": seg2["score"],
        }
    )

    best_json = json2

    if q2 >= base.A_STOP_Q:
        best_mask_path = cand2_mask
        best_json = json2
        best_q = q2
        best_tag = "mask2"
        final_mask_out = os.path.join(output_dir, "final_mask.png")
        final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
        final_mask = np.array(Image.open(best_mask_path).convert("L"))
        Image.fromarray(final_mask).save(final_mask_out)
        base._save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
        return {
            "instance_id": instance_id,
            "role": role,
            "Q1": q1,
            "Q2": q2,
            "best_Q": best_q,
            "best_from": best_tag,
            "stopped_reason": "q2_reach_A_accept_mask2_stop",
            "final_mask_path": final_mask_out,
            "final_mask_vis_path": final_mask_vis_out,
            "trace": trace,
        }

    if q2 >= best_q:
        best_mask_path = cand2_mask
        best_json = json2
        best_q = q2
        best_tag = "mask2"
    else:
        final_mask_out = os.path.join(output_dir, "final_mask.png")
        final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
        final_mask = np.array(Image.open(best_mask_path).convert("L"))
        Image.fromarray(final_mask).save(final_mask_out)
        base._save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
        return {
            "instance_id": instance_id,
            "role": role,
            "Q1": q1,
            "Q2": q2,
            "best_Q": best_q,
            "best_from": best_tag,
            "stopped_reason": "q2_lower_than_best_stop",
            "final_mask_path": final_mask_out,
            "final_mask_vis_path": final_mask_vis_out,
            "trace": trace,
        }

    prompt2_instance = base._find_instance(best_json, instance_id)
    cand3_mask = os.path.join(output_dir, "mask3_candidate.png")
    cand3_vis = os.path.join(output_dir, "mask3_candidate_vis.png")
    seg3 = _segment_candidate_mask_hqsam(
        image_path=image_path,
        image=image,
        image_np=image_np,
        processor=processor,
        model=model,
        hqsam_model=hqsam_model,
        prompt_instance=prompt2_instance,
        fallback_instance=first_instance,
        base_mask_path=best_mask_path,
        output_mask_path=cand3_mask,
        output_vis_path=cand3_vis,
        mask_input_strength=mask_input_strength,
        hqsam_iters=hqsam_iters,
        hqsam_min_area=hqsam_min_area,
    )

    json3_path = os.path.join(output_dir, "json3_eval_mask3.json")
    api3 = base._call_iteration_api(
        prompt_path=prompt_iteration_path,
        image_path=image_path,
        mask_path=cand3_mask,
        target_instance_id=instance_id,
        target_role=role,
        output_json_path=json3_path,
        api_url=api_url,
        api_key=api_key,
        model=api_model,
        reasoning_effort=reasoning_effort,
        max_retries=api_max_retries,
        reference_bbox=reference_bbox_q3,
    )
    json3 = api3["json"]
    q3, q3_counts = base._score_from_single_json(json3, instance_id)
    trace.append(
        {
            "stage": "json3",
            "mask_path": cand3_mask,
            "json_path": json3_path,
            "Q": q3,
            "counts": q3_counts,
            "api_attempt": api3["api_attempt"],
            "seg_score": seg3["score"],
        }
    )

    if q3 >= base.A_STOP_Q or q3 >= best_q:
        best_mask_path = cand3_mask
        best_q = q3
        best_tag = "mask3"

    final_mask_out = os.path.join(output_dir, "final_mask.png")
    final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
    final_mask = np.array(Image.open(best_mask_path).convert("L"))
    Image.fromarray(final_mask).save(final_mask_out)
    base._save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
    return {
        "instance_id": instance_id,
        "role": role,
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "best_Q": best_q,
        "best_from": best_tag,
        "stopped_reason": "round3_complete_stop",
        "final_mask_path": final_mask_out,
        "final_mask_vis_path": final_mask_vis_out,
        "trace": trace,
    }


def run_pipeline_first_stage_only(
    pictures_root: str,
    single_case_id: str,
    prompt_first_stage_path: str,
    prompt_iteration_path: str,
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
    mask_input_strength: float = 10.0,
    hqsam_checkpoint: str = "/mnt/huggingface/sam_hq_vit_h.pth",
    hqsam_model_type: str = "vit_h",
    hqsam_iters: int = 5,
    hqsam_min_area: int = 20,
    image_filename: str = "1_original.jpg",
    device: str = None,
) -> Dict[str, Any]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(prompt_first_stage_path):
        raise FileNotFoundError(f"Prompt not found: {prompt_first_stage_path}")
    if not os.path.exists(prompt_iteration_path):
        raise FileNotFoundError(f"Prompt not found: {prompt_iteration_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.exists(hqsam_checkpoint):
        raise FileNotFoundError(f"HQ-SAM checkpoint not found: {hqsam_checkpoint}")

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

    hqsam_model = sam_model_registry[hqsam_model_type](checkpoint=hqsam_checkpoint)
    hqsam_model.to(device=device)
    hqsam_model.eval()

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
        try:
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
        except Exception as e:
            err_path = os.path.join(first_stage_dir, "first_stage_error.txt")
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(str(e))
            print(f"Skip case {case_id}: first-stage API failed: {e}")
            continue

        auto_mask_map: Dict[int, str] = {}
        for item in first_seg["results"]:
            try:
                iid = int(item.get("instance_id", -1))
                mpath = str(item.get("mask_path", ""))
            except (TypeError, ValueError):
                continue
            if iid >= 0 and mpath and os.path.exists(mpath):
                auto_mask_map[iid] = mpath

        post_stats = _postprocess_prompt_json_with_summary(
            prompt_json_path=first_stage_json_path,
            instance_summary_path=first_seg["summary_path"],
            auto_mask_map=auto_mask_map,
        )
        print(
            f"[POST] Updated {first_stage_json_path}: "
            f"filled_bbox={post_stats['filled_bbox_count']}, "
            f"merged_bbox_from_mask={post_stats['merged_bbox_from_mask_count']}, "
            f"renumbered={post_stats['renumbered_count']}, "
            f"num_instances={post_stats['num_instances']}"
        )

        with open(first_stage_json_path, "r", encoding="utf-8") as f:
            first_json = json.load(f)
        prompt_instances = first_json.get("instances", [])
        if not isinstance(prompt_instances, list) or len(prompt_instances) == 0:
            print(f"Skip case {case_id}: no instances in postprocessed first-stage json")
            continue

        per_instance_results: List[Dict[str, Any]] = []
        final_instance_masks: List[str] = []

        print(f"=== Case {case_id}: iterative single-instance refine ===")
        merged_mask_cache_dir = os.path.join(first_stage_dir, "iter_mask1_cache")
        for ins in prompt_instances:
            if not isinstance(ins, dict):
                continue

            try:
                instance_id = int(ins.get("instance_id", -1))
            except (TypeError, ValueError):
                continue
            if instance_id < 0:
                continue

            mask1_path = _resolve_mask1_for_prompt_instance(
                prompt_instance=ins,
                auto_mask_map=auto_mask_map,
                merged_mask_cache_dir=merged_mask_cache_dir,
            )
            if not mask1_path or not os.path.exists(mask1_path):
                print(f"Skip case {case_id} instance {instance_id}: mask1 not found from source_instance_ids")
                continue

            first_instance = {
                "instance_id": instance_id,
                "role": str(ins.get("role", f"instance_{instance_id}")),
                "instance_bbox": ins.get("instance_bbox", {}),
                "issues": ins.get("issues", []),
                "center_points": ins.get("center_points", []),
            }

            instance_out = os.path.join(case_output, f"instance_{instance_id:03d}")
            try:
                result = _run_single_instance_iteration_q1_init(
                    image_path=image_path,
                    prompt_iteration_path=prompt_iteration_path,
                    first_instance=first_instance,
                    mask1_path=mask1_path,
                    first_stage_json_path=first_stage_json_path,
                    output_dir=instance_out,
                    model=sam_model,
                    processor=processor,
                    hqsam_model=hqsam_model,
                    api_url=api_url,
                    api_key=api_key,
                    api_model=api_model,
                    reasoning_effort=reasoning_effort,
                    api_max_retries=api_max_retries,
                    mask_input_strength=mask_input_strength,
                    hqsam_iters=hqsam_iters,
                    hqsam_min_area=hqsam_min_area,
                )
                final_instance_masks.append(result["final_mask_path"])
                per_instance_results.append(result)
                print(
                    f"Instance {instance_id} done: best_Q={result['best_Q']:.2f}, "
                    f"best_from={result['best_from']}, reason={result['stopped_reason']}"
                )
            except Exception as e:
                err_path = os.path.join(instance_out, "instance_error.txt")
                os.makedirs(instance_out, exist_ok=True)
                with open(err_path, "w", encoding="utf-8") as f:
                    f.write(str(e))
                print(f"Instance {instance_id} failed: {e}")

        if not final_instance_masks:
            print(f"Case {case_id} has no final instance masks")
            continue

        final_merged_mask_path = os.path.join(case_output, "final_merged_mask.png")
        base._merge_masks(final_instance_masks, final_merged_mask_path)
        final_merged_mask_vis_path = os.path.join(case_output, "final_merged_mask_vis.png")
        base._save_mask_overlay(
            image=np.array(Image.open(image_path).convert("RGB")),
            mask=np.array(Image.open(final_merged_mask_path).convert("L")),
            vis_output_path=final_merged_mask_vis_path,
        )

        case_summary_path = os.path.join(case_output, "case_iteration_summary.json")
        with open(case_summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "case_id": case_id,
                    "image_path": image_path,
                    "first_stage_summary_path": first_seg["summary_path"],
                    "first_stage_json_path": first_stage_json_path,
                    "first_stage_api_attempt": first_api["api_attempt"],
                    "first_stage_merged_mask_path": first_stage_merged_mask_path,
                    "first_stage_merged_mask_vis_path": first_stage_merged_mask_vis_path,
                    "first_stage_processed_instances": first_seg["processed_instances"],
                    "prompt_instances_count": len(prompt_instances),
                    "iterated_instances_count": len(per_instance_results),
                    "final_merged_mask_path": final_merged_mask_path,
                    "final_merged_mask_vis_path": final_merged_mask_vis_path,
                    "instances": per_instance_results,
                },
                f,
                ensure_ascii=False,
                indent=2,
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
                "prompt_instances_count": len(prompt_instances),
                "iterated_instances_count": len(per_instance_results),
                "case_summary_path": case_summary_path,
                "final_merged_mask_path": final_merged_mask_path,
                "final_merged_mask_vis_path": final_merged_mask_vis_path,
            }
        )

    if not all_case_results:
        raise RuntimeError("No case finished successfully")

    os.makedirs(output_root, exist_ok=True)
    final_summary_path = os.path.join(output_root, "pipeline_iter_seg_first_v0417_summary.json")
    with open(final_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pictures_root": pictures_root,
                "single_case_id": single_case_id,
                "prompt_first_stage_path": prompt_first_stage_path,
                "prompt_iteration_path": prompt_iteration_path,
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
    pictures_root = "/mnt/sam3_interactive_refine/pictures/generated_images_0311"
    # Leave empty to process all images under pictures_root.
    # In flat-folder mode, single_case_id can be image filename or filename stem.
    single_case_id = ""
# 6ff396f920264f1198fcde41f892775a5b3d47c241dee2cc9483d13b6f5d0b6d
    prompt_first_stage_path = "/mnt/sam3_interactive_refine/prompts/prompt-v13.txt"
    prompt_iteration_path = "/mnt/sam3_interactive_refine/prompts/prompt-iteration-v3.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output_iter/pipeline_iter_v0428_2"

    api_url = "https://www.dmxapi.cn/v1/responses"
    api_key = "sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s"
    api_model = "gpt-5.4"
    reasoning_effort = "high"
    api_max_retries = 2

    # auto first-stage instance segmentation params
    text_prompt = "person"
    confidence_threshold = 0.5
    min_mask_area = 32
    mask_input_strength = 10.0

    hqsam_checkpoint = "/mnt/huggingface/sam_hq_vit_h.pth"
    hqsam_model_type = "vit_h"
    hqsam_iters = 5
    hqsam_min_area = 20

    device = None  # None / "cpu" / "cuda"
    # ================================

    result = run_pipeline_first_stage_only(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        prompt_first_stage_path=prompt_first_stage_path,
        prompt_iteration_path=prompt_iteration_path,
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
        mask_input_strength=mask_input_strength,
        hqsam_checkpoint=hqsam_checkpoint,
        hqsam_model_type=hqsam_model_type,
        hqsam_iters=hqsam_iters,
        hqsam_min_area=hqsam_min_area,
        device=device,
    )
    print(
        f"Pipeline finished. num_cases_processed={result.get('num_cases_processed', 0)}, "
        f"summary_path={result.get('summary_path', '')}"
    )


if __name__ == "__main__":
    main()