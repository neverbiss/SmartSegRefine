import base64
import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def _image_to_data_url(image_path: str) -> str:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    ext = os.path.splitext(image_path)[1].lower()
    if ext in {".jpg", ".jpeg"}:
        mime = "image/jpeg"
    elif ext == ".png":
        mime = "image/png"
    elif ext == ".webp":
        mime = "image/webp"
    else:
        mime = "application/octet-stream"

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{b64}"


def _load_prompt_with_image_size(prompt_path: str, image_w: int, image_h: int) -> str:
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt = f.read()

    target = '(3) 图像尺寸 image_size = { "W": 896, "H": 1200 }   // 这里的数值由我填写，你必须直接使用'
    replacement = (
        f'(3) 图像尺寸 image_size = {{ "W": {image_w}, "H": {image_h} }}   '
        "// 这里的数值由我填写，你必须直接使用"
    )

    if target in prompt:
        prompt = prompt.replace(target, replacement)
    else:
        prompt += (
            "\n\n补充输入:\n"
            f'(3) 图像尺寸 image_size = {{ "W": {image_w}, "H": {image_h} }}\n'
            "请直接使用该 image_size，不要自行推断。\n"
        )

    return prompt


def _extract_text_from_responses_json(resp_json: Dict[str, Any]) -> str:
    output_text = resp_json.get("output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    outputs = resp_json.get("output", [])
    text_parts = []
    if isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict):
                continue
            contents = item.get("content", [])
            if not isinstance(contents, list):
                continue
            for c in contents:
                if isinstance(c, dict):
                    t = c.get("text", None)
                    if isinstance(t, str) and t:
                        text_parts.append(t)
    if text_parts:
        return "\n".join(text_parts).strip()

    try:
        raw_text = resp_json["choices"][0]["message"]["content"]
        if isinstance(raw_text, str) and raw_text.strip():
            return raw_text.strip()
        if isinstance(raw_text, list):
            list_parts = []
            for item in raw_text:
                if isinstance(item, dict):
                    t = item.get("text", "")
                    if isinstance(t, str) and t:
                        list_parts.append(t)
            if list_parts:
                return "\n".join(list_parts).strip()
    except (KeyError, IndexError, TypeError):
        pass

    raise ValueError(f"Unexpected API response format: {resp_json}")


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    s = text.strip()

    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3:
            s = "\n".join(lines[1:-1]).strip()

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    left = s.find("{")
    right = s.rfind("}")
    if left == -1 or right == -1 or right <= left:
        raise ValueError("Model output does not contain a valid JSON object.")

    return json.loads(s[left : right + 1])


def generate_quality_json(
    prompt_path: str,
    image_path: str,
    mask_path: str,
    output_json_path: str,
    api_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str = "high",
    max_retries: int = 2,
) -> Dict[str, Any]:
    if not api_key:
        raise EnvironmentError("API key is not set.")

    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    image = Image.open(image_path)
    image_w, image_h = image.size

    prompt_text = _load_prompt_with_image_size(prompt_path, image_w, image_h)
    image_data_url = _image_to_data_url(image_path)
    mask_data_url = _image_to_data_url(mask_path)

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "reasoning": {"effort": reasoning_effort},
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt_text},
                    {"type": "input_image", "image_url": image_data_url},
                    {"type": "input_image", "image_url": mask_data_url},
                ],
            }
        ],
    }

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)
    output_dir = os.path.dirname(output_json_path) or "."

    total_attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None

    for attempt in range(1, total_attempts + 1):
        response = None
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=360)

            resp_text_path = os.path.join(output_dir, f"api_response_attempt_{attempt}.txt")
            with open(resp_text_path, "w", encoding="utf-8") as f:
                f.write(response.text)

            if response.status_code >= 400:
                raise RuntimeError(f"API request failed [{response.status_code}]: {response.text}")

            resp_json = response.json()
            resp_json_path = os.path.join(output_dir, f"api_response_attempt_{attempt}.json")
            with open(resp_json_path, "w", encoding="utf-8") as f:
                json.dump(resp_json, f, ensure_ascii=False, indent=2)

            raw_text = _extract_text_from_responses_json(resp_json)
            raw_text_path = os.path.join(output_dir, f"api_raw_text_attempt_{attempt}.txt")
            with open(raw_text_path, "w", encoding="utf-8") as f:
                f.write(raw_text)

            result_json = _extract_json_from_text(raw_text)

            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            return {
                "output_json_path": output_json_path,
                "image_size": {"W": image_w, "H": image_h},
                "model": model,
                "api_attempt": attempt,
            }
        except Exception as e:
            last_error = e
            err_path = os.path.join(output_dir, f"api_error_attempt_{attempt}.txt")
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(str(e))

            if attempt < total_attempts:
                print(
                    f"API attempt {attempt}/{total_attempts} failed, retrying... error={e}"
                )
            else:
                print(f"API attempt {attempt}/{total_attempts} failed, no retries left.")

    if last_error is not None:
        raise last_error

    raise RuntimeError("generate_quality_json failed with unknown error.")


def _prepare_mask_input(mask_input_path: str, mask_size: int = 288, strength: float = 10.0) -> np.ndarray:
    if not os.path.exists(mask_input_path):
        raise FileNotFoundError(f"Mask input not found: {mask_input_path}")

    mask_img = Image.open(mask_input_path).convert("L")
    mask_img = mask_img.resize((mask_size, mask_size), Image.NEAREST)
    mask_np = np.array(mask_img)
    mask_bin = mask_np > 127

    return np.where(mask_bin, float(strength), -float(strength)).astype(np.float32)[None, :, :]


def _resolve_instance_mask_input(mask_input_dir: str, instance_id: int) -> str:
    if not mask_input_dir or (not os.path.isdir(mask_input_dir)):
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


def _collect_points_and_labels(instance: Dict[str, Any], image_w: int, image_h: int) -> Tuple[np.ndarray, np.ndarray]:
    coords: List[List[float]] = []
    labels: List[int] = []

    for issue in instance.get("issues", []):
        for pt in issue.get("points", []):
            x = pt.get("x", None)
            y = pt.get("y", None)
            label_text = str(pt.get("label", "")).strip().lower()
            if x is None or y is None:
                continue

            x = float(np.clip(float(x), 0, image_w - 1))
            y = float(np.clip(float(y), 0, image_h - 1))
            if label_text not in {"positive", "negative"}:
                continue

            coords.append([x, y])
            labels.append(1 if label_text == "positive" else 0)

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


def _get_box_from_instance(instance: Dict[str, Any], image_w: int, image_h: int) -> np.ndarray:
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


def _find_mask_path(case_dir: str) -> str:
    exact = os.path.join(case_dir, "2_mask_sam3.png")
    if os.path.exists(exact):
        return exact

    cands = sorted(
        [
            os.path.join(case_dir, f)
            for f in os.listdir(case_dir)
            if f.startswith("2_mask_sam3") and f.endswith(".png")
        ]
    )
    return cands[0] if cands else ""


def _segment_from_json_file(
    prompt_json_path: str,
    image_path: str,
    output_dir: str,
    model,
    processor,
    mask_input_path: str = None,
    mask_input_dir: str = None,
    mask_input_strength: float = 10.0,
):
    with open(prompt_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    instances = data.get("instances", [])
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    image_w, image_h = image.size

    inference_state = processor.set_image(image)
    os.makedirs(output_dir, exist_ok=True)

    results = []
    for instance in instances:
        instance_id = int(instance.get("instance_id", -1))

        box_coords = _get_box_from_instance(instance, image_w, image_h)
        point_coords, point_labels = _collect_points_and_labels(instance, image_w, image_h)

        use_points = len(point_coords) > 0
        point_coords_input = point_coords if use_points else None
        point_labels_input = point_labels if use_points else None

        per_instance_mask_path = _resolve_instance_mask_input(mask_input_dir, instance_id)
        selected_mask_path = per_instance_mask_path if per_instance_mask_path else (mask_input_path or "")
        mask_input = None
        if selected_mask_path:
            mask_input = _prepare_mask_input(selected_mask_path, mask_size=288, strength=mask_input_strength)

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
                "instance_id": instance_id,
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
        "summary_path": summary_path,
        "processed_instances": len(results),
    }


def run_pipeline_for_all_folders(
    pictures_root: str,
    prompt_path: str,
    ckpt_path: str,
    output_root: str,
    api_url: str,
    api_key: str,
    api_model: str = "gpt-5.4",
    reasoning_effort: str = "high",
    api_max_retries: int = 2,
    mask_input_path: str = None,
    mask_input_dir: str = None,
    mask_input_strength: float = 10.0,
    device: str = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.isdir(pictures_root):
        raise FileNotFoundError(f"Pictures root not found: {pictures_root}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    sam_model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        enable_inst_interactivity=True,
        device=device,
    )
    sam_model.eval()
    processor = Sam3Processor(sam_model, device=device)

    case_dirs = [
        os.path.join(pictures_root, d)
        for d in sorted(os.listdir(pictures_root))
        if os.path.isdir(os.path.join(pictures_root, d))
    ]

    all_results = []
    for case_dir in case_dirs:
        case_id = os.path.basename(case_dir)
        image_path = os.path.join(case_dir, "1_original.jpg")
        mask_path = _find_mask_path(case_dir)

        if not os.path.exists(image_path) or not mask_path:
            print(f"Skip {case_id}: missing 1_original.jpg or 2_mask_sam3*.png")
            continue

        case_output_dir = os.path.join(output_root, case_id)
        os.makedirs(case_output_dir, exist_ok=True)

        prompt_json_path = os.path.join(case_output_dir, f"prompt_{case_id}.json")
        seg_output_dir = os.path.join(case_output_dir, "instance_results")

        print(f"\n=== Case {case_id}: step1 API -> JSON ===")
        api_info = generate_quality_json(
            prompt_path=prompt_path,
            image_path=image_path,
            mask_path=mask_path,
            output_json_path=prompt_json_path,
            api_url=api_url,
            api_key=api_key,
            model=api_model,
            reasoning_effort=reasoning_effort,
            max_retries=api_max_retries,
        )

        print(f"=== Case {case_id}: step2 JSON -> segmentation ===")
        seg_info = _segment_from_json_file(
            prompt_json_path=prompt_json_path,
            image_path=image_path,
            output_dir=seg_output_dir,
            model=sam_model,
            processor=processor,
            mask_input_path=mask_input_path,
            mask_input_dir=mask_input_dir,
            mask_input_strength=mask_input_strength,
        )

        all_results.append(
            {
                "case_id": case_id,
                "image_path": image_path,
                "mask_path": mask_path,
                "prompt_json_path": api_info["output_json_path"],
                "segmentation_summary_path": seg_info["summary_path"],
                "processed_instances": seg_info["processed_instances"],
            }
        )

    final_summary = {
        "pictures_root": pictures_root,
        "output_root": output_root,
        "num_cases_processed": len(all_results),
        "results": all_results,
    }
    final_summary_path = os.path.join(output_root, "pipeline_summary.json")
    os.makedirs(output_root, exist_ok=True)
    with open(final_summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    return {
        "summary_path": final_summary_path,
        "num_cases_processed": len(all_results),
        "device": device,
    }


def main():
    # ====== Fill your inputs here ======
    pictures_root = "/mnt/sam3_interactive_refine/pictures"
    prompt_path = "/mnt/sam3_interactive_refine/prompts/prompt-v9.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output/pipeline_all_results_v9"

    api_url = "https://www.dmxapi.cn/v1/responses"
    api_key = "sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s"
    api_model = "gpt-5.4"
    reasoning_effort = "high"
    api_max_retries = 2

    # Optional mask_input for second segmentation step.
    mask_input_path = None
    mask_input_dir = None
    mask_input_strength = 10.0

    device = None  # None / "cpu" / "cuda"
    # ================================

    result = run_pipeline_for_all_folders(
        pictures_root=pictures_root,
        prompt_path=prompt_path,
        ckpt_path=ckpt_path,
        output_root=output_root,
        api_url=api_url,
        api_key=api_key,
        api_model=api_model,
        reasoning_effort=reasoning_effort,
        api_max_retries=api_max_retries,
        mask_input_path=mask_input_path,
        mask_input_dir=mask_input_dir,
        mask_input_strength=mask_input_strength,
        device=device,
    )
    print(result)


if __name__ == "__main__":
    main()
