import base64
import json
import os
import re
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# Stop refinement once quality reaches grade-A threshold.
A_STOP_Q = 92.0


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


def _load_iteration_prompt(
    prompt_path: str,
    image_w: int,
    image_h: int,
    instance_id: int,
    role: str,
    reference_bbox: Dict[str, Any] | None = None,
) -> str:
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt = f.read()

    image_line = (
        f'(3) 图像尺寸 image_size = {{ "W": {image_w}, "H": {image_h} }}   '
        "// 这里的数值由我填写，你必须直接使用"
    )
    role_json = json.dumps(str(role), ensure_ascii=False)
    target_block = (
        "(4) 目标实例标识 target_instance = {\n"
        f'      "instance_id": {int(instance_id)},\n'
        f'      "role": {role_json}\n'
        "    }   // 这是本轮唯一要处理的人，你必须以它为准"
    )

    reference_block = ""
    n_reference = 1
    if reference_bbox is not None:
        try:
            x1 = int(reference_bbox["x1"])
            y1 = int(reference_bbox["y1"])
            x2 = int(reference_bbox["x2"])
            y2 = int(reference_bbox["y2"])
        except (KeyError, TypeError, ValueError):
            x1, y1, x2, y2 = 0, 0, image_w - 1, image_h - 1

        x1 = int(np.clip(x1, 0, image_w - 1))
        y1 = int(np.clip(y1, 0, image_h - 1))
        x2 = int(np.clip(x2, 0, image_w - 1))
        y2 = int(np.clip(y2, 0, image_h - 1))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        reference_block = (
            "(5) 参考锚框 reference_bbox = {\n"
            f'      "x1": {x1},\n'
            f'      "y1": {y1},\n'
            f'      "x2": {x2},\n'
            f'      "y2": {y2}\n'
            "    }\n"
            "    // 这是第一次结果中该目标实例的 box，用于后续迭代时锁定同一个人"
        )

    image_pattern = r"\(3\)\s*图像尺寸 image_size = \{[^\n]*\}\s*// 这里的数值由我填写，你必须直接使用"
    prompt, n_image = re.subn(image_pattern, image_line, prompt)

    target_pattern = (
        r"\(4\)\s*目标实例标识 target_instance = \{[\s\S]*?\}\s*"
        r"// 这是本轮唯一要处理的人，你必须以它为准"
    )
    prompt, n_target = re.subn(target_pattern, target_block, prompt)

    if reference_bbox is not None:
        reference_pattern = (
            r"\(5\)\s*参考锚框 reference_bbox = \{[\s\S]*?\}\s*"
            r"// 这是第一次结果中该目标实例的 box，用于后续迭代时锁定同一个人"
        )
        prompt, n_reference = re.subn(reference_pattern, reference_block, prompt)

    if n_image == 0 or n_target == 0 or (reference_bbox is not None and n_reference == 0):
        reference_extra = f"{reference_block}\n" if reference_bbox is not None else ""
        tail_line = (
            "请严格按上述 image_size 与 target_instance 输出。\n"
            if reference_bbox is None
            else "请严格按上述 image_size、target_instance 与 reference_bbox 输出。\n"
        )
        prompt += (
            "\n\n补充输入:\n"
            f"{image_line}\n"
            f"{target_block}\n"
            f"{reference_extra}"
            f"{tail_line}"
        )
    return prompt


def _load_first_stage_prompt(prompt_path: str, image_w: int, image_h: int) -> str:
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt = f.read()

    image_line = (
        f'(3) 图像尺寸 image_size = {{ "W": {image_w}, "H": {image_h} }}   '
        "// 这里的数值由我填写，你必须直接使用"
    )
    image_pattern = r"\(3\)\s*图像尺寸 image_size = \{[^\n]*\}\s*// 这里的数值由我填写，你必须直接使用"
    prompt, n_image = re.subn(image_pattern, image_line, prompt)

    if n_image == 0:
        prompt += (
            "\n\n补充输入:\n"
            f"{image_line}\n"
            "请严格按上述 image_size 输出。\n"
        )
    return prompt


def _extract_text_from_responses_json(resp_json: Dict[str, Any]) -> str:
    output_text = resp_json.get("output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    outputs = resp_json.get("output", [])
    text_parts: List[str] = []
    if isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict):
                continue
            contents = item.get("content", [])
            if not isinstance(contents, list):
                continue
            for content in contents:
                if isinstance(content, dict):
                    text = content.get("text", None)
                    if isinstance(text, str) and text:
                        text_parts.append(text)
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


def _call_iteration_api(
    prompt_path: str,
    image_path: str,
    mask_path: str,
    target_instance_id: int,
    target_role: str,
    output_json_path: str,
    api_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str = "high",
    max_retries: int = 2,
    reference_bbox: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if not api_key:
        raise EnvironmentError("API key is not set.")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    image = Image.open(image_path)
    image_w, image_h = image.size

    prompt_text = _load_iteration_prompt(
        prompt_path=prompt_path,
        image_w=image_w,
        image_h=image_h,
        instance_id=target_instance_id,
        role=target_role,
        reference_bbox=reference_bbox,
    )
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

    print("\n[LLM][Iteration] Preparing request")
    print(f"  - prompt_file: {prompt_path}")
    print(f"  - image_file: {image_path}")
    print(f"  - mask_file: {mask_path}")
    print(f"  - target_instance_id: {target_instance_id}")
    print(f"  - target_role: {target_role}")
    if reference_bbox is not None:
        print(f"  - reference_bbox: {reference_bbox}")
    else:
        print("  - reference_bbox: <not provided>")
    print(f"  - response_json_output: {output_json_path}")

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)

    total_attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None
    last_raw_text: str | None = None
    last_resp_json: Dict[str, Any] | None = None
    last_http_text: str | None = None

    for attempt in range(1, total_attempts + 1):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=500)

            if response.status_code >= 400:
                raise RuntimeError(f"API request failed [{response.status_code}]: {response.text}")

            resp_json = response.json()
            last_resp_json = resp_json

            raw_text = _extract_text_from_responses_json(resp_json)
            last_raw_text = raw_text

            result_json = _extract_json_from_text(raw_text)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            print(f"[LLM][Iteration] Response saved to: {output_json_path} (attempt={attempt})")

            return {
                "json": result_json,
                "json_path": output_json_path,
                "api_attempt": attempt,
            }
        except Exception as e:
            last_error = e
            if response is not None:
                last_http_text = response.text

            failure_dir = os.path.dirname(output_json_path) or "."
            raw_text_path = os.path.join(failure_dir, "first_stage_raw_response.txt")
            raw_json_path = os.path.join(failure_dir, "first_stage_raw_response.json")

            if last_raw_text:
                try:
                    with open(raw_text_path, "w", encoding="utf-8") as f:
                        f.write(last_raw_text)
                except OSError:
                    pass
            elif last_http_text:
                try:
                    with open(raw_text_path, "w", encoding="utf-8") as f:
                        f.write(last_http_text)
                except OSError:
                    pass

            if last_resp_json is not None:
                try:
                    with open(raw_json_path, "w", encoding="utf-8") as f:
                        json.dump(last_resp_json, f, ensure_ascii=False, indent=2)
                except OSError:
                    pass

            if attempt < total_attempts:
                print(f"API attempt {attempt}/{total_attempts} failed, retrying... error={e}")
            else:
                print(f"API attempt {attempt}/{total_attempts} failed, no retries left.")

    if last_error is not None:
        raise last_error
    raise RuntimeError("_call_iteration_api failed with unknown error.")


def _call_first_stage_api(
    prompt_path: str,
    image_path: str,
    mask_path: str,
    output_json_path: str,
    api_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str = "high",
    max_retries: int = 2,
    instance_summary_path: str | None = None,
) -> Dict[str, Any]:
    summary_path = instance_summary_path.strip() if isinstance(instance_summary_path, str) else None
    if summary_path == "":
        summary_path = None

    if not api_key:
        raise EnvironmentError("API key is not set.")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    if summary_path is not None and not os.path.exists(summary_path):
        raise FileNotFoundError(f"Instance summary not found: {summary_path}")

    image = Image.open(image_path)
    image_w, image_h = image.size

    prompt_text = _load_first_stage_prompt(prompt_path, image_w, image_h)
    image_data_url = _image_to_data_url(image_path)
    mask_data_url = _image_to_data_url(mask_path)
    instance_summary_text = ""
    if summary_path is not None:
        with open(summary_path, "r", encoding="utf-8") as f:
            instance_summary_obj = json.load(f)
        instance_summary_text = json.dumps(instance_summary_obj, ensure_ascii=False, indent=2)

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }
    content_items = [
        {"type": "input_text", "text": prompt_text},
        {"type": "input_image", "image_url": image_data_url},
        {"type": "input_image", "image_url": mask_data_url},
    ]
    if summary_path is not None:
        content_items.insert(
            1,
            {
                "type": "input_text",
                "text": (
                    "Here is instance_summary.json generated in output for this case. "
                    "Use it as structured context when evaluating the segmentation result:\n"
                    f"{instance_summary_text}"
                ),
            },
        )

    payload = {
        "model": model,
        "reasoning": {"effort": reasoning_effort},
        "input": [
            {
                "role": "user",
                "content": content_items,
            }
        ],
    }

    print("\n[LLM][FirstStage] Preparing request")
    print(f"  - prompt_file: {prompt_path}")
    print(f"  - image_file: {image_path}")
    print(f"  - mask_file: {mask_path}")
    if summary_path is not None:
        print(f"  - instance_summary_file: {summary_path}")
    else:
        print("  - instance_summary_file: <not provided>")
    print(f"  - response_json_output: {output_json_path}")

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)

    total_attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None
    last_raw_text: str | None = None
    last_resp_json: Dict[str, Any] | None = None
    last_http_text: str | None = None

    for attempt in range(1, total_attempts + 1):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=500)

            if response.status_code >= 400:
                raise RuntimeError(f"API request failed [{response.status_code}]: {response.text}")

            resp_json = response.json()
            last_resp_json = resp_json

            raw_text = _extract_text_from_responses_json(resp_json)
            last_raw_text = raw_text

            result_json = _extract_json_from_text(raw_text)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            print(f"[LLM][FirstStage] Response saved to: {output_json_path} (attempt={attempt})")

            return {
                "json": result_json,
                "json_path": output_json_path,
                "api_attempt": attempt,
            }
        except Exception as e:
            last_error = e
            if "response" in locals() and response is not None:
                last_http_text = response.text

            failure_dir = os.path.dirname(output_json_path) or "."
            raw_text_path = os.path.join(failure_dir, "first_stage_raw_response.txt")
            raw_json_path = os.path.join(failure_dir, "first_stage_raw_response.json")

            if last_raw_text:
                try:
                    with open(raw_text_path, "w", encoding="utf-8") as f:
                        f.write(last_raw_text)
                except OSError:
                    pass
            elif last_http_text:
                try:
                    with open(raw_text_path, "w", encoding="utf-8") as f:
                        f.write(last_http_text)
                except OSError:
                    pass

            if last_resp_json is not None:
                try:
                    with open(raw_json_path, "w", encoding="utf-8") as f:
                        json.dump(last_resp_json, f, ensure_ascii=False, indent=2)
                except OSError:
                    pass

            if attempt < total_attempts:
                print(f"API attempt {attempt}/{total_attempts} failed, retrying... error={e}")
            else:
                print(f"API attempt {attempt}/{total_attempts} failed, no retries left.")

    if last_error is not None:
        raise last_error
    raise RuntimeError("_call_first_stage_api failed with unknown error.")


def _find_initial_mask_path(case_dir: str) -> str:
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
    if cands:
        return cands[0]

    fallback = sorted(
        [
            os.path.join(case_dir, f)
            for f in os.listdir(case_dir)
            if f.endswith(".png") and ("mask" in f.lower()) and ("instance_" not in f.lower())
        ]
    )
    return fallback[0] if fallback else ""


def _prepare_mask_input(mask_input_path: str, mask_size: int = 288, strength: float = 10.0) -> np.ndarray:
    if not os.path.exists(mask_input_path):
        raise FileNotFoundError(f"Mask input not found: {mask_input_path}")

    mask_img = Image.open(mask_input_path).convert("L")
    mask_img = mask_img.resize((mask_size, mask_size), Image.NEAREST)
    mask_np = np.array(mask_img)
    mask_bin = mask_np > 127
    return np.where(mask_bin, float(strength), -float(strength)).astype(np.float32)[None, :, :]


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


def _normalize_box(box_obj: Any, image_w: int, image_h: int) -> np.ndarray | None:
    if isinstance(box_obj, (list, tuple)) and len(box_obj) >= 4:
        try:
            x1, y1, x2, y2 = float(box_obj[0]), float(box_obj[1]), float(box_obj[2]), float(box_obj[3])
        except (TypeError, ValueError):
            return None
    elif isinstance(box_obj, dict):
        if all(k in box_obj for k in ("x1", "y1", "x2", "y2")):
            try:
                x1 = float(box_obj["x1"])
                y1 = float(box_obj["y1"])
                x2 = float(box_obj["x2"])
                y2 = float(box_obj["y2"])
            except (TypeError, ValueError):
                return None
        elif all(k in box_obj for k in ("x", "y", "w", "h")):
            try:
                x1 = float(box_obj["x"])
                y1 = float(box_obj["y"])
                x2 = x1 + float(box_obj["w"])
                y2 = y1 + float(box_obj["h"])
            except (TypeError, ValueError):
                return None
        else:
            return None
    else:
        return None

    x1 = float(np.clip(x1, 0, image_w - 1))
    y1 = float(np.clip(y1, 0, image_h - 1))
    x2 = float(np.clip(x2, 0, image_w - 1))
    y2 = float(np.clip(y2, 0, image_h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def _collect_box_prompt(
    prompt_instance: Dict[str, Any],
    fallback_instance: Dict[str, Any],
    image_w: int,
    image_h: int,
) -> np.ndarray:
    # Iteration box must come from instances[].instance_bbox, not issues[].boxes.
    box_source = prompt_instance if prompt_instance.get("instance_bbox") else fallback_instance
    return _get_box_from_instance(box_source, image_w, image_h)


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
            if label_text not in {"positive", "negative"}:
                continue

            x = float(np.clip(float(x), 0, image_w - 1))
            y = float(np.clip(float(y), 0, image_h - 1))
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


def _save_visualization(
    image: np.ndarray,
    mask: np.ndarray,
    point_coords: np.ndarray,
    point_labels: np.ndarray,
    box_coords: np.ndarray,
    vis_output_path: str,
):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)

    mask_bool = mask.astype(bool)
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[mask_bool] = np.array([30 / 255, 144 / 255, 255 / 255, 0.6], dtype=np.float32)
    ax.imshow(overlay)

    point_coords = np.asarray(point_coords)
    point_labels = np.asarray(point_labels)
    if len(point_coords) > 0:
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


def _save_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    vis_output_path: str,
):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)

    mask_bool = mask.astype(bool)
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[mask_bool] = np.array([30 / 255, 144 / 255, 255 / 255, 0.6], dtype=np.float32)
    ax.imshow(overlay)

    ax.axis("off")
    os.makedirs(os.path.dirname(vis_output_path) or ".", exist_ok=True)
    fig.savefig(vis_output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _segment_candidate_mask(
    image: Image.Image,
    image_np: np.ndarray,
    processor: Sam3Processor,
    model,
    prompt_instance: Dict[str, Any],
    fallback_instance: Dict[str, Any],
    base_mask_path: str,
    output_mask_path: str,
    output_vis_path: str,
    mask_input_strength: float,
) -> Dict[str, Any]:
    image_w, image_h = image.size
    inference_state = processor.set_image(image)

    box_coords = _collect_box_prompt(prompt_instance, fallback_instance, image_w, image_h)
    point_coords, point_labels = _collect_points_and_labels(prompt_instance, image_w, image_h)

    mask_input = _prepare_mask_input(base_mask_path, mask_size=288, strength=mask_input_strength)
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

    refined_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
    os.makedirs(os.path.dirname(output_mask_path) or ".", exist_ok=True)
    Image.fromarray(refined_mask).save(output_mask_path)
    _save_visualization(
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


def _find_instance(json_data: Dict[str, Any], instance_id: int) -> Dict[str, Any]:
    instances = json_data.get("instances", [])
    if not isinstance(instances, list):
        return {}

    for ins in instances:
        try:
            if int(ins.get("instance_id", -1)) == int(instance_id):
                return ins
        except (TypeError, ValueError):
            continue
    return instances[0] if instances else {}


def _issue_counts_from_instance(instance: Dict[str, Any]) -> Dict[str, int]:
    counts = {"major": 0, "medium": 0, "minor": 0}
    for issue in instance.get("issues", []):
        sev = str(issue.get("severity", "")).strip().lower()
        if sev in counts:
            counts[sev] += 1
    return counts


def _score_from_counts(counts: Dict[str, int]) -> float:
    major = int(counts.get("major", 0))
    medium = int(counts.get("medium", 0))
    minor = int(counts.get("minor", 0))
    return float(100 - 30 * major - 12 * medium - 4 * minor)


def _score_from_single_json(single_json: Dict[str, Any], instance_id: int) -> Tuple[float, Dict[str, int]]:
    gr = single_json.get("grade_reasoning", {})
    if isinstance(gr, dict):
        try:
            counts = {
                "major": int(gr.get("major_issue_count", 0)),
                "medium": int(gr.get("medium_issue_count", 0)),
                "minor": int(gr.get("minor_issue_count", 0)),
            }
            return _score_from_counts(counts), counts
        except (TypeError, ValueError):
            pass

    instance = _find_instance(single_json, instance_id)
    counts = _issue_counts_from_instance(instance)
    return _score_from_counts(counts), counts


def _has_no_issues(single_json: Dict[str, Any], instance_id: int) -> bool:
    instance = _find_instance(single_json, instance_id)
    return len(instance.get("issues", [])) == 0


def _segment_first_stage_instances(
    json1_path: str,
    image_path: str,
    output_dir: str,
    model,
    processor: Sam3Processor,
) -> Dict[str, Any]:
    with open(json1_path, "r", encoding="utf-8") as f:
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
        if instance_id < 0:
            continue

        box_coords = _get_box_from_instance(instance, image_w, image_h)
        point_coords, point_labels = _collect_points_and_labels(instance, image_w, image_h)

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
            print(f"Skip instance {instance_id}: no masks generated in first stage")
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
            }
        )

    summary_path = os.path.join(output_dir, "instance_segmentation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, ensure_ascii=False, indent=2)

    return {
        "summary_path": summary_path,
        "results": results,
        "processed_instances": len(results),
    }


def _merge_masks(mask_paths: List[str], output_path: str):
    if not mask_paths:
        raise ValueError("No masks to merge")

    base = np.array(Image.open(mask_paths[0]).convert("L")) > 127
    merged = base.copy()
    for p in mask_paths[1:]:
        cur = np.array(Image.open(p).convert("L")) > 127
        if cur.shape != merged.shape:
            raise ValueError(f"Mask shape mismatch during merge: {p}")
        merged = np.logical_or(merged, cur)

    merged_u8 = (merged.astype(np.uint8) * 255)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    Image.fromarray(merged_u8).save(output_path)
    return output_path


def _run_single_instance_iteration(
    image_path: str,
    prompt_iteration_path: str,
    first_instance: Dict[str, Any],
    mask1_path: str,
    output_dir: str,
    model,
    processor,
    api_url: str,
    api_key: str,
    api_model: str,
    reasoning_effort: str,
    api_max_retries: int,
    mask_input_strength: float,
) -> Dict[str, Any]:
    instance_id = int(first_instance.get("instance_id", -1))
    role = str(first_instance.get("role", f"instance_{instance_id}"))

    os.makedirs(output_dir, exist_ok=True)

    q1_counts = _issue_counts_from_instance(first_instance)
    q1 = _score_from_counts(q1_counts)

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    # Step1 eval on mask1 -> json2
    json2_path = os.path.join(output_dir, "json2_eval_mask1.json")
    api2 = _call_iteration_api(
        prompt_path=prompt_iteration_path,
        image_path=image_path,
        mask_path=mask1_path,
        target_instance_id=instance_id,
        target_role=role,
        output_json_path=json2_path,
        api_url=api_url,
        api_key=api_key,
        model=api_model,
        reasoning_effort=reasoning_effort,
        max_retries=api_max_retries,
    )
    json2 = api2["json"]
    q2, q2_counts = _score_from_single_json(json2, instance_id)

    best_mask_path = mask1_path
    best_json = json2
    best_q = q2
    best_tag = "mask1"

    trace: List[Dict[str, Any]] = [
        {
            "stage": "json1",
            "mask_path": mask1_path,
            "Q": q1,
            "counts": q1_counts,
        },
        {
            "stage": "json2",
            "mask_path": mask1_path,
            "json_path": json2_path,
            "Q": q2,
            "counts": q2_counts,
            "api_attempt": api2["api_attempt"],
        },
    ]

    if q2 >= A_STOP_Q:
        final_mask_out = os.path.join(output_dir, "final_mask.png")
        final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
        final_mask = np.array(Image.open(mask1_path).convert("L"))
        Image.fromarray(final_mask).save(final_mask_out)
        _save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
        return {
            "instance_id": instance_id,
            "role": role,
            "Q1": q1,
            "Q2": q2,
            "best_Q": best_q,
            "best_from": best_tag,
            "stopped_reason": "q2_reach_A_stop",
            "final_mask_path": final_mask_out,
            "final_mask_vis_path": final_mask_vis_out,
            "trace": trace,
        }

    # Round2: from json2 prompt + mask1 -> mask2, eval -> json3
    prompt2_instance = _find_instance(json2, instance_id)
    cand2_mask = os.path.join(output_dir, "mask2_candidate.png")
    cand2_vis = os.path.join(output_dir, "mask2_candidate_vis.png")
    seg2 = _segment_candidate_mask(
        image=image,
        image_np=image_np,
        processor=processor,
        model=model,
        prompt_instance=prompt2_instance,
        fallback_instance=first_instance,
        base_mask_path=best_mask_path,
        output_mask_path=cand2_mask,
        output_vis_path=cand2_vis,
        mask_input_strength=mask_input_strength,
    )

    json3_path = os.path.join(output_dir, "json3_eval_mask2.json")
    api3 = _call_iteration_api(
        prompt_path=prompt_iteration_path,
        image_path=image_path,
        mask_path=cand2_mask,
        target_instance_id=instance_id,
        target_role=role,
        output_json_path=json3_path,
        api_url=api_url,
        api_key=api_key,
        model=api_model,
        reasoning_effort=reasoning_effort,
        max_retries=api_max_retries,
    )
    json3 = api3["json"]
    q3, q3_counts = _score_from_single_json(json3, instance_id)
    trace.append(
        {
            "stage": "json3",
            "mask_path": cand2_mask,
            "json_path": json3_path,
            "Q": q3,
            "counts": q3_counts,
            "api_attempt": api3["api_attempt"],
            "seg_score": seg2["score"],
        }
    )

    if q3 >= A_STOP_Q:
        best_mask_path = cand2_mask
        best_json = json3
        best_q = q3
        best_tag = "mask2"
        final_mask_out = os.path.join(output_dir, "final_mask.png")
        final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
        final_mask = np.array(Image.open(best_mask_path).convert("L"))
        Image.fromarray(final_mask).save(final_mask_out)
        _save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
        return {
            "instance_id": instance_id,
            "role": role,
            "Q1": q1,
            "Q2": q2,
            "Q3": q3,
            "best_Q": best_q,
            "best_from": best_tag,
            "stopped_reason": "q3_reach_A_accept_mask2_stop",
            "final_mask_path": final_mask_out,
            "final_mask_vis_path": final_mask_vis_out,
            "trace": trace,
        }

    if q3 >= best_q:
        best_mask_path = cand2_mask
        best_json = json3
        best_q = q3
        best_tag = "mask2"
    else:
        final_mask_out = os.path.join(output_dir, "final_mask.png")
        final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
        final_mask = np.array(Image.open(best_mask_path).convert("L"))
        Image.fromarray(final_mask).save(final_mask_out)
        _save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
        return {
            "instance_id": instance_id,
            "role": role,
            "Q1": q1,
            "Q2": q2,
            "Q3": q3,
            "best_Q": best_q,
            "best_from": best_tag,
            "stopped_reason": "q3_lower_than_best_stop",
            "final_mask_path": final_mask_out,
            "final_mask_vis_path": final_mask_vis_out,
            "trace": trace,
        }

    # Round3: only if round2 accepted
    prompt3_instance = _find_instance(best_json, instance_id)
    cand3_mask = os.path.join(output_dir, "mask3_candidate.png")
    cand3_vis = os.path.join(output_dir, "mask3_candidate_vis.png")
    seg3 = _segment_candidate_mask(
        image=image,
        image_np=image_np,
        processor=processor,
        model=model,
        prompt_instance=prompt3_instance,
        fallback_instance=first_instance,
        base_mask_path=best_mask_path,
        output_mask_path=cand3_mask,
        output_vis_path=cand3_vis,
        mask_input_strength=mask_input_strength,
    )

    json4_path = os.path.join(output_dir, "json4_eval_mask3.json")
    api4 = _call_iteration_api(
        prompt_path=prompt_iteration_path,
        image_path=image_path,
        mask_path=cand3_mask,
        target_instance_id=instance_id,
        target_role=role,
        output_json_path=json4_path,
        api_url=api_url,
        api_key=api_key,
        model=api_model,
        reasoning_effort=reasoning_effort,
        max_retries=api_max_retries,
    )
    json4 = api4["json"]
    q4, q4_counts = _score_from_single_json(json4, instance_id)
    trace.append(
        {
            "stage": "json4",
            "mask_path": cand3_mask,
            "json_path": json4_path,
            "Q": q4,
            "counts": q4_counts,
            "api_attempt": api4["api_attempt"],
            "seg_score": seg3["score"],
        }
    )

    if q4 >= A_STOP_Q or q4 >= best_q:
        best_mask_path = cand3_mask
        best_json = json4
        best_q = q4
        best_tag = "mask3"

    final_mask_out = os.path.join(output_dir, "final_mask.png")
    final_mask_vis_out = os.path.join(output_dir, "final_mask_vis.png")
    final_mask = np.array(Image.open(best_mask_path).convert("L"))
    Image.fromarray(final_mask).save(final_mask_out)
    _save_mask_overlay(image=image_np, mask=final_mask, vis_output_path=final_mask_vis_out)
    return {
        "instance_id": instance_id,
        "role": role,
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "best_Q": best_q,
        "best_from": best_tag,
        "stopped_reason": "round3_complete_stop",
        "final_mask_path": final_mask_out,
        "final_mask_vis_path": final_mask_vis_out,
        "trace": trace,
    }


def run_single_instance_iter_pipeline_for_all_cases(
    pictures_root: str,
    prompt_first_stage_path: str,
    prompt_iteration_path: str,
    ckpt_path: str,
    output_root: str,
    api_url: str,
    api_key: str,
    api_model: str = "gpt-5.4",
    reasoning_effort: str = "high",
    api_max_retries: int = 2,
    mask_input_strength: float = 10.0,
    single_case_id: str = "",
    device: str = None,
) -> Dict[str, Any]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.isdir(pictures_root):
        raise FileNotFoundError(f"Pictures root not found: {pictures_root}")
    if not os.path.exists(prompt_first_stage_path):
        raise FileNotFoundError(f"Prompt not found: {prompt_first_stage_path}")
    if not os.path.exists(prompt_iteration_path):
        raise FileNotFoundError(f"Prompt not found: {prompt_iteration_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    sam_model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        enable_inst_interactivity=True,
        device=device,
    )
    sam_model.eval()
    processor = Sam3Processor(sam_model, device=device)

    all_case_dirs = [
        os.path.join(pictures_root, d)
        for d in sorted(os.listdir(pictures_root))
        if os.path.isdir(os.path.join(pictures_root, d))
    ]

    if single_case_id:
        target_case_dir = os.path.join(pictures_root, single_case_id)
        if not os.path.isdir(target_case_dir):
            raise FileNotFoundError(f"single_case_id not found under pictures_root: {single_case_id}")
        case_dirs = [target_case_dir]
        print(f"Single-case mode enabled: {single_case_id}")
    else:
        case_dirs = all_case_dirs[:1]
        if case_dirs:
            print(f"Single-image mode enabled, processing first case only: {os.path.basename(case_dirs[0])}")

    all_case_results = []
    for case_dir in case_dirs:
        case_id = os.path.basename(case_dir)
        image_path = os.path.join(case_dir, "1_original.jpg")
        initial_mask_path = _find_initial_mask_path(case_dir)
        if not os.path.exists(image_path):
            print(f"Skip case {case_id}: missing image {image_path}")
            continue
        if not initial_mask_path:
            print(f"Skip case {case_id}: missing initial mask (expected 2_mask_sam3*.png)")
            continue

        image_np_case = np.array(Image.open(image_path).convert("RGB"))

        case_output = os.path.join(output_root, case_id)
        os.makedirs(case_output, exist_ok=True)

        first_stage_dir = os.path.join(case_output, "first_stage")
        first_stage_json_path = os.path.join(first_stage_dir, f"prompt_{case_id}.json")

        print(f"\n=== Case {case_id}: first stage API -> json1 ===")
        first_api = _call_first_stage_api(
            prompt_path=prompt_first_stage_path,
            image_path=image_path,
            mask_path=initial_mask_path,
            output_json_path=first_stage_json_path,
            api_url=api_url,
            api_key=api_key,
            model=api_model,
            reasoning_effort=reasoning_effort,
            max_retries=api_max_retries,
        )
        json1 = first_api["json"]
        instances = json1.get("instances", [])
        if not isinstance(instances, list) or len(instances) == 0:
            print(f"Skip case {case_id}: no instances in json1")
            continue

        print(f"=== Case {case_id}: first stage segmentation -> mask1 ===")
        first_stage_instance_dir = os.path.join(first_stage_dir, "instance_results")
        first_seg = _segment_first_stage_instances(
            json1_path=first_stage_json_path,
            image_path=image_path,
            output_dir=first_stage_instance_dir,
            model=sam_model,
            processor=processor,
        )

        mask1_map: Dict[int, str] = {}
        for item in first_seg["results"]:
            try:
                iid = int(item.get("instance_id", -1))
                mpath = str(item.get("mask_path", ""))
                if iid >= 0 and mpath and os.path.exists(mpath):
                    mask1_map[iid] = mpath
            except (TypeError, ValueError):
                continue

        final_instance_masks: List[str] = []
        per_instance_results = []

        print(f"\n=== Case {case_id}: iterative single-instance refine ===")
        for ins in instances:
            instance_id = int(ins.get("instance_id", -1))
            if instance_id < 0:
                continue

            mask1_path = mask1_map.get(instance_id, "")
            if not os.path.exists(mask1_path):
                print(f"Skip case {case_id} instance {instance_id}: mask1 not found")
                continue

            instance_out = os.path.join(case_output, f"instance_{instance_id:03d}")
            try:
                result = _run_single_instance_iteration(
                    image_path=image_path,
                    prompt_iteration_path=prompt_iteration_path,
                    first_instance=ins,
                    mask1_path=mask1_path,
                    output_dir=instance_out,
                    model=sam_model,
                    processor=processor,
                    api_url=api_url,
                    api_key=api_key,
                    api_model=api_model,
                    reasoning_effort=reasoning_effort,
                    api_max_retries=api_max_retries,
                    mask_input_strength=mask_input_strength,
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

        merged_mask_path = os.path.join(case_output, "final_merged_mask.png")
        _merge_masks(final_instance_masks, merged_mask_path)
        merged_mask_vis_path = os.path.join(case_output, "final_merged_mask_vis.png")
        merged_mask_np = np.array(Image.open(merged_mask_path).convert("L"))
        _save_mask_overlay(image=image_np_case, mask=merged_mask_np, vis_output_path=merged_mask_vis_path)

        case_summary_path = os.path.join(case_output, "case_iteration_summary.json")
        with open(case_summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "case_id": case_id,
                    "json1_path": first_stage_json_path,
                    "image_path": image_path,
                    "initial_mask_path": initial_mask_path,
                    "first_stage_api_attempt": first_api["api_attempt"],
                    "first_stage_processed_instances": first_seg["processed_instances"],
                    "num_instances": len(per_instance_results),
                    "merged_mask_path": merged_mask_path,
                    "merged_mask_vis_path": merged_mask_vis_path,
                    "instances": per_instance_results,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        all_case_results.append(
            {
                "case_id": case_id,
                "summary_path": case_summary_path,
                "merged_mask_path": merged_mask_path,
                "merged_mask_vis_path": merged_mask_vis_path,
                "num_instances": len(per_instance_results),
            }
        )

    os.makedirs(output_root, exist_ok=True)
    final_summary_path = os.path.join(output_root, "iteration_pipeline_summary.json")
    with open(final_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pictures_root": pictures_root,
                "prompt_first_stage_path": prompt_first_stage_path,
                "prompt_iteration_path": prompt_iteration_path,
                "output_root": output_root,
                "single_case_id": single_case_id,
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
        "device": device,
    }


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
    # 留空时按排序只处理第一张图；填 case_id 可指定处理某一张。
    single_case_id = "2d6fb55524bb3794fe35b117be016001ed7258eca74fc9e13350fe69a2f4422e"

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