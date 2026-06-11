"""Pipeline using local Qwen3-VL-32B-Instruct (fine-tuned) via OpenAI-compatible API server.

Connects to a locally deployed Qwen3-VL API server (e.g. http://127.0.0.1:8001/v1)
instead of loading the model with vLLM directly. This decouples the LLM server
from the pipeline process, making deployment more flexible.

Replaces base._call_first_stage_api and base._call_iteration_api with API calls,
while keeping all other pipeline logic (SAM3, HQ-SAM, mask processing, etc.) unchanged.

Requirements:
    pip install openai
"""

import base64
import json
import os
from typing import Any, Dict

import pipeline_iter_v0409 as base
import pipeline_iter_seg_first_v0428_hqsam as hqsam_base


# ─── Qwen3-VL API Client ──────────────────────────────────────────────────

_client = None
_api_model = None


def init_qwen_api(
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    model: str = "qwen3vl32b-person-ft",
):
    global _client, _api_model
    from openai import OpenAI

    _client = OpenAI(api_key=api_key, base_url=base_url)
    _api_model = model
    print(f"[QwenVL] API client initialized: base_url={base_url}, model={model}")


def _image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _call_qwen(prompt_text: str, image_paths: list, max_retries: int = 0) -> str:
    if _client is None:
        raise RuntimeError("API client not initialized. Call init_qwen_api() first.")

    content = []
    for p in image_paths:
        img_b64 = _image_to_base64(p)
        ext = os.path.splitext(p)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{img_b64}"},
        })
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]

    resp = _client.chat.completions.create(
        model=_api_model,
        messages=messages,
        max_tokens=2048,
        temperature=0,
    )
    return resp.choices[0].message.content


# ─── Drop-in replacement: _call_first_stage_api ───────────────────────────

def _call_first_stage_api_local(
    prompt_path: str,
    image_path: str,
    mask_path: str,
    output_json_path: str,
    api_url: str = "",
    api_key: str = "",
    model: str = "",
    reasoning_effort: str = "high",
    max_retries: int = 2,
    instance_summary_path: str | None = None,
) -> Dict[str, Any]:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    from PIL import Image
    image = Image.open(image_path)
    image_w, image_h = image.size

    prompt_text = base._load_first_stage_prompt(prompt_path, image_w, image_h)

    summary_path = (instance_summary_path or "").strip()
    summary_path = summary_path if summary_path else None
    if summary_path is not None and not os.path.exists(summary_path):
        raise FileNotFoundError(f"Instance summary not found: {summary_path}")

    summary_prefix = ""
    if summary_path is not None:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_obj = json.load(f)
        summary_text = json.dumps(summary_obj, ensure_ascii=False, indent=2)
        summary_prefix = (
            "Here is instance_summary.json generated in output for this case. "
            "Use it as structured context when evaluating the segmentation result:\n"
            f"{summary_text}\n\n"
        )

    print("\n[QwenVL][FirstStage] Preparing request")
    print(f"  - prompt_file: {prompt_path}")
    print(f"  - image_file: {image_path}")
    print(f"  - mask_file: {mask_path}")
    if summary_path is not None:
        print(f"  - instance_summary_file: {summary_path}")
    else:
        print("  - instance_summary_file: <not provided>")
    print(f"  - response_json_output: {output_json_path}")

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)

    total_attempts = max(1, max_retries + 1)
    last_error = None
    last_raw_text = None

    for attempt in range(1, total_attempts + 1):
        try:
            raw_text = _call_qwen(summary_prefix + prompt_text, [image_path, mask_path])
            last_raw_text = raw_text

            result_json = base._extract_json_from_text(raw_text)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            print(f"[QwenVL][FirstStage] Response saved: {output_json_path} (attempt={attempt})")
            return {"json": result_json, "json_path": output_json_path, "api_attempt": attempt}

        except Exception as e:
            last_error = e
            failure_dir = os.path.dirname(output_json_path) or "."
            if last_raw_text:
                try:
                    with open(os.path.join(failure_dir, "first_stage_raw_response.txt"), "w", encoding="utf-8") as f:
                        f.write(last_raw_text)
                except OSError:
                    pass
            if attempt < total_attempts:
                print(f"[QwenVL] Attempt {attempt}/{total_attempts} failed, retrying... error={e}")
            else:
                print(f"[QwenVL] Attempt {attempt}/{total_attempts} failed, no retries left.")

    if last_error is not None:
        raise last_error
    raise RuntimeError("_call_first_stage_api_local failed with unknown error.")


# ─── Drop-in replacement: _call_iteration_api ─────────────────────────────

def _call_iteration_api_local(
    prompt_path: str,
    image_path: str,
    mask_path: str,
    target_instance_id: int,
    target_role: str,
    output_json_path: str,
    api_url: str = "",
    api_key: str = "",
    model: str = "",
    reasoning_effort: str = "high",
    max_retries: int = 2,
    reference_bbox: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    from PIL import Image
    image = Image.open(image_path)
    image_w, image_h = image.size

    prompt_text = base._load_iteration_prompt(
        prompt_path=prompt_path,
        image_w=image_w,
        image_h=image_h,
        instance_id=target_instance_id,
        role=target_role,
        reference_bbox=reference_bbox,
    )

    print("\n[QwenVL][Iteration] Preparing request")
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

    total_attempts = max(1, max_retries + 1)
    last_error = None
    last_raw_text = None

    for attempt in range(1, total_attempts + 1):
        try:
            raw_text = _call_qwen(prompt_text, [image_path, mask_path])
            last_raw_text = raw_text

            result_json = base._extract_json_from_text(raw_text)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            print(f"[QwenVL][Iteration] Response saved: {output_json_path} (attempt={attempt})")
            return {"json": result_json, "json_path": output_json_path, "api_attempt": attempt}

        except Exception as e:
            last_error = e
            failure_dir = os.path.dirname(output_json_path) or "."
            if last_raw_text:
                try:
                    with open(os.path.join(failure_dir, "iteration_raw_response.txt"), "w", encoding="utf-8") as f:
                        f.write(last_raw_text)
                except OSError:
                    pass
            if attempt < total_attempts:
                print(f"[QwenVL] Attempt {attempt}/{total_attempts} failed, retrying... error={e}")
            else:
                print(f"[QwenVL] Attempt {attempt}/{total_attempts} failed, no retries left.")

    if last_error is not None:
        raise last_error
    raise RuntimeError("_call_iteration_api_local failed with unknown error.")


# ─── Image limiting (same logic as mass13k) ───────────────────────────────

_BASE_RESOLVE_CASE_IMAGES = hqsam_base._resolve_case_images


def _resolve_case_images_limited(
    pictures_root: str,
    single_case_id: str = "",
    image_filename: str = "",
    max_images: int = 100,
):
    cases = _BASE_RESOLVE_CASE_IMAGES(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        image_filename=image_filename,
    )
    if single_case_id:
        return cases
    if max_images > 0 and len(cases) > max_images:
        print(f"[INFO] Limiting cases from {len(cases)} to {max_images}")
        return cases[:max_images]
    return cases


# ─── Main pipeline entry ──────────────────────────────────────────────────

def run_pipeline_qwen_local(
    pictures_root: str,
    single_case_id: str,
    prompt_first_stage_path: str,
    prompt_iteration_path: str,
    ckpt_path: str,
    output_root: str,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    model: str = "qwen3vl32b-person-ft",
    api_max_retries: int = 2,
    text_prompt: str = "person",
    confidence_threshold: float = 0.5,
    min_mask_area: int = 32,
    mask_input_strength: float = 10.0,
    image_filename: str = "",
    device: str = None,
    max_images: int = 100,
):
    init_qwen_api(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )

    # Monkey-patch: replace API calls with local inference
    base._call_first_stage_api = _call_first_stage_api_local
    base._call_iteration_api = _call_iteration_api_local

    # Monkey-patch: limit number of images
    hqsam_base._resolve_case_images = lambda pictures_root, single_case_id="", image_filename="": _resolve_case_images_limited(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        image_filename=image_filename,
        max_images=max_images,
    )

    return hqsam_base.run_pipeline_first_stage_only(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        prompt_first_stage_path=prompt_first_stage_path,
        prompt_iteration_path=prompt_iteration_path,
        ckpt_path=ckpt_path,
        output_root=output_root,
        api_url="",
        api_key="",
        api_model="",
        reasoning_effort="",
        api_max_retries=api_max_retries,
        text_prompt=text_prompt,
        confidence_threshold=confidence_threshold,
        min_mask_area=min_mask_area,
        mask_input_strength=mask_input_strength,
        image_filename=image_filename,
        device=device,
    )


def main():
    pictures_root = "/mnt/sam3_interactive_refine/pictures/generated_images_0527"
    if not os.path.isdir(pictures_root):
        pictures_root = "/home/mnt/sam3_interactive_refine/pictures/human portrait"

    single_case_id = ""

    prompt_first_stage_path = "/mnt/sam3_interactive_refine/prompts/prompt-v14.txt"
    prompt_iteration_path = "/mnt/sam3_interactive_refine/prompts/prompt-iteration-v3.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output_iter/generated_images_0610_qwen3vl_ft_2w"

    base_url = "http://127.0.0.1:8000/v1"
    api_key = "EMPTY"
    model = "qwen3vl32b-person-ft"

    text_prompt = "person"
    confidence_threshold = 0.5
    min_mask_area = 32
    mask_input_strength = 10.0
    image_filename = ""
    device = None
    max_images = 100
    api_max_retries = 2

    result = run_pipeline_qwen_local(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        prompt_first_stage_path=prompt_first_stage_path,
        prompt_iteration_path=prompt_iteration_path,
        ckpt_path=ckpt_path,
        output_root=output_root,
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_max_retries=api_max_retries,
        text_prompt=text_prompt,
        confidence_threshold=confidence_threshold,
        min_mask_area=min_mask_area,
        mask_input_strength=mask_input_strength,
        image_filename=image_filename,
        device=device,
        max_images=max_images,
    )
    print(
        f"Pipeline finished. num_cases_processed={result.get('num_cases_processed', 0)}, "
        f"summary_path={result.get('summary_path', '')}"
    )


if __name__ == "__main__":
    main()