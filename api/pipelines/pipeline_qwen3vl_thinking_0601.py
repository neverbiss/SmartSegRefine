"""Pipeline using local Qwen3-VL-32B-Thinking via OpenAI-compatible API server.

This version is a safer replacement for pipeline_qwen3vl_thinking_0601.py.

Main fixes:
1. Do NOT truncate output by repeated JSON lines. Pretty JSON often contains repeated lines.
2. Use vLLM/Qwen3 thinking parameters through chat_template_kwargs.
3. Use a safer default max_tokens=4096 instead of 8192.
4. Always save raw response, final content, reasoning content, and extracted JSON candidate.
5. Robustly extract the first balanced JSON object from model output.
6. Avoid retrying blindly without preserving the failed response.

Recommended vLLM server command:

CUDA_VISIBLE_DEVICES=0,1,2,3 \
python -m vllm.entrypoints.openai.api_server \
  --model /mnt_wf_data/models/Qwen3-VL-32B-Thinking \
  --served-model-name qwen3-vl-32b-thinking \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 4 \
  --max-model-len 16384 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.8 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 16384 \
  --reasoning-parser qwen3

Requirements:
    pip install openai
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import pipeline_iter_v0409 as base
import pipeline_iter_seg_first_v0428_hqsam as hqsam_base


# ─── Qwen3-VL-Thinking API Client ────────────────────────────────────────

_client = None
_api_model = None
_save_thinking = True

# Default request settings. You can override these with environment variables.
QWEN_MAX_TOKENS = int(os.getenv("QWEN_MAX_TOKENS", "20000"))
QWEN_THINKING_BUDGET = int(os.getenv("QWEN_THINKING_BUDGET", "1024"))
QWEN_ENABLE_THINKING = os.getenv("QWEN_ENABLE_THINKING", "1").strip().lower() not in {"0", "false", "no"}
QWEN_REPETITION_PENALTY = float(os.getenv("QWEN_REPETITION_PENALTY", "1.1"))
QWEN_REQUEST_TIMEOUT = float(os.getenv("QWEN_REQUEST_TIMEOUT", "300"))

# Appended to the prompt to reduce non-JSON final answers.
JSON_ONLY_SUFFIX = """

IMPORTANT OUTPUT FORMAT REQUIREMENT:
Return ONLY one valid JSON object in the final answer.
Do not include Markdown fences.
Do not include explanations outside the JSON.
Do not include trailing comments.
The final answer must start with "{" and end with "}".
""".strip()


def init_qwen_api(
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    model: str = "qwen3-vl-32b-thinking",
    save_thinking: bool = True,
):
    global _client, _api_model, _save_thinking
    from openai import OpenAI

    _client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=QWEN_REQUEST_TIMEOUT,
    )
    _api_model = model
    _save_thinking = save_thinking
    print(f"[QwenVL-Thinking] API client initialized: base_url={base_url}, model={model}")
    print(
        "[QwenVL-Thinking] request settings: "
        f"max_tokens={QWEN_MAX_TOKENS}, "
        f"enable_thinking={QWEN_ENABLE_THINKING}, "
        f"thinking_budget={QWEN_THINKING_BUDGET}, "
        f"repetition_penalty={QWEN_REPETITION_PENALTY}"
    )


def _image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _message_extra(message: Any, key: str, default: Any = None) -> Any:
    """Read non-standard OpenAI-compatible fields robustly."""
    value = getattr(message, key, None)
    if value is not None:
        return value

    model_extra = getattr(message, "model_extra", None)
    if isinstance(model_extra, dict) and key in model_extra:
        return model_extra.get(key, default)

    # Some clients serialize custom fields in __dict__.
    d = getattr(message, "__dict__", None)
    if isinstance(d, dict) and key in d:
        return d.get(key, default)

    return default


def _strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> blocks if the server did not separate reasoning_content."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def _extract_markdown_json_block(text: str) -> Optional[str]:
    """Extract the first fenced JSON/code block if present."""
    if not text:
        return None

    # Prefer ```json ... ``` blocks.
    patterns = [
        r"```json\s*\n?(.*?)\n?\s*```",
        r"```\s*\n?(.*?)\n?\s*```",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if candidate:
                return candidate
    return None


def _find_first_balanced_json_object(text: str, required_keys: Optional[set] = None) -> Optional[str]:
    """
    Find the first balanced JSON object in text.

    This scanner respects strings and escaped quotes, so braces inside strings will
    not break extraction. It avoids the unsafe "first { to last }" strategy when
    there is extra text after the object.

    If `required_keys` is provided, only return a balanced JSON object that contains
    at least one of the required keys. This prevents extracting inner sub-objects
    (like {"W": ..., "H": ...}) when the outer JSON is truncated and unbalanced.
    """
    if not text:
        return None

    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False

        for i in range(start, len(text)):
            ch = text[i]

            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1].strip()
                    if required_keys:
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict) and any(k in obj for k in required_keys):
                                return candidate
                        except (json.JSONDecodeError, ValueError):
                            pass
                        # Does not contain expected keys → try next opening brace.
                    else:
                        return candidate

        # Try next opening brace if this one never closes or lacks required keys.
        start = text.find("{", start + 1)

    return None


def _extract_answer_from_thinking(raw_text: str) -> str:
    """
    Extract final answer from Qwen3-VL-Thinking output.

    Strategy:
    1. If </think> tag exists, take everything after it (simplest approach)
    2. Otherwise, strip thinking tags and extract JSON
    """
    raw_text = raw_text or ""

    # 1. Simple approach: if </think> exists, take everything after it
    think_end = raw_text.find("</think>")
    if think_end != -1:
        answer = raw_text[think_end + len("</think>"):].strip()
        if answer:
            return answer

    # 2. Fallback: strip thinking tags and extract JSON
    text = _strip_thinking_tags(raw_text)

    # 2a. Prefer fenced JSON blocks.
    block = _extract_markdown_json_block(text)
    if block:
        return block.strip()

    # 2b. Try to find JSON containing "image_size" or "grade" (the final answer)
    _REQUIRED_KEYS = {"image_size", "grade", "instances"}
    for pattern in [r'\{\s*"image_size"\s*:', r'\{\s*"grade"\s*:']:
        matches = list(re.finditer(pattern, text))
        if matches:
            start = matches[-1].start()
            obj = _find_first_balanced_json_object(text[start:], required_keys=_REQUIRED_KEYS)
            if obj:
                return obj.strip()

    # 2c. Fallback: extract first balanced JSON object (with key validation)
    obj = _find_first_balanced_json_object(text, required_keys=_REQUIRED_KEYS)
    if obj:
        return obj.strip()

    return text.strip()


def _parse_json_from_text(text: str) -> Dict[str, Any]:
    """Parse JSON with local robust extraction first, then fallback to base parser."""
    candidate = _extract_answer_from_thinking(text)

    # Try strict json.loads first.
    try:
        return json.loads(candidate)
    except Exception:
        pass

    # Truncation repair: if the candidate has unclosed braces/brackets,
    # try appending the missing closing characters.
    open_braces = candidate.count("{") - candidate.count("}")
    open_brackets = candidate.count("[") - candidate.count("]")
    if open_braces > 0 or open_brackets > 0:
        repaired = candidate + "]" * max(0, open_brackets) + "}" * max(0, open_braces)
        try:
            obj = json.loads(repaired)
            print(
                f"[QwenVL-Thinking] Truncation repair succeeded: "
                f"added {open_brackets} ']' and {open_braces} '}}'"
            )
            return obj
        except json.JSONDecodeError:
            pass

    # Try base parser from your original pipeline.
    try:
        return base._extract_json_from_text(candidate)
    except Exception:
        # Try base parser on raw text, in case it has custom repair logic.
        return base._extract_json_from_text(text)


def _save_qwen_debug_files(
    save_path: Optional[str],
    reasoning_content: str,
    raw_content: str,
    extracted_answer: str,
    response_obj: Any = None,
) -> None:
    """Always save debug files near output_json_path."""
    if not save_path:
        return

    debug_dir = os.path.dirname(save_path) or "."
    os.makedirs(debug_dir, exist_ok=True)

    try:
        with open(os.path.join(debug_dir, "qwen_reasoning_content.txt"), "w", encoding="utf-8") as f:
            f.write(reasoning_content or "")

        with open(os.path.join(debug_dir, "qwen_raw_content.txt"), "w", encoding="utf-8") as f:
            f.write(raw_content or "")

        with open(os.path.join(debug_dir, "qwen_extracted_answer.txt"), "w", encoding="utf-8") as f:
            f.write(extracted_answer or "")

        # Keep the old filename too, so your previous debugging path still works.
        with open(os.path.join(debug_dir, "thinking_content.txt"), "w", encoding="utf-8") as f:
            f.write("=== Reasoning Content ===\n")
            f.write(reasoning_content or "")
            f.write("\n\n=== Raw Content ===\n")
            f.write(raw_content or "")
            f.write("\n\n=== Extracted Answer ===\n")
            f.write(extracted_answer or "")

        if response_obj is not None:
            with open(os.path.join(debug_dir, "qwen_response_repr.txt"), "w", encoding="utf-8") as f:
                f.write(repr(response_obj))

        print(f"[QwenVL-Thinking] Debug response files saved under: {debug_dir}")
    except OSError as e:
        print(f"[QwenVL-Thinking] Failed to save debug response files: {e}")


def _build_messages(prompt_text: str, image_paths: List[str]) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []

    for p in image_paths:
        img_b64 = _image_to_base64(p)
        ext = os.path.splitext(p)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{img_b64}"},
            }
        )

    # Put text after images, keeping your original behavior.
    prompt_with_format = prompt_text.rstrip() + "\n\n" + JSON_ONLY_SUFFIX
    content.append({"type": "text", "text": prompt_with_format})

    return [{"role": "user", "content": content}]


def _call_qwen(
    prompt_text: str,
    image_paths: List[str],
    max_retries: int = 0,
    save_path: Optional[str] = None,
    max_tokens: int = QWEN_MAX_TOKENS,
) -> str:
    """
    Call Qwen3-VL-Thinking API and return extracted final answer text.

    The function saves raw response files regardless of whether reasoning_content
    exists. This is important because vLLM only separates reasoning_content when
    the server is launched with --reasoning-parser qwen3.
    """
    if _client is None:
        raise RuntimeError("API client not initialized. Call init_qwen_api() first.")

    messages = _build_messages(prompt_text, image_paths)

    extra_body = {
        # Correct Qwen3/vLLM style for enabling thinking through chat template.
        "chat_template_kwargs": {"enable_thinking": QWEN_ENABLE_THINKING},
        # vLLM/Qwen3 thinking budget parameter name.
        "thinking_token_budget": QWEN_THINKING_BUDGET,
        "repetition_penalty": QWEN_REPETITION_PENALTY,
    }

    resp = _client.chat.completions.create(
        model=_api_model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
        extra_body=extra_body,
    )

    message = resp.choices[0].message

    reasoning_content = (
        _message_extra(message, "reasoning_content", "")
        or _message_extra(message, "reasoning", "")
        or ""
    )
    raw_content = getattr(message, "content", None) or ""

    # If server is not launched with --reasoning-parser qwen3, content may contain
    # <think>...</think>. _extract_answer_from_thinking will remove those tags.
    extracted_answer = _extract_answer_from_thinking(raw_content)

    if _save_thinking:
        _save_qwen_debug_files(
            save_path=save_path,
            reasoning_content=reasoning_content,
            raw_content=raw_content,
            extracted_answer=extracted_answer,
            response_obj=resp,
        )

    return extracted_answer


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

    print("\n[QwenVL-Thinking][FirstStage] Preparing request")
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
    last_error: Optional[Exception] = None
    last_raw_text: Optional[str] = None

    for attempt in range(1, total_attempts + 1):
        try:
            raw_text = _call_qwen(
                summary_prefix + prompt_text,
                [image_path, mask_path],
                save_path=output_json_path,
            )
            last_raw_text = raw_text

            # Save extracted text before parsing for easier debugging.
            failure_dir = os.path.dirname(output_json_path) or "."
            with open(os.path.join(failure_dir, "first_stage_extracted_answer.txt"), "w", encoding="utf-8") as f:
                f.write(raw_text or "")

            result_json = _parse_json_from_text(raw_text)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            print(f"[QwenVL-Thinking][FirstStage] Response saved: {output_json_path} (attempt={attempt})")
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
                print(f"[QwenVL-Thinking] Attempt {attempt}/{total_attempts} failed, retrying... error={e}")
                time.sleep(1.0)
            else:
                print(f"[QwenVL-Thinking] Attempt {attempt}/{total_attempts} failed, no retries left.")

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

    print("\n[QwenVL-Thinking][Iteration] Preparing request")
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
    last_error: Optional[Exception] = None
    last_raw_text: Optional[str] = None

    for attempt in range(1, total_attempts + 1):
        try:
            raw_text = _call_qwen(
                prompt_text,
                [image_path, mask_path],
                save_path=output_json_path,
            )
            last_raw_text = raw_text

            failure_dir = os.path.dirname(output_json_path) or "."
            with open(os.path.join(failure_dir, "iteration_extracted_answer.txt"), "w", encoding="utf-8") as f:
                f.write(raw_text or "")

            result_json = _parse_json_from_text(raw_text)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            print(f"[QwenVL-Thinking][Iteration] Response saved: {output_json_path} (attempt={attempt})")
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
                print(f"[QwenVL-Thinking] Attempt {attempt}/{total_attempts} failed, retrying... error={e}")
                time.sleep(1.0)
            else:
                print(f"[QwenVL-Thinking] Attempt {attempt}/{total_attempts} failed, no retries left.")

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
    model: str = "qwen3-vl-32b-thinking",
    api_max_retries: int = 2,
    text_prompt: str = "person",
    confidence_threshold: float = 0.5,
    min_mask_area: int = 32,
    mask_input_strength: float = 10.0,
    image_filename: str = "",
    device: str = None,
    max_images: int = 100,
    save_thinking: bool = True,
):
    init_qwen_api(
        base_url=base_url,
        api_key=api_key,
        model=model,
        save_thinking=save_thinking,
    )

    # Monkey-patch: replace API calls with local Qwen3-VL-Thinking server calls.
    base._call_first_stage_api = _call_first_stage_api_local
    base._call_iteration_api = _call_iteration_api_local

    # Monkey-patch: limit number of images.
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

    prompt_first_stage_path = "/mnt/sam3_interactive_refine/prompts/prompt-v15.txt"
    prompt_iteration_path = "/mnt/sam3_interactive_refine/prompts/prompt-iteration-v3.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output_iter/generated_images_0604_qwen3vl_thinking"

    base_url = "http://127.0.0.1:8000/v1"
    api_key = "EMPTY"
    model = "qwen3-vl-32b-thinking"

    text_prompt = "person"
    confidence_threshold = 0.5
    min_mask_area = 32
    mask_input_strength = 10.0
    image_filename = ""
    device = None
    max_images = 100
    api_max_retries = 2
    save_thinking = True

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
        save_thinking=save_thinking,
    )
    print(
        f"Pipeline finished. num_cases_processed={result.get('num_cases_processed', 0)}, "
        f"summary_path={result.get('summary_path', '')}"
    )


if __name__ == "__main__":
    main()
