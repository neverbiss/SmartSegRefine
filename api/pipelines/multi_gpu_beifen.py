"""Pipeline using fine-tuned Qwen3-VL-32B (LoRA adapter) via swift deploy API.
Multi-GPU version: SAM3 inference runs on multiple GPUs in parallel.

Usage (on SenseCore GPU server, 8×A100):
  1. Start swift deploy server (GPU 0):
     CUDA_VISIBLE_DEVICES=0 swift deploy \
       --model /mnt_wf_data/models/Qwen3-VL-32B-Instruct \
       --adapters /mnt/sam3_interactive_refine/fine_tune/output/qwen3vl32b_person_point_box_lora/v0-20260608-070503/checkpoint-178 \
       --served-model-name qwen3vl32b-person-ft \
       --max-model-len 4096 \
       --port 8000

  2a. Multi-GPU mode (SAM3 on GPUs 1-7, recommended):
      python pipeline_qwen3vl_finetuned_0609.py --sam3-gpus 1,2,3,4,5,6,7

  2b. Single GPU mode (original behavior):
      CUDA_VISIBLE_DEVICES=1 python pipeline_qwen3vl_finetuned_0609.py --sam3-gpus 1
      # or just run without --sam3-gpus (defaults to single GPU on cuda:1)
"""

import base64
import json
import os
import argparse
import subprocess
import tempfile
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
    print(f"[QwenVL-FT] API client initialized: base_url={base_url}, model={model}")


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

    print("\n[QwenVL-FT][FirstStage] Preparing request")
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

            print(f"[QwenVL-FT][FirstStage] Response saved: {output_json_path} (attempt={attempt})")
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
                print(f"[QwenVL-FT] Attempt {attempt}/{total_attempts} failed, retrying... error={e}")
            else:
                print(f"[QwenVL-FT] Attempt {attempt}/{total_attempts} failed, no retries left.")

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

    print("\n[QwenVL-FT][Iteration] Preparing request")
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

            print(f"[QwenVL-FT][Iteration] Response saved: {output_json_path} (attempt={attempt})")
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
                print(f"[QwenVL-FT] Attempt {attempt}/{total_attempts} failed, retrying... error={e}")
            else:
                print(f"[QwenVL-FT] Attempt {attempt}/{total_attempts} failed, no retries left.")

    if last_error is not None:
        raise last_error
    raise RuntimeError("_call_iteration_api_local failed with unknown error.")


# ─── Image limiting (same logic as original) ───────────────────────────────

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


# ─── Original single-GPU pipeline entry ────────────────────────────────────

def run_pipeline_qwen_finetuned(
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


# ─── Multi-GPU SAM3 Inference ─────────────────────────────────────────────
#
# Strategy: launch separate subprocess per GPU, each with CUDA_VISIBLE_DEVICES
# set to a single GPU.  Each worker loads its own SAM3+HQ-SAM model and
# processes a round-robin subset of cases.  All workers share the same
# output_root — case-level directories don't conflict because each case_id is
# unique.  After all workers finish, the main process rebuilds a merged summary
# by scanning the case directories.

def _gpu_worker_main(args):
    """Worker process entry point: process a subset of cases on one GPU."""
    # Read case list from temp file written by the launcher
    with open(args.case_list_file, "r", encoding="utf-8") as f:
        case_chunk = json.load(f)

    print(f"\n{'='*55}")
    print(f"  Worker  GPU {args.gpu_id}  |  {len(case_chunk)} cases  |  {args.device}")
    print(f"{'='*55}")

    # Init Qwen API client (fresh in this subprocess)
    init_qwen_api(base_url=args.base_url, api_key=args.api_key, model=args.model)

    # Monkey-patch API calls
    base._call_first_stage_api = _call_first_stage_api_local
    base._call_iteration_api = _call_iteration_api_local

    # Monkey-patch case resolver: return only this worker's cases
    frozen_chunk = list(case_chunk)
    hqsam_base._resolve_case_images = (
        lambda pictures_root, single_case_id="", image_filename="": frozen_chunk
    )

    try:
        result = hqsam_base.run_pipeline_first_stage_only(
            pictures_root=args.pictures_root,
            single_case_id="",
            prompt_first_stage_path=args.prompt_first_stage,
            prompt_iteration_path=args.prompt_iteration,
            ckpt_path=args.ckpt_path,
            output_root=args.output_root,
            api_url="",
            api_key="",
            api_model="",
            reasoning_effort="",
            api_max_retries=args.api_max_retries,
            text_prompt=args.text_prompt,
            confidence_threshold=args.confidence_threshold,
            min_mask_area=args.min_mask_area,
            mask_input_strength=args.mask_input_strength,
            image_filename=args.image_filename,
            device=args.device,
        )
        n = result.get("num_cases_processed", 0)
        print(f"[Worker GPU {args.gpu_id}] ✓ Done — {n} cases processed")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[Worker GPU {args.gpu_id}] ✗ Failed: {e}")
    finally:
        # Clean up temp file
        try:
            os.unlink(args.case_list_file)
        except OSError:
            pass


def _launch_worker(gpu_id, case_chunk, script_path, output_root, **kwargs):
    """Launch a worker subprocess on a specific GPU.

    Sets CUDA_VISIBLE_DEVICES=<gpu_id> so that ``cuda:0`` inside the worker
    maps to physical GPU ``gpu_id``.
    """
    # Write case list to a temp JSON file
    case_file = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix=f"sam3_gpu{gpu_id}_",
        delete=False, dir="/tmp",
    )
    json.dump(case_chunk, case_file, ensure_ascii=False)
    case_file.close()

    # Environment: restrict to a single GPU
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        "python", script_path,
        "--worker-mode",
        "--case-list-file", case_file.name,
        "--device", "cuda:0",   # the only visible GPU
        "--gpu-id", str(gpu_id),
        "--pictures-root", kwargs["pictures_root"],
        "--prompt-first-stage", kwargs["prompt_first_stage_path"],
        "--prompt-iteration", kwargs["prompt_iteration_path"],
        "--ckpt-path", kwargs["ckpt_path"],
        "--output-root", output_root,
        "--base-url", kwargs["base_url"],
        "--api-key", kwargs["api_key"],
        "--model", kwargs["model"],
        "--text-prompt", kwargs["text_prompt"],
        "--confidence-threshold", str(kwargs["confidence_threshold"]),
        "--min-mask-area", str(kwargs["min_mask_area"]),
        "--mask-input-strength", str(kwargs["mask_input_strength"]),
        "--image-filename", kwargs["image_filename"],
        "--api-max-retries", str(kwargs["api_max_retries"]),
    ]

    print(f"[MultiGPU] Launching worker on GPU {gpu_id} ({len(case_chunk)} cases)")
    proc = subprocess.Popen(cmd, env=env)
    return proc, case_file.name


def _rebuild_merged_summary(output_root):
    """Scan output_root for completed case dirs and rebuild a merged summary.

    After all workers finish, each case directory contains
    ``case_iteration_summary.json``.  We collect those into a single summary
    that covers all cases across all GPUs.
    """
    all_results = []
    if not os.path.isdir(output_root):
        return all_results

    for entry in sorted(os.listdir(output_root)):
        case_dir = os.path.join(output_root, entry)
        if not os.path.isdir(case_dir):
            continue
        summary_path = os.path.join(case_dir, "case_iteration_summary.json")
        if not os.path.exists(summary_path):
            continue
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                cs = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        all_results.append({
            "case_id": cs.get("case_id", entry),
            "image_path": cs.get("image_path", ""),
            "case_summary_path": summary_path,
            "first_stage_summary_path": cs.get("first_stage_summary_path", ""),
            "first_stage_json_path": cs.get("first_stage_json_path", ""),
            "first_stage_merged_mask_path": cs.get("first_stage_merged_mask_path", ""),
            "first_stage_merged_mask_vis_path": cs.get("first_stage_merged_mask_vis_path", ""),
            "first_stage_processed_instances": cs.get("first_stage_processed_instances", 0),
            "prompt_instances_count": cs.get("prompt_instances_count", 0),
            "iterated_instances_count": cs.get("iterated_instances_count", 0),
            "final_merged_mask_path": cs.get("final_merged_mask_path", ""),
            "final_merged_mask_vis_path": cs.get("final_merged_mask_vis_path", ""),
        })

    return all_results


# ─── CLI & main entry ──────────────────────────────────────────────────────

def _build_parser():
    p = argparse.ArgumentParser(
        description="Pipeline: fine-tuned Qwen3-VL + multi-GPU SAM3 inference",
    )
    p.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--case-list-file", type=str, default="")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-id", type=int, default=0)
    # Pipeline parameters (used by both main & worker)
    p.add_argument("--pictures-root", type=str, default="")
    p.add_argument("--prompt-first-stage", type=str, default="")
    p.add_argument("--prompt-iteration", type=str, default="")
    p.add_argument("--ckpt-path", type=str, default="")
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key", type=str, default="EMPTY")
    p.add_argument("--model", type=str, default="qwen3vl32b-person-ft")
    p.add_argument("--text-prompt", type=str, default="person")
    p.add_argument("--confidence-threshold", type=float, default=0.5)
    p.add_argument("--min-mask-area", type=int, default=32)
    p.add_argument("--mask-input-strength", type=float, default=10.0)
    p.add_argument("--image-filename", type=str, default="")
    p.add_argument("--api-max-retries", type=int, default=2)
    # Multi-GPU control
    p.add_argument(
        "--sam3-gpus", type=str, default=None,
        help="Comma-separated GPU IDs for SAM3 (e.g. 1,2,3,4,5,6,7). "
             "Default: single GPU on cuda:1 (original behavior).",
    )
    p.add_argument("--max-images", type=int, default=100)
    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()

    # ─── Worker mode ───────────────────────────────────────────────────
    if args.worker_mode:
        _gpu_worker_main(args)
        return

    # ─── Configuration (defaults match original main()) ────────────────
    pictures_root = args.pictures_root or "/mnt/sam3_interactive_refine/pictures/generated_images_0527"
    if not os.path.isdir(pictures_root):
        pictures_root = "/home/mnt/sam3_interactive_refine/pictures/human portrait"

    single_case_id = ""

    prompt_first_stage_path = (
        args.prompt_first_stage
        or "/mnt/sam3_interactive_refine/prompts/prompt-v14.txt"
    )
    prompt_iteration_path = (
        args.prompt_iteration
        or "/mnt/sam3_interactive_refine/prompts/prompt-iteration-v3.txt"
    )
    ckpt_path = args.ckpt_path or "/mnt/sam3/sam3.pt"
    output_root = (
        args.output_root
        or "/mnt/sam3_interactive_refine/output_iter/generated_images_0609_qwen3vl_ft"
    )

    base_url = args.base_url
    api_key = args.api_key
    model_name = args.model

    text_prompt = args.text_prompt
    confidence_threshold = args.confidence_threshold
    min_mask_area = args.min_mask_area
    mask_input_strength = args.mask_input_strength
    image_filename = args.image_filename
    api_max_retries = args.api_max_retries
    max_images = args.max_images

    # ─── Single-GPU mode (original behavior) ──────────────────────────
    if args.sam3_gpus is None:
        print("[Single-GPU mode] Using cuda:1 (set CUDA_VISIBLE_DEVICES=1 externally)")
        result = run_pipeline_qwen_finetuned(
            pictures_root=pictures_root,
            single_case_id=single_case_id,
            prompt_first_stage_path=prompt_first_stage_path,
            prompt_iteration_path=prompt_iteration_path,
            ckpt_path=ckpt_path,
            output_root=output_root,
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            api_max_retries=api_max_retries,
            text_prompt=text_prompt,
            confidence_threshold=confidence_threshold,
            min_mask_area=min_mask_area,
            mask_input_strength=mask_input_strength,
            image_filename=image_filename,
            device=None,       # auto → cuda (respect CUDA_VISIBLE_DEVICES)
            max_images=max_images,
        )
        print(
            f"Pipeline finished. num_cases_processed={result.get('num_cases_processed', 0)}, "
            f"summary_path={result.get('summary_path', '')}"
        )
        return

    # ─── Multi-GPU mode ────────────────────────────────────────────────
    sam3_gpus = [int(x.strip()) for x in args.sam3_gpus.split(",")]

    # Resolve all cases in the main process
    all_cases = _BASE_RESOLVE_CASE_IMAGES(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        image_filename=image_filename or "1_original.jpg",
    )
    if max_images > 0 and len(all_cases) > max_images:
        print(f"[INFO] Limiting cases from {len(all_cases)} to {max_images}")
        all_cases = all_cases[:max_images]

    if not all_cases:
        print("No cases to process.")
        return

    # Single GPU specified via --sam3-gpus?  Run directly (no subprocess)
    if len(sam3_gpus) == 1:
        gpu_id = sam3_gpus[0]
        device = f"cuda:{gpu_id}"
        print(f"[Single-GPU mode] Using {device}")
        result = run_pipeline_qwen_finetuned(
            pictures_root=pictures_root,
            single_case_id=single_case_id,
            prompt_first_stage_path=prompt_first_stage_path,
            prompt_iteration_path=prompt_iteration_path,
            ckpt_path=ckpt_path,
            output_root=output_root,
            base_url=base_url,
            api_key=api_key,
            model=model_name,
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
        return

    # ── Split cases round-robin across GPUs ──
    n_gpus = len(sam3_gpus)
    chunks = [[] for _ in range(n_gpus)]
    for i, case in enumerate(all_cases):
        chunks[i % n_gpus].append(case)

    print(f"\n{'='*60}")
    print(f"  Multi-GPU SAM3 Inference")
    print(f"  Total cases : {len(all_cases)}")
    print(f"  SAM3 GPUs   : {sam3_gpus}")
    for gpu, chunk in zip(sam3_gpus, chunks):
        print(f"    GPU {gpu}: {len(chunk)} cases")
    print(f"  Output root : {output_root}")
    print(f"{'='*60}\n")

    # ── Launch worker subprocesses ──
    script_path = os.path.abspath(__file__)
    worker_kwargs = {
        "pictures_root": pictures_root,
        "prompt_first_stage_path": prompt_first_stage_path,
        "prompt_iteration_path": prompt_iteration_path,
        "ckpt_path": ckpt_path,
        "base_url": base_url,
        "api_key": api_key,
        "model": model_name,
        "text_prompt": text_prompt,
        "confidence_threshold": confidence_threshold,
        "min_mask_area": min_mask_area,
        "mask_input_strength": mask_input_strength,
        "image_filename": image_filename,
        "api_max_retries": api_max_retries,
    }

    procs = []
    temp_files = []

    for gpu_id, chunk in zip(sam3_gpus, chunks):
        if not chunk:
            continue
        proc, tf = _launch_worker(
            gpu_id=gpu_id,
            case_chunk=chunk,
            script_path=script_path,
            output_root=output_root,
            **worker_kwargs,
        )
        procs.append((proc, gpu_id))
        temp_files.append(tf)

    # ── Wait for all workers ──
    print("[MultiGPU] All workers launched. Waiting...\n")
    for proc, gpu_id in procs:
        proc.wait()
        ok = "✓" if proc.returncode == 0 else "✗"
        print(f"  {ok}  GPU {gpu_id}  (PID {proc.pid}): exit code {proc.returncode}")

    # Clean up temp files (workers should have, but just in case)
    for tf in temp_files:
        try:
            os.unlink(tf)
        except OSError:
            pass

    # ── Rebuild merged summary ──
    all_results = _rebuild_merged_summary(output_root)
    os.makedirs(output_root, exist_ok=True)
    merged_path = os.path.join(output_root, "pipeline_merged_summary.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pictures_root": pictures_root,
                "num_cases_processed": len(all_results),
                "results": all_results,
                "sam3_gpus": sam3_gpus,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n[MultiGPU] Done!  {len(all_results)} cases processed across GPUs {sam3_gpus}")
    print(f"  Merged summary: {merged_path}")


if __name__ == "__main__":
    main()
