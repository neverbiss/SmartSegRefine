import os

import pipeline_iter_seg_first_v0428_hqsam as base


_BASE_RESOLVE_CASE_IMAGES = base._resolve_case_images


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


def run_pipeline_mass13k_100(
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
    image_filename: str = "",
    device: str = None,
    max_images: int = 100,
):
    base._resolve_case_images = lambda pictures_root, single_case_id="", image_filename="": _resolve_case_images_limited(
        pictures_root=pictures_root,
        single_case_id=single_case_id,
        image_filename=image_filename,
        max_images=max_images,
    )
    return base.run_pipeline_first_stage_only(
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
        image_filename=image_filename,
        device=device,
    )


def main():
    # ====== Fill your inputs here ======
    pictures_root = "/mnt/sam3_interactive_refine/pictures/human portrait"
    if not os.path.isdir(pictures_root):
        pictures_root = "/home/mnt/sam3_interactive_refine/pictures/human portrait"

    # Leave empty to process all images under pictures_root.
    # In flat-folder mode, single_case_id can be image filename or filename stem.
    single_case_id = ""

    prompt_first_stage_path = "/mnt/sam3_interactive_refine/prompts/prompt-v14.txt"
    prompt_iteration_path = "/mnt/sam3_interactive_refine/prompts/prompt-iteration-v3.txt"
    ckpt_path = "/mnt/sam3/sam3.pt"
    output_root = "/mnt/sam3_interactive_refine/output_iter/human_portrait_0512"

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

    image_filename = ""

    device = None  # None / "cpu" / "cuda"
    max_images = 100
    # ================================

    result = run_pipeline_mass13k_100(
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
