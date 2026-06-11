import base64
import json
import os
from typing import Any, Dict

from PIL import Image
import requests


def _extract_text_from_responses_json(resp_json: Dict[str, Any]) -> str:
    # 1) Some gateways may return a direct output_text field.
    output_text = resp_json.get("output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    # 2) Standard responses structure: output[*].content[*].text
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

    # 3) Fallback for chat-completions style compatibility.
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
    model: str = "qwen3-vl-plus",
    reasoning_effort: str = "high",
) -> Dict[str, Any]:
    if not api_key:
        raise EnvironmentError(
            "API key is not set. Please set DMX_API_KEY or fill api_key directly in main()."
        )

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

    response = requests.post(
        api_url,
        headers=headers,
        json=payload,
        timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"API request failed [{response.status_code}]: {response.text}")

    resp_json = response.json()
    raw_text = _extract_text_from_responses_json(resp_json)

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError(f"Empty text content returned by API: {resp_json}")

    result_json = _extract_json_from_text(raw_text)

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    return {
        "output_json_path": output_json_path,
        "image_size": {"W": image_w, "H": image_h},
        "model": model,
    }


def main() -> None:
    # ====== 请在这里填写你的输入 ======
    prompt_path = "/mnt/sam3_interactive_refine/prompts/prompt-v9.txt"
    image_path = "/mnt/sam3_interactive_refine/pictures/7b2d8cda4e78a66f6f6f08a8dc1bf6b272d80947e8ea446c94ff53402ff5d6c0/1_original.jpg"
    mask_path = "/mnt/sam3_interactive_refine/pictures/7b2d8cda4e78a66f6f6f08a8dc1bf6b272d80947e8ea446c94ff53402ff5d6c0/2_mask_sam3.png"
    output_json_path = "/mnt/sam3_interactive_refine/output/prompt_gpt_7b2d8cda4e78a66f6f6f08a8dc1bf6b272d80947e8ea446c94ff53402ff5d6c0.json"
    api_url = "https://www.dmxapi.cn/v1/responses"
    api_key = "sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s"
    model = "gpt-5.4"
    reasoning_effort = "high"
    # ================================

    result = generate_quality_json(
        prompt_path=prompt_path,
        image_path=image_path,
        mask_path=mask_path,
        output_json_path=output_json_path,
        api_url=api_url,
        api_key=api_key,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    print(result)


if __name__ == "__main__":
    main()
