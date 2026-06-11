import base64
import json
import os
from typing import Any, Dict

from PIL import Image
import requests


def _image_to_base64_and_mime(image_path: str) -> tuple[str, str]:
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

    return b64, mime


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
    model: str = "gemini-2.5-flash",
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
    image_b64, image_mime = _image_to_base64_and_mime(image_path)
    mask_b64, mask_mime = _image_to_base64_and_mime(mask_path)

    headers = {
        "Content-Type": "application/json",
    }

    # Gemini endpoint style: /v1beta/models/{model}:generateContent?key=...
    request_url = f"{api_url.rstrip('/')}/models/{model}:generateContent?key={api_key}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt_text},
                    {
                        "inline_data": {
                            "mime_type": image_mime,
                            "data": image_b64,
                        }
                    },
                    {
                        "inline_data": {
                            "mime_type": mask_mime,
                            "data": mask_b64,
                        }
                    },
                ],
            }
        ],
    }

    response = requests.post(
        request_url,
        headers=headers,
        json=payload,
        timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"API request failed [{response.status_code}]: {response.text}")

    resp_json = response.json()
    try:
        parts = resp_json["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"Unexpected API response format: {resp_json}") from e

    text_parts = []
    for part in parts:
        if isinstance(part, dict) and "text" in part:
            text_parts.append(part.get("text", ""))
    raw_text = "\n".join(text_parts).strip()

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
    prompt_path = "/mnt/sam3_interactive_refine/prompts/prompt-v8.txt"
    image_path = "/mnt/sam3_interactive_refine/pictures/6ff396f920264f1198fcde41f892775a5b3d47c241dee2cc9483d13b6f5d0b6d/1_original.jpg"
    mask_path = "/mnt/sam3_interactive_refine/pictures/6ff396f920264f1198fcde41f892775a5b3d47c241dee2cc9483d13b6f5d0b6d/2_mask_sam3.png"
    output_json_path = "/mnt/sam3_interactive_refine/output/prompt_gemini_2.json"
    api_url = "https://www.dmxapi.cn/v1beta"
    #api_url = "https://www.dmxapi.cn"
    api_key = "sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s"
    model = "gemini-3.1-pro-preview"
    # ================================

    result = generate_quality_json(
        prompt_path=prompt_path,
        image_path=image_path,
        mask_path=mask_path,
        output_json_path=output_json_path,
        api_url=api_url,
        api_key=api_key,
        model=model,
    )
    print(result)


if __name__ == "__main__":
    main()
