import json
import random
from pathlib import Path


def resolve_image_path(image_path: str, data_root: Path) -> str:
    p = Path(image_path)

    if p.is_absolute():
        return str(p)

    # 相对路径，例如 images/xxx.jpg
    return str((data_root / p).resolve())


def convert_one(item, data_root: Path):
    messages = item["messages"]

    user_msg = messages[0]
    assistant_msg = messages[1]

    content = user_msg["content"]

    image_paths = []
    text_parts = []

    if isinstance(content, list):
        for c in content:
            if c["type"] == "image":
                image_paths.append(resolve_image_path(c["image"], data_root))
            elif c["type"] == "text":
                text_parts.append(c["text"])
    else:
        text_parts.append(str(content))

    if not image_paths:
        raise ValueError("No image found in sample")

    for img in image_paths:
        if not Path(img).exists():
            raise FileNotFoundError(f"Image not found: {img}")

    user_text = "<image>" * len(image_paths) + "\n" + "\n".join(text_parts)

    return {
        "messages": [
            {
                "role": "user",
                "content": user_text,
            },
            {
                "role": "assistant",
                "content": assistant_msg["content"],
            },
        ],
        "images": image_paths,
    }


def process_dataset(data_root: Path, val_ratio: float = 0.05, seed: int = 42):
    # 自动找 jsonl，也可以手动改成你的文件名
    jsonl_files = list(data_root.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No jsonl found in {data_root}")

    # 优先用 coco_*.jsonl，否则用第一个
    src_jsonl = None
    for f in jsonl_files:
        if f.name.startswith("coco_"):
            src_jsonl = f
            break
    if src_jsonl is None:
        src_jsonl = jsonl_files[0]

    out_train = data_root / "train_swift.jsonl"
    out_val = data_root / "val_swift.jsonl"

    print(f"[{data_root.name}] Using source jsonl: {src_jsonl}")

    samples = []
    skipped = 0
    with open(src_jsonl, "r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            try:
                samples.append(convert_one(item, data_root))
            except FileNotFoundError as e:
                skipped += 1

    if skipped > 0:
        print(f"  ⚠ Skipped {skipped} samples with missing images")

    random.seed(seed)
    random.shuffle(samples)

    val_num = max(1, int(len(samples) * val_ratio))
    val_samples = samples[:val_num]
    train_samples = samples[val_num:]

    with open(out_train, "w", encoding="utf-8") as f:
        for x in train_samples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    with open(out_val, "w", encoding="utf-8") as f:
        for x in val_samples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print("=" * 80)
    print(f"[{data_root.name}] Total: {len(samples)}")
    print(f"  Train: {len(train_samples)} -> {out_train}")
    print(f"  Val:   {len(val_samples)} -> {out_val}")
    print("=" * 80)


def main():
    datasets = [
        Path("/mnt/sam3_interactive_refine/fine_tune/person_sft_3000"),
        Path("/mnt/sam3_interactive_refine/fine_tune/person_sft_20000"),
    ]

    for data_root in datasets:
        if not data_root.exists():
            print(f"⚠ Skipping {data_root} (not found)")
            continue
        # 如果已有 train_swift.jsonl，跳过
        if (data_root / "train_swift.jsonl").exists():
            print(f"[{data_root.name}] train_swift.jsonl already exists, skipping. Delete it to regenerate.")
            continue
        process_dataset(data_root)


if __name__ == "__main__":
    main()
