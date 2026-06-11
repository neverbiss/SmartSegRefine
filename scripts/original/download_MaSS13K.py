import os
import sys
import csv
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import mmengine.fileio as fileio
from mmengine.fileio import register_backend

# 按你现有脚本的方式导入 AossBackend
sys.path.append("/mnt/SAMRefiner")
from aoss_backend import AossBackend


# =========================
# 配置
# =========================

IMAGE_ROOT = "s3://isp_wangyuan/datasets/SemanticSegmentation/MaSS13K/test"
ANN_ROOT = "s3://isp_wangyuan/datasets/SemanticSegmentation/MaSS13K/annotations/test"

OUT_ROOT = "/mnt/sam3_interactive_refine/pictures/MaSS13K"

OUT_IMG_DIR = os.path.join(OUT_ROOT, "images")
OUT_ANN_DIR = os.path.join(OUT_ROOT, "annotations")

MAX_IMAGES = 2000

# MaSS13K 官方 label：person = 1
PERSON_LABEL_ID = 1

# 过滤掉很小的人像区域，避免只含极少 person 像素的图
# 如果你想更宽松，可以改成 100；如果想人像更明显，可以改成 5000 或 10000
MIN_PERSON_PIXELS = 1000

# 图片后缀候选
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

# annotation 后缀
ANN_SUFFIX = ".png"


def _is_s3(path: str) -> bool:
    return str(path).startswith("s3://")


def _try_register_aoss_backend() -> bool:
    """注册 AOSS 后端"""
    try:
        register_backend("aoss", AossBackend, force=True, prefixes="s3")
        if "aoss" not in fileio.FileClient._backends:
            fileio.FileClient._backends["aoss"] = AossBackend
        return True
    except Exception as e:
        print(f"[Warning] Failed to register AOSS backend: {e}")
        return False


def _create_file_client() -> fileio.FileClient:
    """创建支持 s3:// 的 FileClient"""
    backend_ready = _try_register_aoss_backend()
    if not backend_ready:
        return fileio.FileClient()

    try:
        return fileio.FileClient(**{"backend": "aoss"})
    except Exception as e:
        print(f"[Warning] Failed to create AOSS FileClient, fallback default: {e}")
        return fileio.FileClient()


def _retry(func, retries: int = 3, sleep_base: float = 1.0):
    """简单重试"""
    last_err = None
    for i in range(retries):
        try:
            return func()
        except Exception as e:
            last_err = e
            if i < retries - 1:
                time.sleep(sleep_base * (i + 1))
    raise last_err


def _get_bytes_with_retry(client: fileio.FileClient, path: str, retries: int = 3) -> bytes:
    """读取 s3 或本地文件 bytes"""
    if _is_s3(path):
        return _retry(lambda: client.get(path), retries=retries)
    with open(path, "rb") as f:
        return f.read()


def _save_bytes(data: bytes, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(data)


def _read_mask(client: fileio.FileClient, ann_path: str) -> np.ndarray:
    """读取 annotation mask，不 convert，保留 label id"""
    ann_bytes = _get_bytes_with_retry(client, ann_path)
    mask = Image.open(BytesIO(ann_bytes))
    return np.array(mask)


def _has_person(mask: np.ndarray, min_pixels: int = MIN_PERSON_PIXELS) -> tuple[bool, int]:
    """
    判断 MaSS13K annotation 是否含 person。

    正常情况：
      mask 是单通道 label id 图，person = 1。

    兼容情况：
      如果 mask 被保存成 RGB 可视化图，则兼容 person palette = [255, 0, 0]。
    """
    if mask.ndim == 2:
        person_pixels = int(np.sum(mask == PERSON_LABEL_ID))
        return person_pixels >= min_pixels, person_pixels

    if mask.ndim == 3 and mask.shape[2] >= 3:
        # 兼容 RGB palette，可视化图中 person 通常是红色
        person_region = (
            (mask[:, :, 0] == 255)
            & (mask[:, :, 1] == 0)
            & (mask[:, :, 2] == 0)
        )
        person_pixels = int(np.sum(person_region))
        return person_pixels >= min_pixels, person_pixels

    return False, 0


def _join_s3(root: str, name: str) -> str:
    return root.rstrip("/") + "/" + name.lstrip("/")


def _list_annotation_files(client: fileio.FileClient, ann_root: str) -> list[str]:
    """列出 annotation/test 下所有 png mask 文件名"""
    print(f"Listing annotations from: {ann_root}")

    if _is_s3(ann_root):
        items = client.list_dir_or_file(
            ann_root,
            list_dir=False,
            list_file=True,
            suffix=ANN_SUFFIX,
            recursive=False,
        )
        # 不同 backend 可能返回相对路径或完整路径，这里统一取 basename
        ann_files = [os.path.basename(x) for x in items if x.endswith(ANN_SUFFIX)]
    else:
        ann_files = [x for x in os.listdir(ann_root) if x.endswith(ANN_SUFFIX)]

    ann_files = sorted(set(ann_files))
    print(f"Found {len(ann_files)} annotation files.")
    return ann_files


def _find_image_path(client: fileio.FileClient, image_root: str, image_id: str) -> tuple[str | None, str | None]:
    """
    根据 annotation 文件名 stem 查找对应原图。
    例如 xxx.png -> xxx.jpg / xxx.jpeg / xxx.png
    """
    for ext in IMAGE_EXTS:
        img_name = image_id + ext
        img_path = _join_s3(image_root, img_name) if _is_s3(image_root) else os.path.join(image_root, img_name)
        try:
            _get_bytes_with_retry(client, img_path, retries=1)
            return img_path, img_name
        except Exception:
            continue

    return None, None


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_ANN_DIR, exist_ok=True)

    manifest_path = os.path.join(OUT_ROOT, "mass13k_person_test_300_manifest.csv")
    filelist_path = os.path.join(OUT_ROOT, "mass13k_person_test_300.txt")

    print("=" * 80)
    print("Download MaSS13K test images containing person")
    print(f"IMAGE_ROOT: {IMAGE_ROOT}")
    print(f"ANN_ROOT:   {ANN_ROOT}")
    print(f"OUT_ROOT:   {OUT_ROOT}")
    print(f"MAX_IMAGES: {MAX_IMAGES}")
    print(f"PERSON_LABEL_ID: {PERSON_LABEL_ID}")
    print(f"MIN_PERSON_PIXELS: {MIN_PERSON_PIXELS}")
    print("=" * 80)

    client = _create_file_client()

    ann_files = _list_annotation_files(client, ANN_ROOT)
    if not ann_files:
        print("[Error] No annotation files found.")
        return

    selected = []
    skipped_no_person = 0
    skipped_no_image = 0
    skipped_error = 0

    pbar = tqdm(total=MAX_IMAGES, desc="Downloading person test data")

    for ann_file in ann_files:
        if len(selected) >= MAX_IMAGES:
            break

        image_id = os.path.splitext(ann_file)[0]
        ann_path = _join_s3(ANN_ROOT, ann_file) if _is_s3(ANN_ROOT) else os.path.join(ANN_ROOT, ann_file)

        try:
            # 1. 读取 annotation，判断是否包含 person
            mask = _read_mask(client, ann_path)
            has_person, person_pixels = _has_person(mask)

            if not has_person:
                skipped_no_person += 1
                continue

            # 2. 找对应原图
            img_path, img_name = _find_image_path(client, IMAGE_ROOT, image_id)
            if img_path is None:
                print(f"\n[Warning] Image not found for annotation: {ann_file}")
                skipped_no_image += 1
                continue

            # 3. 下载 annotation 和 image
            ann_bytes = _get_bytes_with_retry(client, ann_path)
            img_bytes = _get_bytes_with_retry(client, img_path)

            out_ann_path = os.path.join(OUT_ANN_DIR, ann_file)
            out_img_path = os.path.join(OUT_IMG_DIR, img_name)

            _save_bytes(ann_bytes, out_ann_path)
            _save_bytes(img_bytes, out_img_path)

            selected.append({
                "image_id": image_id,
                "image_name": img_name,
                "ann_name": ann_file,
                "person_pixels": person_pixels,
                "src_image": img_path,
                "src_annotation": ann_path,
                "dst_image": out_img_path,
                "dst_annotation": out_ann_path,
            })

            pbar.update(1)

        except Exception as e:
            skipped_error += 1
            print(f"\n[Error] Failed on {ann_file}: {e}")
            continue

    pbar.close()

    # 4. 写 manifest，方便后面算 mIoU / BIoU 时读取
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "image_name",
                "ann_name",
                "person_pixels",
                "src_image",
                "src_annotation",
                "dst_image",
                "dst_annotation",
            ],
        )
        writer.writeheader()
        writer.writerows(selected)

    # 5. 写简单 filelist，格式：image_path annotation_path
    with open(filelist_path, "w", encoding="utf-8") as f:
        for item in selected:
            f.write(f"{item['dst_image']} {item['dst_annotation']}\n")

    print("\n" + "=" * 80)
    print(f"Done. Downloaded {len(selected)} image-annotation pairs.")
    print(f"Images saved to:      {OUT_IMG_DIR}")
    print(f"Annotations saved to: {OUT_ANN_DIR}")
    print(f"Manifest saved to:    {manifest_path}")
    print(f"File list saved to:   {filelist_path}")
    print("-" * 80)
    print(f"Skipped no person: {skipped_no_person}")
    print(f"Skipped no image:  {skipped_no_image}")
    print(f"Skipped errors:    {skipped_error}")
    print("=" * 80)


if __name__ == "__main__":
    main()


