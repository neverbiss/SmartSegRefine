import os
import sys
import time

import mmengine.fileio as fileio
from mmengine.fileio import register_backend
from tqdm import tqdm

sys.path.append("/mnt/SAMRefiner")
from aoss_backend import AossBackend

# =========================
# 配置
# =========================

S3_BASE = "s3://isp_wangyuan/datasets"

CASE_SUBPATH = (
    "test_video_20260427_all_frames_tetras_rotate"
    "/OVH9000_DCG_20260319_complicated_light"
    "/mp4/honormagic7pro/00__VID_20260319_190235"
)

# 四个 s3 数据源
S3_PATHS = {
    "original":  f"{S3_BASE}/SemanticSegmentation/{CASE_SUBPATH}",
    "sam3_mask": f"{S3_BASE}/videomama_outoput/sam3_mask/{CASE_SUBPATH}",
    "sam3_vis":   f"{S3_BASE}/videomama_outoput/sam3_visualize/{CASE_SUBPATH}",
    "matting":    f"{S3_BASE}/videomama_outoput/matting/{CASE_SUBPATH}",
}

# 本地输出根目录
OUT_ROOT = "/mnt/sam3_interactive_refine/pictures/video_case"

# 每个子目录对应的本地文件夹名
LOCAL_DIR_MAP = {
    "original":  "1_original",
    "sam3_mask": "2_mask_sam3",
    "sam3_vis":   "3_vis_sam3",
    "matting":    "4_matting",
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def _try_register_aoss_backend():
    try:
        register_backend("aoss", AossBackend, force=True, prefixes="s3")
        if "aoss" not in fileio.FileClient._backends:
            fileio.FileClient._backends["aoss"] = AossBackend
        return True
    except Exception as e:
        print(f"[Warning] Failed to register AOSS backend: {e}")
        return False


def _create_file_client():
    backend_ready = _try_register_aoss_backend()
    if not backend_ready:
        return fileio.FileClient()
    try:
        return fileio.FileClient(**{"backend": "aoss"})
    except Exception as e:
        print(f"[Warning] Failed to create AOSS FileClient, fallback default: {e}")
        return fileio.FileClient()


def _retry(func, retries=3, sleep_base=1.0):
    last_err = None
    for i in range(retries):
        try:
            return func()
        except Exception as e:
            last_err = e
            if i < retries - 1:
                time.sleep(sleep_base * (i + 1))
    raise last_err


def _get_bytes_with_retry(client, path, retries=3):
    return _retry(lambda: client.get(path), retries=retries)


def _save_bytes(data, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(data)


def _list_files(client, s3_dir):
    print(f"Listing files from: {s3_dir}")
    items = client.list_dir_or_file(
        s3_dir, list_dir=False, list_file=True, recursive=True
    )
    filenames = sorted(set(os.path.basename(x) for x in items))
    print(f"Found {len(filenames)} files.")
    return filenames


def main():
    client = _create_file_client()

    # 列出 original 目录下的所有图像文件名作为基准
    original_files = _list_files(client, S3_PATHS["original"])
    image_files = [f for f in original_files if any(f.lower().endswith(ext) for ext in IMAGE_EXTS)]
    print(f"Image files to download: {len(image_files)}")

    total = len(image_files) * len(S3_PATHS)
    pbar = tqdm(total=total, desc="Downloading video case data")

    for key, s3_path in S3_PATHS.items():
        local_dir = os.path.join(OUT_ROOT, LOCAL_DIR_MAP[key])
        os.makedirs(local_dir, exist_ok=True)

        # 列出该目录下所有文件
        all_files = _list_files(client, s3_path)

        for fname in image_files:
            s3_file = s3_path.rstrip("/") + "/" + fname
            local_file = os.path.join(local_dir, fname)

            # 如果该文件不存在于当前 s3 目录中，尝试找同名文件
            if fname not in all_files:
                # 有些目录可能文件名略有不同，做宽松匹配
                stem = os.path.splitext(fname)[0]
                matches = [f for f in all_files if os.path.splitext(f)[0] == stem]
                if matches:
                    s3_file = s3_path.rstrip("/") + "/" + matches[0]
                    local_file = os.path.join(local_dir, matches[0])
                else:
                    pbar.update(1)
                    continue

            try:
                data = _get_bytes_with_retry(client, s3_file)
                _save_bytes(data, local_file)
            except Exception as e:
                print(f"[Warning] Failed to download {s3_file}: {e}")

            pbar.update(1)

    pbar.close()
    print(f"\nDone. Data saved to: {OUT_ROOT}")
    for key, dir_name in LOCAL_DIR_MAP.items():
        print(f"  {key}: {os.path.join(OUT_ROOT, dir_name)}")


if __name__ == "__main__":
    main()