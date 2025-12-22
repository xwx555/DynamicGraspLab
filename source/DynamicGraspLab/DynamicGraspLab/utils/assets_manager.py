import os
import shutil
import zipfile
import requests
from tqdm import tqdm


def check_and_download_assets(target_dir: str, download_url: str):
    """
    检查 target_dir 是否存在，如果不存在则从 download_url 下载并解压。
    """
    # 检查文件夹是否已经存在且有内容
    if os.path.exists(target_dir) and os.path.isdir(target_dir):
        # 如果文件夹里有东西，就认为已经下载好了
        if len(os.listdir(target_dir)) > 0:
            return
        else:
            print(
                f"[AssetsManager] Assets directory exists but is empty, preparing to re-download..."
            )
            shutil.rmtree(target_dir)  # 删除空文件夹

    print(f"\n[AssetsManager] No assets detected!")
    print(f"[AssetsManager] Downloading assets from GitHub Releases...")
    print(f" -> Source: {download_url}")
    print(f" -> Destination: {target_dir}")

    # 把压缩包下载到 target_dir 的父目录
    root_dir = os.path.dirname(target_dir)
    os.makedirs(root_dir, exist_ok=True)
    zip_path = os.path.join(root_dir, "assets_temp.zip")

    # 下载
    try:
        response = requests.get(download_url, stream=True)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        block_size = 1024  # 1KB

        with open(zip_path, "wb") as file, tqdm(
            desc="Downloading",
            total=total_size,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                size = file.write(data)
                bar.update(size)

        print("[AssetsManager] Download complete, extracting...")

        # 解压
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(root_dir)

        print("[AssetsManager] Assets extracted successfully!\n")

    except Exception as e:
        print(f"[AssetsManager] Error: {e}")
        # 下载失败清理残余文件
        if os.path.exists(zip_path):
            os.remove(zip_path)
        raise e
    finally:
        # 清理压缩包
        if os.path.exists(zip_path):
            os.remove(zip_path)
