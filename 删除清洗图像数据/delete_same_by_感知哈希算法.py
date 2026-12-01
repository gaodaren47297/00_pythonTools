import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import imagehash

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}
DELETED_DIR_NAME = "_deleted_duplicates"


def calculate_perceptual_hash(image_path):
    try:
        with Image.open(image_path) as img:
            return imagehash.phash(img)
    except Exception as e:
        print(f"无法处理图片 {image_path}: {e}")
        return None


def collect_image_paths(folder_path):
    """递归收集文件夹下所有图片路径（跳过删除目录）。"""
    folder_path = Path(folder_path)
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(folder_path.rglob(f'*{ext}'))
        # 兼容大写扩展名
        paths.extend(folder_path.rglob(f'*{ext.upper()}'))
    # 去重（rglob 大小写在 Windows 上可能重复），并跳过删除目录
    return list(dict.fromkeys(
        p for p in paths if DELETED_DIR_NAME not in p.parts
    ))


def unique_dest_path(trash_dir, file_path):
    """生成目标路径；若重名则追加序号。"""
    trash_dir = Path(trash_dir)
    file_path = Path(file_path)
    dest = trash_dir / file_path.name
    if not dest.exists():
        return dest
    stem, suffix = file_path.stem, file_path.suffix
    i = 1
    while True:
        dest = trash_dir / f"{stem}_{i}{suffix}"
        if not dest.exists():
            return dest
        i += 1


def normalize_paths(path_or_paths):
    """str -> [Path]；list/tuple -> [Path, ...]"""
    if isinstance(path_or_paths, (list, tuple)):
        return [Path(p) for p in path_or_paths]
    return [Path(path_or_paths)]


def hash_images_parallel(image_paths, max_workers=None):
    """多线程计算感知哈希，返回 [(hash, path), ...]"""
    if not image_paths:
        return []

    if max_workers is None:
        # I/O + 轻量 CPU：workers 略大于 CPU 核数通常更好
        max_workers = min(32, (os.cpu_count() or 4) * 2)

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(calculate_perceptual_hash, p): p
            for p in image_paths
        }
        done = 0
        total = len(future_map)
        for future in as_completed(future_map):
            done += 1
            if done % 200 == 0 or done == total:
                print(f"  哈希进度: {done}/{total}")
            p = future_map[future]
            h = future.result()
            if h is not None:
                results.append((h, p))
    return results


def get_all_images_hashes(folder_path, max_workers=None):
    paths = collect_image_paths(folder_path)
    return hash_images_parallel(paths, max_workers=max_workers)


def is_similar_image(hash1, hash2, threshold=5):
    return (hash1 - hash2) <= threshold


def remove_duplicate_images_from_A(A_path, B_path, similarity_threshold=5, max_workers=None):
    """
    根据 B（单个目录 或 多个目录 list/tuple）中的图片，
    将 A 中内容相似的图片移到 A/_deleted_duplicates。B 侧文件不动。
    """
    A_path = Path(A_path)
    B_dirs = normalize_paths(B_path)
    trash_dir = A_path / DELETED_DIR_NAME

    print(f"正在扫描 B 侧 {len(B_dirs)} 个文件夹...")
    B_hashes = []
    for i, bdir in enumerate(B_dirs, 1):
        print(f"  [{i}/{len(B_dirs)}] {bdir}")
        part = get_all_images_hashes(bdir, max_workers=max_workers)
        B_hashes.extend(part)
        print(f"    本目录有效哈希: {len(part)}")

    print(f"=========B 侧合计有效图片哈希: {len(B_hashes)}================")
    if not B_hashes:
        print("B 中没有找到任何图片")
        return

    print("正在扫描 A 文件夹...")
    A_images = get_all_images_hashes(A_path, max_workers=max_workers)
    print(f"A 侧有效图片: {len(A_images)}")

    # 比对：对每个 A 图，只要命中任一 B 图即标记移动
    # B 很多时可用多线程比对；一般哈希阶段更耗时，串行比对即可
    duplicates_to_remove = []
    for a_hash, a_path in A_images:
        for b_hash, b_path in B_hashes:
            if is_similar_image(a_hash, b_hash, similarity_threshold):
                duplicates_to_remove.append(a_path)
                print(f"找到相似: {a_path}  <->  {b_path}")
                break

    print(f"A 中待移动相似图: {len(duplicates_to_remove)}")
    if not duplicates_to_remove:
        print("没有需要移动的图片")
        return

    print(f"\n将移至 {trash_dir}:")
    for p in duplicates_to_remove:
        print(f"  - {p}")

    trash_dir.mkdir(exist_ok=True)
    removed = 0
    for p in duplicates_to_remove:
        try:
            dest = unique_dest_path(trash_dir, p)
            shutil.move(str(p), str(dest))
            print(f"已移动: {p} -> {dest}")
            removed += 1
        except Exception as e:
            print(f"移动失败 {p}: {e}")

    print(f"\n完成，共移动 {removed} 张到 {trash_dir}")

'''
python 删除清洗图像数据/delete_same_by_感知哈希算法copy.py
'''

if __name__=='__main__':
    
    similarity_threshold=2

    # 获取用户输入  根据B中的图像，删除A文件夹下的相似图片。
    A =rf'C:\Users\admin\Desktop\tempData\maybeOK\images\imagesbak'

    # 不改变B 该文件夹内容：多个路径列表 或者单个路径
    B = [
        # fr'C:\Users\admin\Desktop\tempData\ship_data_need_handle\给到标注20261120\needlabel\images',
        # fr'C:\Users\admin\Desktop\tempData\ship_data_need_handle\给到标注20261120\补标签\images',
        


        fr'D:\00Workspace\dataset_RGBship20261030\iShip-1V2\train\images',
        fr'D:\00Workspace\dataset_RGBship20261030\iShip-1V2\val\images',
        fr'D:\00Workspace\dataset_RGBship20261030\JunJian\train\images',
        fr'D:\00Workspace\dataset_RGBship20261030\JunJian\val\images',
        fr'D:\00Workspace\dataset_RGBship20261030\RGBship_parts20260424\train\images',
        fr'D:\00Workspace\dataset_RGBship20261030\RGBship_parts20260424\val\images',




        ]


    remove_duplicate_images_from_A(A, B, similarity_threshold, max_workers=16)