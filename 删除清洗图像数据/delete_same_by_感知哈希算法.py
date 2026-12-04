import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import imagehash
import cv2
import numpy as np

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


def is_similar_hash(hash1, hash2, threshold=5):
    return (hash1 - hash2) <= threshold

def get_grid_histogram(image_path, grid_size=(3, 3)):
    """计算图像的空间分块颜色直方图特征"""
    img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.resize(img, (150, 150))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    h, w = hsv.shape[:2]
    cell_h, cell_w = h // grid_size[0], w // grid_size[1]
    
    hist_features = []
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            cell = hsv[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
            hist = cv2.calcHist([cell], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
            hist_features.extend(hist.flatten())
            
    return np.array(hist_features)

def is_similar_grid_hist(feat1, feat2, threshold=0.85):
    """比较两个直方图特征的相关性"""
    if feat1 is None or feat2 is None:
        return False
    correlation = cv2.compareHist(feat1.astype(np.float32), feat2.astype(np.float32), cv2.HISTCMP_CORREL)
    return correlation >= threshold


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
    
    # 缓存 B 图的直方图特征，避免重复计算
    b_hist_cache = {}
    
    for a_hash, a_path in A_images:
        a_hist = None # 延迟计算 A 图直方图
        
        for b_hash, b_path in B_hashes:
            if is_similar_hash(a_hash, b_hash, similarity_threshold):
                # 哈希相似，进行颜色直方图二次核验
                if a_hist is None:
                    a_hist = get_grid_histogram(a_path)
                
                if b_path not in b_hist_cache:
                    b_hist_cache[b_path] = get_grid_histogram(b_path)
                b_hist = b_hist_cache[b_path]
                
                if is_similar_grid_hist(a_hist, b_hist):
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
    
    similarity_threshold=0

    # 获取用户输入  根据B中的图像，删除A文件夹下的相似图片。
    A =rf'/home/gaoping/桌面/新建文件夹/20261204/balloon_scorpion-sphinx-b1ad2029/images/'

    # 不改变B 该文件夹内容：多个路径列表 或者单个路径
    B = [
        fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloonV3/balloon_20260723ok/train/images/',
        fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloonV3/balloon_20260723ok/val/images/',
        fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloonV3/balloon_OKC/train/images/',
        fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloonV3/balloon_OKC/val/images/',
        fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloonV1_delete_part_merge/balloon_paishe/train/images/',
        fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloonV1_delete_part_merge/balloon_paishe/val/images/',
        

        ]


    remove_duplicate_images_from_A(A, B, similarity_threshold, max_workers=16)