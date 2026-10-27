import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import imagehash

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}


def calculate_perceptual_hash(image_path):
    try:
        with Image.open(image_path) as img:
            return imagehash.phash(img)
    except Exception as e:
        print(f"无法处理图片 {image_path}: {e}")
        return None


def collect_image_paths(folder_path):
    """递归收集文件夹下所有图片路径"""
    folder_path = Path(folder_path)
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(folder_path.rglob(f'*{ext}'))
        # 兼容大写扩展名
        paths.extend(folder_path.rglob(f'*{ext.upper()}'))
    # 去重（rglob 大小写在 Windows 上可能重复）
    return list(dict.fromkeys(paths))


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
    删除 A 中内容相似的图片。B 侧文件不删除。
    """
    B_dirs = normalize_paths(B_path)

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

    # 比对：对每个 A 图，只要命中任一 B 图即标记删除
    # B 很多时可用多线程比对；一般哈希阶段更耗时，串行比对即可
    duplicates_to_remove = []
    for a_hash, a_path in A_images:
        for b_hash, b_path in B_hashes:
            if is_similar_image(a_hash, b_hash, similarity_threshold):
                duplicates_to_remove.append(a_path)
                print(f"找到相似: {a_path}  <->  {b_path}")
                break

    print(f"A 中待删相似图: {len(duplicates_to_remove)}")
    if not duplicates_to_remove:
        print("没有需要删除的图片")
        return

    print("\n将要删除:")
    for p in duplicates_to_remove:
        print(f"  - {p}")

    removed = 0
    for p in duplicates_to_remove:
        try:
            p.unlink()
            print(f"已删除: {p}")
            removed += 1
        except Exception as e:
            print(f"删除失败 {p}: {e}")

    print(f"\n完成，共删除 {removed} 张")

if __name__=='__main__':
    
    similarity_threshold=0
    # 获取用户输入  根据B中的图像，删除A文件夹下的相似图片。
    A =fr"/home/gp/0workspace/01project/CSY2681(2526二期)/project-balloon/Balloon/val/images/"      #删除该文件夹中重复相似的图片

    # 不改变B 该文件夹内容：多个路径列表 或者单个路径
    B = [
        # fr"D:\00Workspace\fire\待标注\91844fire\images",
              # fr'D:\00Workspace\fire\fire【标注中】\fire-smoke\images',
              # fr'D:\00Workspace\fire\fire【标注中】\open_fire\images',
              # fr'D:\00Workspace\fire\fire【标注中】\VOCdevkit【只标注了火】\images',
              # fr'D:\00Workspace\fire\fire【标注中】\只标注了烟\images',
              # fr'D:\00Workspace\fire\OK\FASDD_CV\train\images',
            #   fr'D:\00Workspace\fire\OK\car_fire_dataset_1014\images',
            #   fr'D:\00Workspace\fire\OK\ship_fire_dataset_1013\images',
            #     fr'D:\00Workspace\fire\待标注\images'

            fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloon/balloon_20260723ok/train/images/',
            fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloon/balloon_20260723ok/val/images/',
            fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloon/balloon_OKC/train/images/',
            fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloon/balloon_OKC/val/images/',

              ]


    remove_duplicate_images_from_A(A, B, similarity_threshold, max_workers=16)