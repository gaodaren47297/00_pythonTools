import os
import shutil
import cv2
import numpy as np
from pathlib import Path

DELETED_DIR_NAME = "_deleted_black_corners"


def is_corner_black(image, corner_position,roi_size=15, threshold=10):
    """
    检查图像角落区域是否为黑色
    :param image: 图像数组
    :param corner_position: 角落位置 ('top-left', 'top-right', 'bottom-left', 'bottom-right')
    :param threshold: 黑色判断阈值，平均像素值低于此值认为是黑色
    :roi_size : 像素的区域大小
    :return: 是否为黑色区域
    """
    height, width = image.shape[:2]

    if corner_position == 'top-left':
        roi = image[0:roi_size, 0:roi_size]
    elif corner_position == 'top-right':
        roi = image[0:roi_size, width - roi_size:width]
    elif corner_position == 'bottom-left':
        roi = image[height - roi_size:height, 0:roi_size]
    elif corner_position == 'bottom-right':
        roi = image[height - roi_size:height, width - roi_size:width]
    else:
        return False

    # 计算区域的平均像素值
    if len(image.shape) == 3:  # 彩色图像
        mean_value = np.mean(roi)
    else:  # 灰度图像
        mean_value = np.mean(roi)

    return mean_value <= threshold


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


def count_black_corners(image_path, threshold=10, roi_size=15):
    """
    统计图像四个角落中黑色角落的数量。
    :return: 黑角数量；无法读取时返回 None
    """
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"无法读取图像: {image_path}")
        return None

    corners = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
    black_corners_count = 0
    for corner in corners:
        if is_corner_black(image, corner, roi_size=roi_size, threshold=threshold):
            black_corners_count += 1
    return black_corners_count


def process_folder(folder_path, threshold=30, roi_size=15, min_black_corners=4):
    """
    处理文件夹中的所有图片。
    黑角数量 >= min_black_corners 的图片移到 folder_path/_deleted_black_corners。
    """
    folder_path = Path(folder_path)
    min_black_corners = min(4, max(1, int(min_black_corners)))

    if not folder_path.exists():
        print(f"文件夹不存在: {folder_path}")
        return

    trash_dir = folder_path / DELETED_DIR_NAME
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

    image_files = []
    for file in os.listdir(folder_path):
        if file == DELETED_DIR_NAME:
            continue
        if file.lower().endswith(tuple(image_extensions)):
            image_files.append(folder_path / file)

    moved_count = 0
    processed_count = 0
    print(f"黑角数量阈值: >= {min_black_corners}")
    print(f"符合条件的图片将移至: {trash_dir}")

    for image_path in image_files:
        processed_count += 1
        print(f"正在处理 ({processed_count}/{len(image_files)}): {image_path.name}")

        black_corners_count = count_black_corners(image_path, threshold, roi_size)
        if black_corners_count is None:
            continue

        if black_corners_count >= min_black_corners:
            print(f"  检测到 {black_corners_count} 个黑角，移至删除目录: {image_path.name}")
            try:
                trash_dir.mkdir(exist_ok=True)
                dest = unique_dest_path(trash_dir, image_path)
                shutil.move(str(image_path), str(dest))
                moved_count += 1
                print(f"  已移动: {image_path.name} -> {dest}")
            except Exception as e:
                print(f"  移动失败: {e}")
        else:
            print(f"  黑角数量 {black_corners_count}，不符合删除条件: {image_path.name}")

    print(f"\n处理完成！总共处理了 {processed_count} 个文件，移动了 {moved_count} 个图片到 {trash_dir}。")


def main():
    folder_path = r"/home/gaoping/桌面/balloon20261204/20261204/images/"
    # 黑角数量达到该值即移走，取值 1~4
    min_black_corners = 2
    if folder_path:
        process_folder(
            folder_path,
            threshold=5,
            roi_size=10,
            min_black_corners=min_black_corners,
        )
    else:
        print("未输入有效路径")

if __name__ == "__main__":
    main()

