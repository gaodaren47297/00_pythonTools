import os
import cv2
import numpy as np
from pathlib import Path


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


def has_black_corners(image_path, threshold=10, roi_size=15):
    """
    检查图像四个角落是否有黑色区域
    :param image_path: 图像路径
    :param threshold: 黑色判断阈值
    :return: 四个角落是否都是黑色
    """
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"无法读取图像: {image_path}")
        return False

    # 检查四个角落
    corners = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
    black_corners_count = 0

    for corner in corners:
        if is_corner_black(image, corner,roi_size=roi_size, threshold=threshold,):
            black_corners_count += 1

    # 如果四个角落都是黑色，则返回True
    return black_corners_count == 4

#删除四个角度有一定大小尺寸的黑色图片
def process_folder(folder_path, threshold=30,roi_size=15):
    """
    处理文件夹中的所有图片
    :param folder_path: 文件夹路径
    :param threshold: 黑色判断阈值
    """
    folder_path = Path(folder_path)

    if not folder_path.exists():
        print(f"文件夹不存在: {folder_path}")
        return

    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

    # 获取所有图片文件
    image_files = []
    # for ext in image_extensions:
        # image_files.extend(folder_path.glob(f'*{ext}'))
        # image_files.extend(folder_path.glob(f'*{ext.upper()}'))

    for file in os.listdir(folder_path):
        if file.lower().endswith(tuple(image_extensions)):
            image_files.append(folder_path / file)

    deleted_count = 0
    processed_count = 0

    for image_path in image_files:
        processed_count += 1
        print(f"正在处理 ({processed_count}/{len(image_files)}): {image_path.name}")

        if has_black_corners(image_path, threshold,roi_size):
            print(f"  检测到四个角落均为黑色，删除: {image_path.name}")
            try:
                image_path.unlink()  # 删除文件
                deleted_count += 1
                print(f"  已删除: {image_path.name}")
            except Exception as e:
                print(f"  删除失败: {e}")
        else:
            print(f"  角落不符合删除条件: {image_path.name}")

    print(f"\n处理完成！总共处理了 {processed_count} 个文件，删除了 {deleted_count} 个图片。")



def main():
    folder_path = r"/home/gaoping/0workspace/01project/CSY2472/project_person_target_balloon/datasets_ok20260819/balloon_OKC/val/images/"
    if folder_path:
        #删除做了旋转、四角有一定黑色区域的图片
        process_folder(folder_path,threshold=30,roi_size=10)
    else:
        print("未输入有效路径")

if __name__ == "__main__":
    main()

