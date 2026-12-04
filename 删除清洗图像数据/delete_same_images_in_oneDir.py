import os
import shutil
from PIL import Image
import argparse
from tqdm import tqdm
import cv2
import numpy as np


DELETED_DIR_NAME = "_deleted_duplicates"


try:
    RESAMPLE_FILTER = Image.Resampling.LANCZOS
except AttributeError:
    try:
        RESAMPLE_FILTER = Image.ANTIALIAS  # type: ignore[attr-defined]
    except AttributeError:
        RESAMPLE_FILTER = 1


def calculate_image_hash(image_path):
    """
    计算图像的哈希值，用于比较图像内容是否相同
    这里使用感知哈希算法（dhash）进行快速比较
    """
    try:
        with Image.open(image_path) as img:
            # 转换为灰度图并调整大小，然后计算哈希
            img = img.convert('L').resize((9, 8), RESAMPLE_FILTER)
            pixels = img.getdata()

            # 计算差异哈希
            difference = []
            for row in range(8):
                for col in range(8):
                    left_pixel = row * 8 + col
                    right_pixel = left_pixel + 1
                    difference.append(pixels[left_pixel] > pixels[right_pixel])

            # 将差异转换为哈希值
            decimal_value = 0
            for index, value in enumerate(difference):
                if value:
                    decimal_value += 2 ** index

            return decimal_value
    except Exception as e:
        print(f"处理图像 {image_path} 时出错: {e}")
        return None


def calculate_hash_distance(hash1, hash2):
    """计算两个dhash值之间的汉明距离。"""
    return (hash1 ^ hash2).bit_count()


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


def collect_image_files(input_dir, extensions):
    """收集目录下所有匹配扩展名的图像文件路径（跳过删除目录）。"""
    image_files = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if d != DELETED_DIR_NAME]
        for file in files:
            if os.path.splitext(file)[1].lower() in extensions:
                image_files.append(os.path.join(root, file))
    return image_files


def unique_dest_path(trash_dir, file_path):
    """生成目标路径；若重名则追加序号。"""
    dest = os.path.join(trash_dir, os.path.basename(file_path))
    if not os.path.exists(dest):
        return dest
    name, ext = os.path.splitext(os.path.basename(file_path))
    i = 1
    while True:
        dest = os.path.join(trash_dir, f"{name}_{i}{ext}")
        if not os.path.exists(dest):
            return dest
        i += 1


def find_duplicate_images(input_dir, extensions=None, similarity_threshold=0):
    """
    查找文件夹中的重复图像
    similarity_threshold: 哈希汉明距离阈值，0表示只匹配完全一致的图像
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']

    similarity_threshold = max(0, int(similarity_threshold))

    # 转换扩展名为小写以便匹配
    extensions = [ext.lower() for ext in extensions]

    print("正在收集图像文件列表...")
    image_files = collect_image_files(input_dir, extensions)
    total = len(image_files)
    print(f"共找到 {total} 张图像，开始计算哈希并比对...")

    # 存储已识别的图像组，每组结构: {'hash': int, 'hist': ndarray, 'paths': [str, ...]}
    duplicate_groups = []

    for file_path in tqdm(image_files, desc="扫描图像", unit="张"):
        image_hash = calculate_image_hash(file_path)

        if image_hash is None:
            continue

        matched_group = None
        file_hist = None # 延迟计算直方图
        
        for group in duplicate_groups:
            if calculate_hash_distance(image_hash, group['hash']) <= similarity_threshold:
                # 哈希相似，进行颜色直方图二次核验
                if file_hist is None:
                    file_hist = get_grid_histogram(file_path)
                
                if is_similar_grid_hist(file_hist, group['hist']):
                    matched_group = group
                    break

        if matched_group is None:
            if file_hist is None:
                file_hist = get_grid_histogram(file_path)
            duplicate_groups.append({'hash': image_hash, 'hist': file_hist, 'paths': [file_path]})
        else:
            matched_group['paths'].append(file_path)

    # 找出重复的图像组
    return [group['paths'] for group in duplicate_groups if len(group['paths']) > 1]


def delete_duplicate_images(input_dir, extensions=None, dry_run=False, similarity_threshold=0):
    """
    将重复图像移到 _deleted_duplicates，只保留每组的第一张
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']

    trash_dir = os.path.join(input_dir, DELETED_DIR_NAME)

    print(f"正在扫描文件夹: {input_dir}")
    print(f"相似度控制因子（dhash汉明距离阈值）: {similarity_threshold}")
    print(f"重复图像将移至: {trash_dir}")

    duplicate_groups = find_duplicate_images(input_dir, extensions, similarity_threshold)

    if not duplicate_groups:
        print("未发现重复图像。")
        return 0

    deleted_count = 0
    to_delete = [path for group in duplicate_groups for path in group[1:]]

    print(f"发现 {len(duplicate_groups)} 组重复图像，待{'预计移动' if dry_run else '移动'} {len(to_delete)} 张:")

    for group_idx, group in enumerate(duplicate_groups):
        print(f"\n第 {group_idx + 1}/{len(duplicate_groups)} 组重复图像:")
        for idx, file_path in enumerate(group):
            size = os.path.getsize(file_path)
            print(f"  {'保留' if idx == 0 else '移至删除目录'}: {file_path} ({size} 字节)")

    if not dry_run:
        os.makedirs(trash_dir, exist_ok=True)

    action_desc = "预览移动" if dry_run else "移动重复图"
    for file_path in tqdm(to_delete, desc=action_desc, unit="张"):
        if not dry_run:
            try:
                dest = unique_dest_path(trash_dir, file_path)
                shutil.move(file_path, dest)
            except OSError as e:
                tqdm.write(f"移动失败 {file_path}: {e}")
                continue
        deleted_count += 1

    print(f"\n总共{'预计移动' if dry_run else '已移动'} {deleted_count} 张重复图像到 {trash_dir}")
    return deleted_count





'''
python 删除清洗图像数据\delete_same_images_in_oneDir.py
'''

def main():
    input_dir=rf'/home/gaoping/桌面/新建文件夹/20261204/balloon_scorpion-sphinx-b1ad2029/images/'
    similarity_threshold=0

    parser = argparse.ArgumentParser(description='将同一文件夹中的重复图像移到 _deleted_duplicates，只保留一张')
    parser.add_argument('--input_dir', default=input_dir, help='要处理的文件夹路径')
    parser.add_argument('--dry-run', action='store_true', help='预览模式，不实际移动文件')
    parser.add_argument('--similarity-threshold', type=int, default=similarity_threshold,
                        help='相似度控制因子（dhash汉明距离阈值,不同的位数 = 汉明距离，0表示只删除完全相同图片，1~3：适合找“几乎同图”的近重复'
                             ',4~8：开始比较宽松，可能把构图相近的图也归到一起，>8：通常就比较容易误判了）')
    parser.add_argument('--extensions', nargs='+', default=['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'],
                       help='要检查的图像文件扩展名 (默认: .jpg .jpeg .png .bmp .tiff .gif)')

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"错误: 路径 '{args.input_dir}' 不存在或不是文件"
              f"夹")
        return

    print(f"开始处理文件夹: {args.input_dir}")

    if args.dry_run:
        print("预览模式: 不会实际移动任何文件")

    delete_duplicate_images(args.input_dir, args.extensions, args.dry_run, args.similarity_threshold)


if __name__ == "__main__":
    main()
