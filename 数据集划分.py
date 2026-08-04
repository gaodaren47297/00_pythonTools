import os
import random
import shutil
from pathlib import Path
import argparse

from tqdm import tqdm


def split_dataset(
        images_dir,
        labels_dir=None,
        output_dir="./split_data",
        ratios=(0.7, 0.2, 0.1),
        seed=42
):
    """
    随机划分数据集为训练集、验证集、测试集，并复制对应的标签文件

    Args:
        images_dir (str): 图像文件夹路径
        labels_dir (str, optional): 标签文件夹路径。如果为None，则只划分图像
        output_dir (str): 输出目录路径
        ratios (tuple): 划分比例 (train_ratio, val_ratio, test_ratio)
        seed (int): 随机种子
    """
    # 设置随机种子
    random.seed(seed)

    # 创建输出目录
    output_path = Path(output_dir)
    train_img_dir = output_path / "train" / "images"
    val_img_dir = output_path / "val" / "images"
    test_img_dir = output_path / "test" / "images"

    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir.mkdir(parents=True, exist_ok=True)

    # 如果有标签目录，创建对应的标签文件夹
    if labels_dir:
        train_label_dir = output_path / "train" / "labels"
        val_label_dir = output_path / "val" / "labels"
        test_label_dir = output_path / "test" / "labels"

        train_label_dir.mkdir(parents=True, exist_ok=True)
        val_label_dir.mkdir(parents=True, exist_ok=True)
        test_label_dir.mkdir(parents=True, exist_ok=True)

    # 获取所有图像文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [
        f for f in Path(images_dir).iterdir()
        if f.suffix.lower() in image_extensions
    ]

    # 随机打乱文件列表
    random.shuffle(image_files)

    # 计算各集合的数量
    total = len(image_files)
    train_count = int(total * ratios[0])
    val_count = int(total * ratios[1])
    test_count = total - train_count - val_count

    print(f"数据集统计:")
    print(f"总样本数: {total}")
    print(f"训练集: {train_count} ({ratios[0] * 100:.1f}%)")
    print(f"验证集: {val_count} ({ratios[1] * 100:.1f}%)")
    print(f"测试集: {test_count} ({ratios[2] * 100:.1f}%)")

    # 划分数据集
    splits = {
        'train': image_files[:train_count],
        'val': image_files[train_count:train_count + val_count],
        'test': image_files[train_count + val_count:]
    }

    # 复制文件
    for split_name, files in splits.items():
        print(f"\n处理 {split_name} 集...")

        for img_file in tqdm(files):
            # 复制图像文件
            img_dest = output_path / split_name / "images" / img_file.name
            shutil.copy2(img_file, img_dest)

            # 如果有标签目录，复制对应的标签文件
            if labels_dir:
                # 尝试查找对应的标签文件（支持多种格式）
                label_path = None
                label_name = img_file.stem

                # 尝试查找XML格式标签
                xml_label = Path(labels_dir) / f"{label_name}.xml"
                if xml_label.exists():
                    label_path = xml_label

                # 尝试查找TXT格式标签
                txt_label = Path(labels_dir) / f"{label_name}.txt"
                if not label_path and txt_label.exists():
                    label_path = txt_label

                # 如果找到标签文件，复制它
                if label_path:
                    label_dest = output_path / split_name / "labels" / label_path.name
                    shutil.copy2(label_path, label_dest)
                else:
                    print(f"警告: 未找到 {img_file.name} 的标签文件")

    # 生成划分的文件列表
    generate_file_lists(output_path, splits)

    print(f"\n数据集划分完成！输出目录: {output_path}")


def generate_file_lists(output_path, splits):
    """生成包含文件路径的文本文件"""
    for split_name in splits.keys():
        list_file = output_path / f"{split_name}_list.txt"
        with open(list_file, 'w', encoding='utf-8') as f:
            split_path = output_path / split_name / "images"
            for img_file in split_path.iterdir():
                if img_file.is_file():
                    f.write(f"{img_file}\n")


def main():
    parser = argparse.ArgumentParser(description="数据集划分工具")
    parser.add_argument("--images", "-i", required=True, help="图像文件夹路径")
    parser.add_argument("--labels", "-l", help="标签文件夹路径（可选）")
    parser.add_argument("--output", "-o", default="./split_data", help="输出目录")
    parser.add_argument("--ratios", "-r", nargs=3, type=float,
                        default=[0.7, 0.2, 0.1], help="划分比例: 训练 验证 测试")
    parser.add_argument("--seed", "-s", type=int, default=42, help="随机种子")

    args = parser.parse_args()

    # 检查比例总和是否为1
    if abs(sum(args.ratios) - 1.0) > 0.001:
        print("错误: 划分比例之和必须为1")
        return

    split_dataset(
        images_dir=args.images,
        labels_dir=args.labels,
        output_dir=args.output,
        ratios=args.ratios,
        seed=args.seed
    )


if __name__ == "__main__":
    # 示例用法
    # 1. 命令行方式:
    # python split_dataset.py --images ./images --labels ./labels --output ./dataset --ratios 0.8 0.1 0.1

    # 2. 直接调用函数:
    split_dataset(
        images_dir=r"C:\Users\Administrator\Desktop\0821\project_person_target\datasets\target\images",
        labels_dir=r"C:\Users\Administrator\Desktop\0821\project_person_target\datasets\target\xmls",  # 如果不提供则只划分图像
        output_dir=r"C:\Users\Administrator\Desktop\0821\project_person_target\datasets\target\out",
        ratios=(0.7, 0.2, 0.1),
        seed=42
    )