import os
import random
import shutil
from typing import List, Optional, Tuple

IMG_SUFFIXES = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
LABEL_SUFFIXES = ('.txt', '.xml')


def _list_images(img_dir: str) -> dict:
    img_files = {}
    for filename in os.listdir(img_dir):
        name, ext = os.path.splitext(filename)
        if ext.lower() in IMG_SUFFIXES:
            img_files[name] = os.path.join(img_dir, filename)
    return img_files


def get_file_pairs(img_dir: str, label_dir: Optional[str] = None) -> List[Tuple[str, Optional[str]]]:
    """获取文件对。label_dir 为 None/'' 时只划分图片，标签侧为 None。"""
    img_files = _list_images(img_dir)
    if not img_files:
        raise ValueError(f"图片文件夹无有效图片: {img_dir}")

    # 仅划分图片
    if label_dir is None or str(label_dir).strip() == '':
        paired_files = [(path, None) for path in img_files.values()]
        print(f"图片文件夹: {img_dir}，找到 {len(img_files)} 个图片文件")
        print("未指定标签目录，仅对图片进行划分")
        return paired_files

    label_files = {}
    for filename in os.listdir(label_dir):
        name, ext = os.path.splitext(filename)
        if ext.lower() in LABEL_SUFFIXES:
            label_files[name] = os.path.join(label_dir, filename)

    paired_files = []
    common_names = set(img_files.keys()) & set(label_files.keys())
    for name in common_names:
        paired_files.append((img_files[name], label_files[name]))

    if not paired_files:
        raise ValueError("未找到匹配的图片和标签文件，请检查文件命名是否一致")

    print(f"图片文件夹: {img_dir}，找到 {len(img_files)} 个图片文件")
    print(f"标签文件夹: {label_dir}，找到 {len(label_files)} 个标签文件")
    print(f"成功匹配到 {len(paired_files)} 个有效样本（图片+标签）")

    return paired_files


def get_label_dir_name(label_path: str) -> str:
    """根据标签文件类型返回保存目录名。"""
    _, ext = os.path.splitext(label_path)
    ext = ext.lower()

    if ext == '.xml':
        return 'xmls'
    if ext == '.txt':
        return 'labels'

    raise ValueError(f"不支持的标签文件类型: {label_path}")


def split_data(paired_files: List[Tuple[str, Optional[str]]],
               save_dir: str,
               train_ratio: float = 0.7,
               val_ratio: float = 0.2) -> None:
    """按比例划分数据并保存到对应目录；标签为 None/'' 时只复制图片。"""
    test_ratio = 1 - train_ratio - val_ratio
    if not (0 < train_ratio < 1 and -0.000000001 <= val_ratio < 1 and -0.000000001 <= test_ratio < 1):
        raise ValueError("比例设置错误，训练集比例需在0-1之间，三者总和需为1")

    random.shuffle(paired_files)
    total = len(paired_files)

    train_num = int(total * train_ratio)
    val_num = int(total * val_ratio)

    train_pairs = paired_files[:train_num]
    val_pairs = paired_files[train_num:train_num + val_num]
    test_pairs = paired_files[train_num + val_num:]

    data_splits = {
        'train': train_pairs,
        'val': val_pairs,
        'test': test_pairs
    }

    image_only = all(not label_path for _, label_path in paired_files)

    for split_name, pairs in data_splits.items():
        if not pairs:
            print(f"警告：{split_name}集无数据，可能是比例设置或数据量不足导致")
            continue

        img_save_dir = os.path.join(save_dir, split_name, 'images')
        os.makedirs(img_save_dir, exist_ok=True)

        label_dir_names = set()
        if not image_only:
            label_dir_names = {
                get_label_dir_name(label_path)
                for _, label_path in pairs
                if label_path
            }
            for label_dir_name in label_dir_names:
                os.makedirs(os.path.join(save_dir, split_name, label_dir_name), exist_ok=True)

        for img_path, label_path in pairs:
            shutil.copy(img_path, img_save_dir)
            if label_path:
                label_dir_name = get_label_dir_name(label_path)
                label_save_dir = os.path.join(save_dir, split_name, label_dir_name)
                shutil.copy(label_path, label_save_dir)

        if image_only:
            print(
                f"{split_name}集：{len(pairs)}个图片，已保存到 "
                f"{os.path.join(save_dir, split_name)}（仅 images）"
            )
        else:
            print(
                f"{split_name}集：{len(pairs)}个样本，已保存到 {os.path.join(save_dir, split_name)}，"
                f"标签目录: {', '.join(sorted(label_dir_names))}"
            )


def main():
    img_dir = fr"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/simulate_trainData/000/"
    # label_dir 设为 None 或 '' 时，只对图片划分
    label_dir = None
    save_dir = img_dir.replace(r'/000/', '')
    train_ratio = 0.75
    val_ratio = 0.25

    try:
        if label_dir is None or str(label_dir).strip() == '':
            print("未指定标签目录，正在收集图片文件...")
        else:
            print("正在匹配图片和标签文件...")
        paired_files = get_file_pairs(img_dir, label_dir)

        print("\n开始划分数据...")
        split_data(paired_files, save_dir, train_ratio, val_ratio)
        print("\n数据划分完成！")

    except Exception as e:
        print(f"执行出错：{str(e)}")


if __name__ == "__main__":
    main()
