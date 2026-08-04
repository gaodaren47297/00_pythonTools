import os
import random
import shutil
from typing import List, Tuple


def get_file_pairs(img_dir: str, label_dir: str) -> List[Tuple[str, str]]:
    """获取图片与标签的对应文件对（图片和标签在不同文件夹）"""
    # 定义支持的图片和标签后缀
    img_suffixes = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    label_suffixes = ('.txt', '.xml')

    # 收集图片文件（去后缀）
    img_files = {}
    for filename in os.listdir(img_dir):
        name, ext = os.path.splitext(filename)
        if ext.lower() in img_suffixes:
            img_files[name] = os.path.join(img_dir, filename)

    # 收集标签文件（去后缀）
    label_files = {}
    for filename in os.listdir(label_dir):
        name, ext = os.path.splitext(filename)
        if ext.lower() in label_suffixes:
            label_files[name] = os.path.join(label_dir, filename)

    # 匹配图片和标签，只保留两者都存在的文件对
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


def split_data(paired_files: List[Tuple[str, str]],
               save_dir: str,
               train_ratio: float = 0.7,
               val_ratio: float = 0.2) -> None:
    """按比例划分数据并保存到对应目录"""
    # 验证比例合法性
    test_ratio = 1 - train_ratio - val_ratio
    if not (0 < train_ratio < 1 and -0.000000001 <= val_ratio < 1 and -0.000000001 <= test_ratio < 1):
        raise ValueError("比例设置错误，训练集比例需在0-1之间，三者总和需为1")

    # 随机打乱文件对
    random.shuffle(paired_files)
    total = len(paired_files)

    # 计算各集数量
    train_num = int(total * train_ratio)
    val_num = int(total * val_ratio)
    # 测试集数量 = 总数 - 训练集 - 验证集（避免浮点数计算误差）

    # 划分数据集
    train_pairs = paired_files[:train_num]
    val_pairs = paired_files[train_num:train_num + val_num]
    test_pairs = paired_files[train_num + val_num:]

    # 定义数据集名称与对应文件对
    data_splits = {
        'train': train_pairs,
        'val': val_pairs,
        'test': test_pairs
    }

    # 创建保存目录（图片和标签分开存放）
    for split_name, pairs in data_splits.items():
        if not pairs:
            print(f"警告：{split_name}集无数据，可能是比例设置或数据量不足导致")
            continue

        # 创建子目录（如save_dir/train/images, save_dir/train/labels）
        img_save_dir = os.path.join(save_dir, split_name, 'images')

        label_save_dir = os.path.join(save_dir, split_name, 'xmls')
        os.makedirs(img_save_dir, exist_ok=True)
        os.makedirs(label_save_dir, exist_ok=True)

        # 复制文件到对应目录
        for img_path, label_path in pairs:
            shutil.copy(img_path, img_save_dir)
            shutil.copy(label_path, label_save_dir)


        # 打印划分结果
        print(f"{split_name}集：{len(pairs)}个样本，已保存到 {os.path.join(save_dir, split_name)}")


def main():
    # -------------------------- 请在这里修改参数 --------------------------

    img_dir = fr"C:\Users\13777\Desktop\2472_shootTarget\OSU_Color_Thermal_Databas\images"  # 存放图片的文件夹路径
    label_dir = img_dir.replace('images', 'xmls')  # 存放标签的文件夹路径
    save_dir = img_dir.replace(r'\images', '')  # 划分后数据的保存路径
    train_ratio = 0.75  # 训练集比例
    val_ratio = 0.25  # 验证集比例（测试集比例自动为:1-0.7-0.2=0.1）
    # ----------------------------------------------------------------------

    try:
        # 1. 获取图片与标签的匹配对
        print("正在匹配图片和标签文件...")
        paired_files = get_file_pairs(img_dir, label_dir)

        # 2. 按比例划分数据
        print("\n开始划分数据...")
        split_data(paired_files, save_dir, train_ratio, val_ratio)
        print("\n数据划分完成！")

    except Exception as e:
        print(f"执行出错：{str(e)}")


if __name__ == "__main__":
    main()
