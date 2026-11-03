import os
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


def infer_split_from_path(file_path):
    """
    根据文件路径推断属于 train/val/test 哪个子集。
    若路径中不包含这些关键字，返回 None。
    """
    parts = [p.lower() for p in Path(file_path).parts]
    if 'train' in parts:
        return 'train'
    if 'val' in parts or 'valid' in parts:
        return 'val'
    if 'test' in parts:
        return 'test'
    return None


def _normalize_target_class_ids(target_class_id):
    """
    将类别配置归一化为 id 字符串集合。
    None、''、空列表/元组表示全部类别，返回 None。
    """
    if target_class_id is None or (isinstance(target_class_id, str) and target_class_id.strip() == ''):
        return None
    if isinstance(target_class_id, (list, tuple)):
        class_ids = {str(c).strip() for c in target_class_id if str(c).strip() != ''}
        return class_ids or None
    return {str(target_class_id).strip()}


def _normalize_min_short_side(min_short_side):
    """
    将短边下限归一化为像素阈值。
    None、''、0 及小于等于 0 的值表示不过滤，返回 None。
    """
    if min_short_side is None or (isinstance(min_short_side, str) and min_short_side.strip() == ''):
        return None
    value = float(min_short_side)
    if value <= 0:
        return None
    return value


def analyze_yolo_box_short_sides_with_long_edge(
    dataset_dir, target_long_edge, target_splits=None, target_class_id=None, min_short_side=None
):
    """
    递归读取数据集目录下的 YOLO txt 标签，根据对应的图片分辨率，
    将图片等比例缩放至指定长边，并统计缩放后 box 短边的分布。
    可以按 train/val/test 子集、指定类别，以及短边下限筛选后统计。
    
    :param dataset_dir: 数据集根目录路径
    :param target_long_edge: 缩放后的目标长边像素 (例如 1280 或 1920)
    :param target_splits: 指定统计的数据子集，可为 None/'train'/'val'/'test' 或其列表
    :param target_class_id: 指定统计的类别 id。None 或 '' 表示全部类别；
                            也可为单个 id，或列表/元组指定多个 id（如 0、'0'、[0, 2]）
    :param min_short_side: 缩放后短边下限（像素）。None 或 0 表示不过滤；
                           例如 5 时忽略短边小于 5 的框
    """
    short_sides = []
    
    # 常见的图片后缀，用于在标签文件旁边找对应的图片
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    
    # 递归搜索所有的 .txt 文件
    txt_files = list(Path(dataset_dir).rglob('*.txt'))
    
    if target_splits is None:
        target_splits_set = None
    elif isinstance(target_splits, str):
        target_splits_set = {target_splits.lower()}
    else:
        target_splits_set = {s.lower() for s in target_splits}

    target_class_id_set = _normalize_target_class_ids(target_class_id)
    min_short_side_value = _normalize_min_short_side(min_short_side)

    print(f"正在扫描目录: {dataset_dir}")
    if target_splits_set:
        print(f"仅统计子集: {sorted(target_splits_set)}")
    else:
        print("统计模式: 全量整体统计（不区分 train/val/test）")
    if target_class_id_set is None:
        print("统计类别: 全部类别")
    else:
        sorted_class_ids = sorted(target_class_id_set, key=lambda x: int(x) if x.isdigit() else x)
        print(f"仅统计类别 id: {sorted_class_ids}")
    if min_short_side_value is None:
        print("短边过滤: 不过滤（统计全部有效 Box）")
    else:
        print(f"短边过滤: 忽略短边 < {min_short_side_value:g} 像素的 Box")
    print(f"共找到 {len(txt_files)} 个 .txt 文件，开始解析与匹配图片...\n")
    
    matched_files_count = 0
    missing_image_count = 0
    skipped_by_split_count = 0
    skipped_by_class_count = 0
    skipped_by_short_side_count = 0
    
    for txt_file in txt_files:
        if txt_file.name in ['classes.txt', 'notes.txt', 'readme.txt']:
            continue

        if target_splits_set is not None:
            split = infer_split_from_path(txt_file)
            if split is None or split not in target_splits_set:
                skipped_by_split_count += 1
                continue
            
        # 寻找对应的图片文件
        img_path = None
        for ext in img_extensions:
            # 假设图片和txt在同一个文件夹，或者将后缀直接替换
            potential_img_path = txt_file.with_suffix(ext)
            if potential_img_path.exists():
                img_path = potential_img_path
                break
                
        # 如果图片不在同一目录下（例如 images/ 和 labels/ 分开存放）
        # 尝试将路径中的 'labels' 替换为 'images' 寻找
        if img_path is None:
            for ext in img_extensions:
                potential_img_path_str = str(txt_file.with_suffix(ext)).replace(os.sep + 'labels' + os.sep, os.sep + 'images' + os.sep)
                if Path(potential_img_path_str).exists():
                    img_path = Path(potential_img_path_str)
                    break

        if img_path is None:
            missing_image_count += 1
            continue
            
        matched_files_count += 1
        
        # 获取原始图像尺寸
        try:
            with Image.open(img_path) as img:
                orig_width, orig_height = img.size
        except Exception as e:
            print(f"无法读取图片 {img_path}: {e}")
            continue
            
        # 计算缩放比例 (基于指定的长边)
        orig_long_edge = max(orig_width, orig_height)
        scale_ratio = target_long_edge / orig_long_edge if orig_long_edge > 0 else 1.0
        
        # 计算缩放后的图像宽高
        scaled_width = orig_width * scale_ratio
        scaled_height = orig_height * scale_ratio
            
        with open(txt_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split()
            # YOLO 格式至少包含 5 个元素: class_id x_center y_center width height
            if len(parts) >= 5:
                class_id = parts[0].strip()
                if target_class_id_set is not None and class_id not in target_class_id_set:
                    skipped_by_class_count += 1
                    continue
                try:
                    w_norm = float(parts[3])
                    h_norm = float(parts[4])
                    
                    # 归一化尺寸 * 缩放后的图像尺寸 = 缩放后的绝对像素尺寸
                    w_pixel = w_norm * scaled_width
                    h_pixel = h_norm * scaled_height
                    
                    # 获取短边尺寸
                    short_side = min(w_pixel, h_pixel)

                    if min_short_side_value is not None and short_side < min_short_side_value:
                        skipped_by_short_side_count += 1
                        continue
                    
                    if short_side > 0:
                        short_sides.append(short_side)
                except ValueError:
                    pass
                    
    print(f"成功匹配图片的标签数: {matched_files_count}")
    if target_splits_set is not None:
        print(f"按子集筛选跳过的标签数: {skipped_by_split_count}")
    if target_class_id_set is not None:
        print(f"按类别筛选跳过的 Box 数: {skipped_by_class_count}")
    if min_short_side_value is not None:
        print(f"按短边过滤跳过的 Box 数: {skipped_by_short_side_count}")
    if missing_image_count > 0:
        print(f"⚠️ 警告: 有 {missing_image_count} 个 txt 文件没有找到对应的图片！")
                    
    if not short_sides:
        print("未找到有效的 YOLO bounding boxes 数据！")
        return
        
    # 转换为 numpy 数组方便统计
    short_sides = np.array(short_sides)
    
    # 打印基础统计信息
    total_boxes = len(short_sides)
    if target_class_id_set is None:
        class_desc = "全部类别"
    else:
        class_desc = ",".join(sorted(target_class_id_set, key=lambda x: int(x) if x.isdigit() else x))

    print("="*40)
    print("📊 Box 短边分布统计信息 (等比例缩放)")
    if min_short_side_value is None:
        short_side_desc = "不过滤"
    else:
        short_side_desc = f">= {min_short_side_value:g} 像素"

    print(f"目标长边分辨率: {target_long_edge} 像素")
    print(f"统计类别: {class_desc}")
    print(f"短边范围: {short_side_desc}")
    print("="*40)
    print(f"检测到的有效 Box 总数: {total_boxes}")
    print(f"最小值 (Min):      {np.min(short_sides):.2f} 像素")
    print(f"最大值 (Max):      {np.max(short_sides):.2f} 像素")
    print(f"平均值 (Mean):     {np.mean(short_sides):.2f} 像素")
    print(f"中位数 (Median):   {np.median(short_sides):.2f} 像素")
    print("-" * 40)
    print(f"10% 分位数:        {np.percentile(short_sides, 10):.2f} 像素 (10%的框短边小于此值)")
    print(f"25% 分位数:        {np.percentile(short_sides, 25):.2f} 像素")
    print(f"75% 分位数:        {np.percentile(short_sides, 75):.2f} 像素")
    print(f"90% 分位数:        {np.percentile(short_sides, 90):.2f} 像素")
    
    # -----------------------------------------------------------------
    # 新增需求：统计 < 20 像素的框，按 5 像素步长分区
    # -----------------------------------------------------------------
    print("\n"+"="*40)
    print("🔍 极小目标  细粒度统计")
    print("-" * 40)
    
    bins_small = [0, 5, 8, 10, 12,15, 20]
    small_boxes = short_sides[short_sides < 20]
    small_total = len(small_boxes)
    
    if small_total == 0:
        print("🎉 没有检测到短边小于 20 像素的框。")
    else:
        print(f"短边 < 20 像素的总数: {small_total} 个 (占总体 {small_total/total_boxes*100:.2f}%)")
        print("区间分布详情:")
        
        counts, _ = np.histogram(small_boxes, bins=bins_small)
        for i in range(len(counts)):
            interval_str = f"({bins_small[i]:>2}, {bins_small[i+1]:>2}] 像素:"
            count = counts[i]
            pct_total = (count / total_boxes) * 100 
            pct_small = (count / small_total) * 100 if small_total > 0 else 0
            print(f"  {interval_str} {count:>6} 个 | 占全体: {pct_total:>5.2f}% | 占极小目标: {pct_small:>5.2f}%")

        # 供后续统一绘图使用（同一窗口）
        counts_small = counts
        bin_centers_small = 0.5 * (np.array(bins_small[:-1]) + np.array(bins_small[1:]))
        bar_widths_small = [(bins_small[i + 1] - bins_small[i]) * 0.8 for i in range(len(bins_small) - 1)]
            
    print("="*40)
    
    # -----------------------------------------------------------------
    # 新增需求：统计 >= 20 像素的框，按 10 像素步长分区
    # -----------------------------------------------------------------
    print("\n" + "="*40)
    print("📐 中大目标 (>= 20 像素) 按 10 像素步长统计")
    print("-" * 40)

    large_boxes = short_sides[short_sides >= 20]
    large_total = len(large_boxes)

    if large_total == 0:
        print("🎉 没有检测到短边 >= 20 像素的框。")
    else:
        # 动态生成 bins：从 20 开始，步长 10，到最大值向上取整
        max_val = float(np.max(large_boxes))
        upper = int(np.ceil(max_val / 10.0) * 10)
        bins_large = list(range(20, upper + 10, 30))
        if len(bins_large) < 2:
            bins_large = [20, upper + 10]

        print(f"短边 >= 20 像素的总数: {large_total} 个 (占总体 {large_total/total_boxes*100:.2f}%)")
        print("区间分布详情:")

        counts_large, _ = np.histogram(large_boxes, bins=bins_large)
        for i in range(len(counts_large)):
            interval_str = f"[{bins_large[i]:>3}, {bins_large[i+1]:>3}) 像素:"
            count = int(counts_large[i])
            pct_total = (count / total_boxes) * 100
            pct_large = (count / large_total) * 100 if large_total > 0 else 0
            print(f"  {interval_str} {count:>6} 个 | 占全体: {pct_total:>5.2f}% | 占中大目标: {pct_large:>5.2f}%")

        # 供后续统一绘图使用（同一窗口）
        bin_centers_large = 0.5 * (np.array(bins_large[:-1]) + np.array(bins_large[1:]))
        bar_width_large = 8.0  # 条形宽度（像素），略小于步长留间隙

    print("="*40)
    
    # 将 <20 与 >=20 的统计结果合并为一张图（替代原第三张图）
    merged_bins = bins_small.copy()
    merged_counts = []
    if small_total > 0:
        merged_counts.extend(list(counts_small))
    else:
        merged_counts.extend([0] * (len(bins_small) - 1))

    if large_total > 0:
        # 去掉重复边界 20，拼接 >=20 的 bins
        merged_bins.extend(bins_large[1:])
        merged_counts.extend(list(counts_large))

    merged_bins = np.array(merged_bins, dtype=float)
    merged_counts = np.array(merged_counts, dtype=float)
    merged_centers = 0.5 * (merged_bins[:-1] + merged_bins[1:])
    merged_widths = (merged_bins[1:] - merged_bins[:-1]) * 0.85

    fig, ax = plt.subplots(figsize=(13, 7))
    colors = ['#C44E52' if c < 20 else '#55A868' for c in merged_centers]
    bars = ax.bar(
        merged_centers,
        merged_counts,
        width=merged_widths,
        color=colors,
        edgecolor='black',
        alpha=0.85
    )

    for x, c in zip(merged_centers, merged_counts):
        if c > 0:
            ax.text(x, c, str(int(c)), ha='center', va='bottom', fontsize=8, rotation=0)

    ymax = merged_counts.max() if len(merged_counts) else 0
    ax.set_ylim(0, ymax * 1.15 if ymax > 0 else 1)
    median_val = np.median(short_sides)
    ax.axvline(median_val, color='red', linestyle='dashed', linewidth=2, label=f'Median: {median_val:.1f}')
    ax.axvline(20, color='orange', linestyle='dotted', linewidth=2, label='Split: 20px')

    ax.set_title(
        f"Merged Distribution of Box Short Sides (Scaled Long Edge: {target_long_edge}px, Class: {class_desc}, Short Side: {short_side_desc})",
        fontsize=14
    )
    ax.set_xlabel("Short Side Length (pixels)")
    ax.set_ylabel("Frequency (Number of Boxes)")
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # 刻度以所有边界显示，便于看每个分箱
    ax.set_xticks(merged_bins)
    ax.set_xticklabels([f"{int(b)}" if float(b).is_integer() else f"{b}" for b in merged_bins],
                       rotation=45, ha='right', fontsize=9)

    ax.legend()
    plt.tight_layout()
    plt.show()

def main():
    # ⚠️ 配置你的参数
    DATASET_DIR = fr"/home/gp/0workspace/01project/CSY2472/project_person_target_balloon/datasets_ok20260403/balloon_OK"  # 2472rgb
    DATASET_DIR = fr"/home/gp/0workspace/01project/CSY2472/project_IR_shootingTargt/datasets_IR/20260727IRok_merged"  # 2472IR
    DATASET_DIR = fr"/home/gp/0workspace/01project/CSY2681(2526二期)/project-balloon/datasets_balloon/balloon_OKC_merged"  # 2526RGB
    DATASET_DIR=fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project_fire_smoke/datasets_fire_smoke_mergeBoxV2/D-Fire_FASSD-CV_merged/'
    DATASET_DIR=fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project-singleShip/dataset_RGBship20260607/RGBship_parts20260424_merged/'
    TARGET_LONG_EDGE = 960  # 将每张图片的长边等比例缩放至该像素大小
    TARGET_SPLITS =  None   # None=全量；或 'train'/'val'/'test'；或 ['train', 'val']
    TARGET_CLASS_ID = None  # None 或 '' = 全部类别；单个 id 如 0；或多个 id 如 [0, 2]、(1, 3)
    MIN_SHORT_SIDE = 0  # None 或 0 = 不过滤；如 5 则忽略缩放后短边 < 5 像素的框

    analyze_yolo_box_short_sides_with_long_edge(
        DATASET_DIR, TARGET_LONG_EDGE, TARGET_SPLITS, TARGET_CLASS_ID, MIN_SHORT_SIDE
    )

if __name__ == '__main__':
    main()