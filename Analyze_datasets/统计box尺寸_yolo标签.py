import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2


def get_image_dimensions(image_folder):
    """
    从图像文件夹获取所有图像的尺寸信息
    """
    dimensions_dict = {}
    supported_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']

    for ext in supported_extensions:
        image_files = glob.glob(os.path.join(image_folder, f"*{ext}"))
        image_files.extend(glob.glob(os.path.join(image_folder, f"*{ext.upper()}")))

        for image_path in image_files:
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                    filename = os.path.splitext(os.path.basename(image_path))[0]
                    dimensions_dict[filename] = (width, height)
            except Exception as e:
                try:
                    img = cv2.imread(image_path)
                    if img is not None:
                        height, width = img.shape[:2]
                        filename = os.path.splitext(os.path.basename(image_path))[0]
                        dimensions_dict[filename] = (width, height)
                    else:
                        print(f"无法读取图像: {image_path}")
                except Exception as e2:
                    print(f"错误读取图像 {image_path}: {e2}")

    print(f"成功获取 {len(dimensions_dict)} 张图像的尺寸信息")
    return dimensions_dict


def parse_yolo_label_file(file_path, dimensions_dict):
    """
    解析YOLO格式的标签文件
    """
    boxes = []
    try:
        filename = os.path.splitext(os.path.basename(file_path))[0]

        if filename not in dimensions_dict:
            print(f"警告: 未找到 {filename} 对应的图像尺寸信息，使用默认尺寸640x480")
            img_width, img_height = 640, 480
        else:
            img_width, img_height = dimensions_dict[filename]

        with open(file_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    x_center = float(parts[1]) * img_width
                    y_center = float(parts[2]) * img_height
                    width = float(parts[3]) * img_width
                    height = float(parts[4]) * img_height
                    boxes.append([x_center, y_center, width, height])
    except Exception as e:
        print(f"错误读取文件 {file_path}: {e}")
    return boxes


def calculate_box_stats(boxes):
    """
    计算边界框的统计信息
    """
    widths = []
    heights = []
    long_sides = []
    short_sides = []
    areas = []
    aspect_ratios = []

    for box in boxes:
        w, h = box[2], box[3]
        widths.append(w)
        heights.append(h)
        long_sides.append(max(w, h))
        short_sides.append(min(w, h))
        areas.append(w * h)
        if h > 0:
            aspect_ratios.append(w / h)

    stats = {
        'widths': np.array(widths),
        'heights': np.array(heights),
        'long_sides': np.array(long_sides),
        'short_sides': np.array(short_sides),
        'areas': np.array(areas),
        'aspect_ratios': np.array(aspect_ratios),
        'total_boxes': len(boxes)
    }

    return stats


def print_interval_statistics(data, data_name, interval, unit="pixels"):
    """
    打印区间统计信息，包含每个区间的标签、数量和占比
    """
    if len(data) == 0:
        print(f"  {data_name}: 无数据")
        return

    # 计算直方图
    max_val = np.ceil(data.max() / interval) * interval
    bins = np.arange(0, max_val + interval, interval)
    hist, bin_edges = np.histogram(data, bins=bins)

    total = len(data)

    print(f"\n{data_name} 区间分布 ({unit}):")
    print("-" * 60)
    print(f"{'区间':<20} {'数量':<10} {'占比':<10} {'累计占比':<10}")
    print("-" * 60)

    cumulative_percent = 0
    for i in range(len(hist)):
        lower_bound = bin_edges[i]
        upper_bound = bin_edges[i + 1]
        count = hist[i]
        percent = count / total * 100
        cumulative_percent += percent

        # 创建区间标签
        if i == len(hist) - 1 and upper_bound > data.max():
            interval_label = f"[{lower_bound:.1f}, {upper_bound:.1f})"
        else:
            interval_label = f"[{lower_bound:.1f}, {upper_bound:.1f})"

        print(f"{interval_label:<20} {count:<10} {percent:.1f}%{'':<5} {cumulative_percent:.1f}%")

    # 打印统计摘要
    print("-" * 60)
    print(f"总计: {total} 个边界框")
    print(f"范围: [{data.min():.1f}, {data.max():.1f}] {unit}")
    print(f"平均值: {data.mean():.1f} {unit}, 中位数: {np.median(data):.1f} {unit}")


def print_statistics(stats, interval=10):
    """
    打印完整的统计信息
    """
    print("=" * 80)
    print("边界框详细统计信息")
    print("=" * 80)
    print(f"总边界框数量: {stats['total_boxes']}")

    # 打印各维度的区间统计
    print_interval_statistics(stats['widths'], "宽度", interval, "pixels")
    print_interval_statistics(stats['heights'], "高度", interval, "pixels")
    print_interval_statistics(stats['long_sides'], "长边", interval, "pixels")
    print_interval_statistics(stats['short_sides'], "短边", interval, "pixels")

    # 面积使用不同的间隔（通常更大）
    area_interval = interval * 50
    print_interval_statistics(stats['areas'], "面积", area_interval, "pixels²")

    # 宽高比统计
    aspect_interval = 0.5
    print_interval_statistics(stats['aspect_ratios'], "宽高比", aspect_interval, "ratio")


def plot_distributions_with_labels(stats, interval=10):
    """
    绘制带区间标签的分布图
    """
    fig, axes = plt.subplots(2, 3, figsize=(20, 15))

    # 宽度分布
    max_width = np.ceil(stats['widths'].max() / interval) * interval
    bins = np.arange(0, max_width + interval, interval)
    hist, bin_edges = np.histogram(stats['widths'], bins=bins)

    bars = axes[0, 0].bar(bin_edges[:-1], hist, width=interval * 0.8, alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Width Distribution')
    axes[0, 0].set_xlabel('Width (pixels)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].grid(True, alpha=0.3)

    # 在柱状图上添加数量标签
    for bar, count in zip(bars, hist):
        if count > 0:
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                            str(count), ha='center', va='bottom', fontsize=8)

    # 高度分布
    max_height = np.ceil(stats['heights'].max() / interval) * interval
    bins = np.arange(0, max_height + interval, interval)
    hist, bin_edges = np.histogram(stats['heights'], bins=bins)

    bars = axes[0, 1].bar(bin_edges[:-1], hist, width=interval * 0.8, alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Height Distribution')
    axes[0, 1].set_xlabel('Height (pixels)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].grid(True, alpha=0.3)

    for bar, count in zip(bars, hist):
        if count > 0:
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                            str(count), ha='center', va='bottom', fontsize=8)

    # 长边分布
    max_long = np.ceil(stats['long_sides'].max() / interval) * interval
    bins = np.arange(0, max_long + interval, interval)
    hist, bin_edges = np.histogram(stats['long_sides'], bins=bins)

    bars = axes[0, 2].bar(bin_edges[:-1], hist, width=interval * 0.8, alpha=0.7, edgecolor='black')
    axes[0, 2].set_title('Long Side Distribution')
    axes[0, 2].set_xlabel('Long Side (pixels)')
    axes[0, 2].set_ylabel('Count')
    axes[0, 2].grid(True, alpha=0.3)

    for bar, count in zip(bars, hist):
        if count > 0:
            axes[0, 2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                            str(count), ha='center', va='bottom', fontsize=8)

    # 短边分布
    max_short = np.ceil(stats['short_sides'].max() / interval) * interval
    bins = np.arange(0, max_short + interval, interval)
    hist, bin_edges = np.histogram(stats['short_sides'], bins=bins)

    bars = axes[1, 0].bar(bin_edges[:-1], hist, width=interval * 0.8, alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Short Side Distribution')
    axes[1, 0].set_xlabel('Short Side (pixels)')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].grid(True, alpha=0.3)

    for bar, count in zip(bars, hist):
        if count > 0:
            axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                            str(count), ha='center', va='bottom', fontsize=8)

    # 面积分布
    area_interval = interval * 50
    max_area = np.ceil(stats['areas'].max() / area_interval) * area_interval
    bins = np.arange(0, max_area + area_interval, area_interval)
    hist, bin_edges = np.histogram(stats['areas'], bins=bins)

    bars = axes[1, 1].bar(bin_edges[:-1], hist, width=area_interval * 0.8, alpha=0.7, edgecolor='black')
    axes[1, 1].set_title('Area Distribution')
    axes[1, 1].set_xlabel('Area (pixels²)')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].grid(True, alpha=0.3)

    for bar, count in zip(bars, hist):
        if count > 0:
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                            str(count), ha='center', va='bottom', fontsize=8)

    # 宽高散点图
    scatter = axes[1, 2].scatter(stats['widths'], stats['heights'], alpha=0.6, s=20, c=stats['areas'], cmap='viridis')
    axes[1, 2].set_title('Width vs Height Scatter (colored by area)')
    axes[1, 2].set_xlabel('Width (pixels)')
    axes[1, 2].set_ylabel('Height (pixels)')
    axes[1, 2].grid(True, alpha=0.3)

    # 添加颜色条
    plt.colorbar(scatter, ax=axes[1, 2], label='Area (pixels²)')

    plt.tight_layout()
    plt.show()


def analyze_yolo_labels(labels_folder, images_folder, interval=10):
    """
    分析YOLO标签文件夹中的边界框信息
    """
    # 获取图像尺寸信息
    dimensions_dict = get_image_dimensions(images_folder)

    if not dimensions_dict:
        print("未找到任何图像文件，请检查图像文件夹路径")
        return

    # 获取所有标签文件
    label_files = glob.glob(os.path.join(labels_folder, "*.txt"))

    if not label_files:
        print(f"在文件夹 {labels_folder} 中未找到标签文件")
        return

    print(f"找到 {len(label_files)} 个标签文件")

    # 读取所有边界框
    all_boxes = []
    for file_path in label_files:
        boxes = parse_yolo_label_file(file_path, dimensions_dict)
        all_boxes.extend(boxes)

    if not all_boxes:
        print("未找到有效的边界框")
        return

    # 计算统计信息
    stats = calculate_box_stats(all_boxes)

    # 打印详细的区间统计信息
    print_statistics(stats, interval)

    # 绘制带标签的分布图
    plot_distributions_with_labels(stats, interval)

    return stats


# 使用示例
if __name__ == "__main__":
    # 设置参数

    images_folder = r"/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/datat_2025_10_shooting/120fps_rgb/train/images"  # 替换为你的图像文件夹路径
    labels_folder = r"/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/datat_2025_10_shooting/120fps_rgb/train/labels"  # 替换为你的标签文件夹路径
    interval =5  # 分布统计间隔（像素）

    # 执行分析
    stats = analyze_yolo_labels(labels_folder, images_folder, interval)