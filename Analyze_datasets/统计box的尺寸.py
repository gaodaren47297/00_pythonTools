import os
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

from tqdm import tqdm

# 设置中文字体（使用系统已安装的字体）
# plt.rcParams['font.sans-serif'] = ['Heiti']  # 黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

short_edges = []
short_edges_areas = []
long_edges = []
all_widths = []
all_heights = []
size_distribution = defaultdict(int)
size_distribution_long = defaultdict(int)
xml_folders = []
def analyze_voc_boxes(xml_folder,count_cls=None):
    global short_edges,short_edges_areas,long_edges,all_widths,all_heights,size_distribution_long,size_distribution

    if os.path.isfile(xml_folder):
        xml_folders=[xml_folder]
    elif os.path.isdir(xml_folder):
        xml_folders=os.listdir(xml_folder)
        xml_folders=[os.path.join(xml_folder,xml) for xml in xml_folders]
    for xml_file in tqdm(xml_folders):

        if os.path.isfile(xml_file) and not xml_file.endswith('.xml'):
            continue
        elif os.path.isdir(xml_file):
            analyze_voc_boxes(xml_file)
            # fold_size_distribution,fold_size_distribution_long,fold_long_edges,fold_short_edges, fold_short_edges_areas,fold_all_widths, fold_all_heights=analyze_voc_boxes(xml_file)
            # short_edges.append(fold_short_edges)
            # short_edges_areas.append(fold_short_edges_areas)
            # long_edges.append(fold_long_edges)
            # all_widths.append(fold_all_widths)
            # all_heights.append(fold_all_heights)

            # short_edges+=fold_short_edges
            # short_edges_areas+=fold_short_edges_areas
            # long_edges+=fold_long_edges
            # all_widths+=fold_all_widths
            # all_heights+=fold_all_heights
            # size_distribution.update(fold_size_distribution)
            # size_distribution_long.update(fold_size_distribution_long)

        try:
            tree = ET.parse(os.path.join(xml_folder, xml_file))
            root = tree.getroot()

            for obj in root.findall('object'):

                #对类别的过滤
                if count_cls is not None and  obj.find('name').text not in count_cls:
                    continue




                box = obj.find('bndbox')
                xmin = int(float(box.find('xmin').text))
                ymin = int(float(box.find('ymin').text))
                xmax = int(float(box.find('xmax').text))
                ymax = int(float(box.find('ymax').text))

                width = xmax - xmin
                height = ymax - ymin

                if width <6 or height < 6:
                    print('包含边长小于6个像素的box：',os.path.basename(xml_file))


                short_edge = min(width, height)
                long_edge = max(width, height)
                short_edge_area = width * height

                # 统计短边分布（4像素间隔）
                bin_idx = short_edge // pixcel_interel
                bin_idx_long = long_edge // pixcel_interel
                size_distribution[bin_idx] += 1
                size_distribution_long[bin_idx_long] += 1

                short_edges.append(short_edge)
                short_edges_areas.append(short_edge_area)
                long_edges.append(long_edge)
                all_widths.append(width)
                all_heights.append(height)

        except Exception as e:
            print(f"Error processing {xml_file}: {str(e)}")
            continue

    # return size_distribution,size_distribution_long,long_edges,short_edges, short_edges_areas,all_widths, all_heights


def plot_results(size_dist,size_distribution_long, long_edge, short_edges, short_edges_areas, widths, heights):
    plt.figure(figsize=(15, 5))

    # 短边分布柱状图***********************
    plt.subplot(2, 2, 1)
    bins = sorted(size_dist.keys())
    counts = [size_dist[b] for b in bins]
    bin_labels = [f"{b * pixcel_interel}-{(b + 1) * pixcel_interel}" for b in bins]

    bars=plt.bar(bin_labels, counts)

    # 添加数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height}',
                 ha='center', va='bottom', fontsize=10)

    plt.xticks(rotation=45, ha='right')
    plt.title("Bounding Box short_edge distribute(Pix)")
    plt.xlabel("short_edge interval")
    plt.ylabel("num")

    # 打印短边统计信息
    print(f"短边尺寸分布统计（{pixcel_interel}像素间隔）：********************************")
    for b in bins:
        print(
            f"{b * pixcel_interel}-{(b + 1) * pixcel_interel}像素: {size_dist[b]}个 ({size_dist[b] / len(widths) * 100:.1f}%)")

    print(f"\n总box数量: {len(widths)}")
    print(f"短边的最大尺寸为: {max(widths)}像素")
    print(f"短边的最小尺寸为: {min(heights)}像素")
    print(f'短边的像素尺寸包含有：{set(short_edges)}')

    min_short_edge = min(short_edges)
    short_edges_areas_sorted = sorted(short_edges_areas)

    for area in short_edges_areas_sorted:
        edge = short_edges[short_edges_areas.index(area)]
        if edge == min_short_edge:
            print(
                f"短边的最小尺寸为: {min_short_edge}像素，对应的box最小面积为{area}")
            break

    # 长边分布柱状图******************
    print('绘制长边分布柱状图.......')
    plt.subplot(2, 2, 3)
    bins = sorted(size_distribution_long.keys())
    counts_long = [size_distribution_long[b] for b in bins]
    bin_labels_long = [f"{b * pixcel_interel}-{(b + 1) * pixcel_interel}" for b in bins]

    bars_long=plt.bar(bin_labels_long, counts_long)


    #给长边统计图添加数值
    for bar_long in bars_long:
        height_long = bar_long.get_height()
        plt.text(bar_long.get_x() + bar_long.get_width() / 2., height_long,
                 f'{height_long}',
                 ha='center', va='bottom', fontsize=10)

    plt.xticks(rotation=45, ha='right')
    plt.title("Bounding Box long_edge distribute(Pix)")
    plt.xlabel("long_edge interval")
    plt.ylabel("num")

    # 打印长边统计信息
    print(f"长边尺寸分布统计（{pixcel_interel}像素间隔）：*******************************")
    for b in bins:
        print(
            f"{b * pixcel_interel}-{(b + 1) * pixcel_interel}像素: {size_distribution_long[b]}个 ({size_distribution_long[b] / len(widths) * 100:.1f}%)")

    print(f"\n总box数量: {len(heights)}")
    print(f"长边最大尺寸: {max(heights)}像素")
    print(f"长边最小: {min(heights)}像素")
    print(f'长边的像素尺寸有：{set(long_edge)}')

    min_long_edge = min(long_edge)
    long_edges_areas_sorted = sorted(short_edges_areas)

    for area in long_edges_areas_sorted:
        edge = short_edges[short_edges_areas.index(area)]
        if edge == min_long_edge:
            print(
                f"长边中最小尺寸为: {min_long_edge}像素，对应的box最小面积为{area}")
            break


    # 宽高散点图********************************************
    plt.subplot(1, 2, 2)
    plt.scatter(widths, heights, alpha=0.5, s=10)

    # 为散点图每个点添加标签
    ploted_txt=[]
    for i in range(len(widths)):
        if (widths[i],heights[i])  in ploted_txt:
            continue
        else:
            ploted_txt.append((widths[i],heights[i]))

        # plt.text(widths[i] + 0.2, heights[i], f'({widths[i]},{heights[i]})' ,fontsize=6, ha='left', va='center')

    plt.title("Bounding Box width_height distribute")
    plt.xlabel("width")
    plt.ylabel("height")
    plt.grid(True)

    # 添加对角线（宽=高）
    max_dim = max(max(widths), max(heights))
    plt.plot([0, max_dim], [0, max_dim], 'r--', alpha=0.3)

    plt.tight_layout()
    plt.show()



if __name__ == '__main__':

    # 使用示例

    pixcel_interel=4  #统计的像素间隔区间数量
    count_cls=['bullet']
    # count_cls=None
    xml_folder=r"/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/datat_2025_10_shooting/120fps_rgb/train/xmls"
    # size_distribution,size_distribution_long,long_edge,short_edges, short_edges_areas,all_widths, all_heights = analyze_voc_boxes(xml_folder)
    analyze_voc_boxes(xml_folder,count_cls)


    if all_widths:  # 确保有数据
        plot_results(size_distribution, size_distribution_long,long_edges,short_edges, short_edges_areas,all_widths, all_heights)    #widths存放的短边尺寸值，height是长边的尺寸值
    else:
        print("未找到有效的bounding box数据")