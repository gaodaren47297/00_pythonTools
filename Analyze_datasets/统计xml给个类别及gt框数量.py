import os
import xml.etree.ElementTree as ET
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体（使用系统已安装的字体）
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
def analyze_voc_labels(voc_folder_path):
    """
    分析VOC格式标签文件夹中的标签类别及每个类别的边界框数量

    Args:
        voc_folder_path (str): VOC标签文件夹路径

    Returns:
        dict: 类别名称及其边界框数量的字典
    """
    # 存储所有对象类别的计数
    class_counter = Counter()

    # 获取所有XML文件
    for filename in os.listdir(voc_folder_path):
        if filename.endswith('.xml'):
            xml_path = os.path.join(voc_folder_path, filename)

            try:
                # 解析XML文件
                tree = ET.parse(xml_path)
                root = tree.getroot()

                # 遍历所有对象
                for obj in root.findall('object'):
                    # 获取类别名称
                    class_name = obj.find('name').text
                    class_counter[class_name] += 1

            except ET.ParseError:
                print(f"无法解析XML文件: {xml_path}")
            except Exception as e:
                print(f"处理文件 {xml_path} 时出现错误: {e}")

    return dict(class_counter)


def visualize_voc_analysis(class_counts):
    """
    可视化VOC标签分析结果

    Args:
        class_counts (dict): 类别名称及其边界框数量的字典
    """
    # 设置多种中文字体支持，增加兼容性
    import platform
    system = platform.system()

    if system == "Windows":
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    elif system == "Darwin":  # macOS
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
    else:  # Linux
        # plt.rcParams['font.family'] = ['sans-serif']
        # plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'WenQuanYi Micro Hei']

        # 修改现有的字体配置部分
        # plt.rcParams['font.family'] = ['sans-serif']
        # 添加更多中文字体选项
        plt.rcParams['font.sans-serif'] = [
            'WenQuanYi Micro Hei',  # 文泉驿微米黑
            'Noto Sans CJK SC',  # 思源黑体
            'DejaVu Sans',  # 备用字体
            'SimHei'  # 黑体
        ]


    plt.rcParams['axes.unicode_minus'] = False



    # 准备数据
    classes = list(class_counts.keys())
    counts = list(class_counts.values())

    # 创建子图
    fig, ax1 = plt.subplots(1, 1, figsize=(16, 9))

    # 柱状图
    bars = ax1.bar(classes, counts, color=sns.color_palette("viridis", len(classes)))
    ax1.set_xlabel('class', labelpad=20,fontsize=24)
    ax1.set_ylabel('gt nums',fontsize=24)
    ax1.set_title('RGB val datasets label category distribution ',fontsize=36)
    ax1.tick_params(axis='x', rotation=45,labelsize=16,)
    ax1.tick_params(axis='y', labelsize=16,)

    # 在柱状图上显示数值
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{count}', ha='center', va='bottom',fontsize=16)

    # 饼图
    # # 为了使饼图更清晰，如果类别过多，只显示前10个，其余合并为"其他"
    # if len(classes) > 8:
    #     sorted_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    #     top_classes = [item[0] for item in sorted_items[:8]]
    #     top_counts = [item[1] for item in sorted_items[:8]]
    #
    #     other_count = sum([item[1] for item in sorted_items[8:]])
    #     if other_count > 0:
    #         top_classes.append('其他')
    #         top_counts.append(other_count)
    #
    #     # 绘制饼图
    #     wedges, texts, autotexts = ax2.pie(top_counts, labels=top_classes, autopct='%1.1f%%',
    #                                        startangle=90, colors=sns.color_palette("Set3", len(top_classes)))
    #     ax2.set_title('VOC标签类别分布 - 饿图')
    # else:
    #     # 如果类别不多，直接绘制饼图
    #     wedges, texts, autotexts = ax2.pie(counts, labels=classes, autopct='%1.1f%%',
    #                                        startangle=90, colors=sns.color_palette("Set3", len(classes)))
    #     ax2.set_title('VOC标签类别分布 - 饼图')

    plt.tight_layout()
    plt.show()


def main(voc_folder_path):
    """
    主函数：分析VOC标签并生成可视化图表

    Args:
        voc_folder_path (str): VOC标签文件夹路径
    """
    print(f"正在分析VOC标签文件夹: {voc_folder_path}")

    # 分析VOC标签
    class_counts = analyze_voc_labels(voc_folder_path)

    if not class_counts:
        print("未找到有效的VOC标签文件或标签中没有对象")
        return

    # 打印统计结果
    print("\nVOC标签类别统计:")
    print("-" * 30)
    total_boxes = sum(class_counts.values())
    for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_boxes) * 100
        print(f"{class_name}: {count} 个边界框 ({percentage:.2f}%)")

    print(f"\n总计: {total_boxes} 个边界框，{len(class_counts)} 个类别")

    # 可视化结果
    visualize_voc_analysis(class_counts)


if __name__ == "__main__":
    # 使用示例
    voc_folder_path = "/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/datat_2025_10_shooting（merge_fold）/hw_merge/test/xmls"  # 替换为实际路径
    voc_folder_path = "/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/datat_2025_10_shooting（merge_fold）/120fps_rgb/val/xmls"  # 替换为实际路径
    main(voc_folder_path)
    pass
