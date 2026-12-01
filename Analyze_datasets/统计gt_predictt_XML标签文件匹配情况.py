import xml.etree.ElementTree as ET
from collections import defaultdict
import os


def parse_xml_boxes(xml_path):
    """解析XML文件，提取所有边界框信息"""

    boxes = []

    if not os.path.exists(xml_path):
        boxes.append({
            'xmin': 0, 'ymin': 0,
            'xmax': 0, 'ymax': 0,
            'width': 0, 'height': 0,
            'size_key': get_size_key(0, 0)  # 添加尺寸键
        })
        return boxes


    tree = ET.parse(xml_path)
    root = tree.getroot()


    for obj in root.findall('object'):
        bndbox = obj.find('bndbox')
        if bndbox is not None:
            xmin = int(float(bndbox.find('xmin').text))
            ymin = int(float(bndbox.find('ymin').text))
            xmax = int(float(bndbox.find('xmax').text))
            ymax = int(float(bndbox.find('ymax').text))

            width = xmax - xmin
            height = ymax - ymin

            boxes.append({
                'xmin': xmin, 'ymin': ymin,
                'xmax': xmax, 'ymax': ymax,
                'width': width, 'height': height,
                'size_key': get_size_key(width, height)  # 添加尺寸键
            })

    return boxes


def get_size_key(width, height):
    """生成尺寸键，将宽高互换的尺寸视为相同"""
    return tuple(sorted([width, height]))


def extract_unique_sizes(gt_boxes):
    """从真实框中提取唯一的尺寸类型"""
    size_counts = defaultdict(int)
    size_examples = {}  # 保存每个尺寸的示例

    for box in gt_boxes:
        size_key = box['size_key']
        size_counts[size_key] += 1

        # 保存第一个遇到的尺寸作为示例
        if size_key not in size_examples:
            size_examples[size_key] = (box['width'], box['height'])

    return size_counts, size_examples


def calculate_iou(box1, box2):
    """计算两个边界框的IoU"""
    # 计算交集区域
    x_left = max(box1['xmin'], box2['xmin'])
    y_top = max(box1['ymin'], box2['ymin'])
    x_right = min(box1['xmax'], box2['xmax'])
    y_bottom = min(box1['ymax'], box2['ymax'])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)

    # 计算并集区域
    box1_area = (box1['xmax'] - box1['xmin']) * (box1['ymax'] - box1['ymin'])
    box2_area = (box2['xmax'] - box2['xmin']) * (box2['ymax'] - box2['ymin'])

    iou = intersection_area / float(box1_area + box2_area - intersection_area)
    return iou


def match_boxes(gt_boxes, pred_boxes, iou_threshold=0.5):
    """匹配真实框和预测框，返回匹配结果"""
    matched_gt_indices = set()
    matched_pred_indices = set()
    matches = []

    # 为每个预测框找到最佳匹配的真实框
    for pred_idx, pred_box in enumerate(pred_boxes):
        best_iou = 0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt_indices:
                continue

            iou = calculate_iou(gt_box, pred_box)
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx != -1:
            matched_gt_indices.add(best_gt_idx)
            matched_pred_indices.add(pred_idx)
            matches.append({
                'gt_idx': best_gt_idx,
                'pred_idx': pred_idx,
                'iou': best_iou,
                'gt_box': gt_boxes[best_gt_idx],
                'pred_box': pred_boxes[pred_idx]
            })

    # 找出未匹配的真实框和预测框
    unmatched_gt_indices = set(range(len(gt_boxes))) - matched_gt_indices
    unmatched_pred_indices = set(range(len(pred_boxes))) - matched_pred_indices

    return matches, unmatched_gt_indices, unmatched_pred_indices


def analyze_by_size_types(gt_boxes, pred_boxes, matches, unmatched_gt_indices):
    """按尺寸类型分析匹配情况"""
    size_stats = defaultdict(lambda: {
        'total_count': 0,
        'matched_count': 0,
        'unmatched_count': 0,
        'examples': set()  # 保存该尺寸的所有表现形式
    })

    # 统计每个尺寸类型的真实框
    for idx, gt_box in enumerate(gt_boxes):
        size_key = gt_box['size_key']
        size_stats[size_key]['total_count'] += 1
        size_stats[size_key]['examples'].add((gt_box['width'], gt_box['height']))

        # 检查是否匹配
        if idx not in unmatched_gt_indices:
            size_stats[size_key]['matched_count'] += 1
        else:
            size_stats[size_key]['unmatched_count'] += 1

    return size_stats


def analyze_detection_performance(gt_xml_path, pred_xml_path, iou_threshold=0.5):
    gt_xml_paths=[]
    pred_xml_paths=[]
    if os.path.isfile(gt_xml_path):
        gt_xml_paths=[gt_xml_path]
        pred_xml_paths=[pred_xml_path]
    elif os.path.isdir(gt_xml_path):
        files=[p for p in os.listdir(gt_xml_path) if p.endswith('.xml')]
        gt_xml_paths=[os.path.join(gt_xml_path,f) for f in files]
        pred_xml_paths=[os.path.join(pred_xml_path,f) for f in files]

    all_gt_boxes = []
    all_pred_boxes = []

    if len(gt_xml_paths)==0:
        print('没有gt_xml文件')
        return
    elif len(pred_xml_paths)==0:
        print('没有pred_xml文件')
        return


    for gt_xml_path, pred_xml_path in zip(gt_xml_paths, pred_xml_paths):
        # 解析XML文件
        gt_boxes = parse_xml_boxes(gt_xml_path)
        all_gt_boxes.extend(gt_boxes)
        pred_boxes = parse_xml_boxes(pred_xml_path)
        all_pred_boxes.extend(pred_boxes)



    """分析检测性能"""


    if len(all_gt_boxes) ==0:
        print("警告：标注文件中没有找到边界框！")
        return

    # 提取唯一的尺寸类型
    size_counts, size_examples = extract_unique_sizes(all_gt_boxes)

    # 匹配框
    matches, unmatched_gt_indices, unmatched_pred_indices = match_boxes(all_gt_boxes, all_pred_boxes, iou_threshold)

    # 按尺寸类型分析
    size_stats = analyze_by_size_types(all_gt_boxes, all_pred_boxes, matches, unmatched_gt_indices)

    # 总体统计
    total_stats = {
        'total_gt_boxes': len(all_gt_boxes),
        'total_pred_boxes': len(all_pred_boxes),
        'matched_boxes': len(matches),
        'unmatched_gt_boxes': len(unmatched_gt_indices),
        'unmatched_pred_boxes': len(unmatched_pred_indices),
        ''
        'unique_size_types': len(size_stats)
    }

    return {
        'size_stats': size_stats,
        'total_stats': total_stats,
        'matches': matches,
        'unmatched_gt_indices': unmatched_gt_indices,
        'unmatched_pred_indices': unmatched_pred_indices,
        'gt_boxes': gt_boxes,
        'pred_boxes': pred_boxes
    }


def print_size_distribution(size_stats):
    """打印尺寸分布信息"""
    print("\n尺寸类型分布:")
    print("-" * 60)
    print(f"总尺寸类型数量: {len(size_stats)}")
    print("\n各尺寸类型统计:")

    # 按数量排序
    sorted_sizes = sorted(size_stats.items(), key=lambda x: x[1]['total_count'], reverse=True)

    for size_key, stats in sorted_sizes:
        examples = list(stats['examples'])
        example_str = ", ".join([f"{w}×{h}" for w, h in examples[:3]])  # 显示前3个示例
        if len(examples) > 3:
            example_str += f", ... (共{len(examples)}种形式)"

        match_rate = (stats['matched_count'] / stats['total_count'] * 100) if stats['total_count'] > 0 else 0

        print(f"尺寸 {size_key}:")
        print(f"  表现形式: {example_str}")
        print(f"  真是框的总数量: {stats['total_count']}")
        print(f"  真实框和预测框的匹配数量: {stats['matched_count']}")
        print(f"  未匹配的真实框数量: {stats['unmatched_count']}")
        print(f"  匹配率: {match_rate:.1f}%")
        print()


def print_results(results):
    """打印结果"""
    if results is None:
        return

    print("=" * 70)
    print("目标检测性能分析报告（按实际尺寸类型）")
    print("=" * 70)

    # 打印总体统计
    total_stats = results['total_stats']
    print(f"\n总体检测统计:")
    print(f"真实框总数: {total_stats['total_gt_boxes']}")
    print(f"预测框总数: {total_stats['total_pred_boxes']}")
    print(f"匹配框数量: {total_stats['matched_boxes']}")
    print(f"未匹配的真实框数量: {total_stats['unmatched_gt_boxes']}")
    print(f"未匹配的预测框数量: {total_stats['unmatched_pred_boxes']}")
    print(f"唯一尺寸类型数量: {total_stats['unique_size_types']}")

    # 计算总体匹配率
    if total_stats['total_gt_boxes'] > 0:
        overall_match_rate = (total_stats['matched_boxes'] / total_stats['total_gt_boxes']) * 100
        print(f"总体匹配率: {overall_match_rate:.2f}%")

    # 打印尺寸类型统计
    print_size_distribution(results['size_stats'])


def save_detailed_results(results, output_file="detection_analysis_detailed.txt"):
    """保存详细结果到文件"""
    with open(output_file, "w", encoding='utf-8') as f:
        f.write("目标检测详细分析报告（按实际尺寸类型）\n")
        f.write("=" * 70 + "\n\n")

        # 保存总体统计
        total_stats = results['total_stats']
        f.write("总体统计:\n")
        f.write(f"真实框总数: {total_stats['total_gt_boxes']}\n")
        f.write(f"预测框总数: {total_stats['total_pred_boxes']}\n")
        f.write(f"匹配框数量: {total_stats['matched_boxes']}\n")
        f.write(f"未匹配的真实框数量: {total_stats['unmatched_gt_boxes']}\n")
        f.write(f"未匹配的预测框数量: {total_stats['unmatched_pred_boxes']}\n\n")

        # 保存尺寸类型详情
        f.write("尺寸类型详细统计:\n")
        f.write("-" * 50 + "\n")

        sorted_sizes = sorted(results['size_stats'].items(), key=lambda x: x[1]['total_count'], reverse=True)

        for size_key, stats in sorted_sizes:
            examples = list(stats['examples'])
            example_str = ", ".join([f"{w}×{h}" for w, h in examples])

            match_rate = (stats['matched_count'] / stats['total_count'] * 100) if stats['total_count'] > 0 else 0

            f.write(f"尺寸 {size_key}:\n")
            f.write(f"  表现形式: {example_str}\n")
            f.write(f"  真实框总数量: {stats['total_count']}\n")
            f.write(f"  真实框和预测框的匹配数量: {stats['matched_count']}\n")
            f.write(f"  未匹配的真实框数量: {stats['unmatched_count']}\n")
            f.write(f"  匹配率: {match_rate:.1f}%\n\n")

        # 保存匹配详情
        f.write(f"\n匹配详情 (共{len(results['matches'])}个匹配):\n")
        f.write("-" * 50 + "\n")
        for match in results['matches']:
            gt_box = match['gt_box']
            pred_box = match['pred_box']
            f.write(f"GT[{match['gt_idx']}]({gt_box['width']}x{gt_box['height']}) -> "
                    f"Pred[{match['pred_idx']}]({pred_box['width']}x{pred_box['height']}), "
                    f"IoU: {match['iou']:.3f}\n")


# 示例使用
if __name__ == "__main__":
    # 文件路径
    scale=2.4   #single_carV1/single_car_V3: 10  12.5  15  25  ；single_car_V2 1 2.4
    back='grass'   # building   sky  grass
    model='A1_deim_hgnetv2_s_960_120_conf0.2'
    data_version='single_car_V2'   #single_carV1   single_car_V2 single_car_V3


    gt_xml_path = fr"/home/gaoping/0workspace/01project/反无导引/project_car/data_person_car/test_car/{data_version}/{back}/xmlsmerged/merge900_decre{scale}_00000.xml"  # 替换为你的预测XML文件路径

    #DEIM
    pred_xml_path=fr'/home/gaoping/0workspace/01project/反无导引/project_car/DEIM-main/runs/detetct_withlabel/{data_version}/{back}/{model}/merge900_decre{scale}_00000.xml'

    #Ultralytcis
    # pred_xml_path=fr"/home/gaoping/0workspace/01project/反无导引/project_car/ultralytics-8.3.115_car/runs/detect_withlabel/{data_version}/{back}/{model}/merge900_decre{scale}_00000.xml"   #替换为你的预测XML文件路径
    # ''

    iou_threshold=0.45
    # 分析性能
    results = analyze_detection_performance(gt_xml_path, pred_xml_path, iou_threshold=iou_threshold)

    if results:
        # 打印结果
        print_results(results)

        # 保存详细结果
        save_detailed_results(results)
        print(f"详细结果已保存到: detection_analysis_detailed.txt")