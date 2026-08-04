import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from glob import glob


def prettify(elem):
    """将XML元素转换为格式化的字符串"""
    rough_string = ET.tostring(elem, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")


def convert_uav123_to_voc(uav123_annot_path, output_dir, img_width, img_height, img_filename, class_name='object'):
    """
    将UAV123标注文件转换为VOC格式XML文件

    参数:
        uav123_annot_path: UAV123标注文件路径
        output_dir: VOC格式XML文件输出目录
        img_width: 图像宽度
        img_height: 图像高度
        img_filename: 对应的图像文件名
        class_name: 类别名称 (默认为'object')
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 创建XML根元素
    annotation = ET.Element('annotation')

    # 添加文件夹和文件名信息
    folder = ET.SubElement(annotation, 'folder')
    folder.text = os.path.dirname(output_dir)

    filename = ET.SubElement(annotation, 'filename')
    filename.text = img_filename

    # 添加图像尺寸信息
    size = ET.SubElement(annotation, 'size')
    width = ET.SubElement(size, 'width')
    width.text = str(img_width)
    height = ET.SubElement(size, 'height')
    height.text = str(img_height)
    depth = ET.SubElement(size, 'depth')
    depth.text = '3'  # 假设是RGB图像

    # 添加分割信息(默认为未分割)
    segmented = ET.SubElement(annotation, 'segmented')
    segmented.text = '0'

    # 读取UAV123标注文件
    with open(uav123_annot_path, 'r') as f:
        lines = f.readlines()

    # 处理每一帧的标注
    for frame_num, line in enumerate(lines, start=1):
        # 解析标注行
        parts = line.strip().split(',')

        # 处理不同格式的标注
        if len(parts) == 4:  # x,y,w,h 格式
            x, y, w, h = map(float, parts)
            xmin, ymin, xmax, ymax = x, y, x + w, y + h
        elif len(parts) == 8:  # x1,y1,x2,y2,x3,y3,x4,y4 格式
            coords = list(map(float, parts))
            x_coords = coords[::2]
            y_coords = coords[1::2]
            xmin, ymin = min(x_coords), min(y_coords)
            xmax, ymax = max(x_coords), max(y_coords)
        else:
            print(f"跳过无法解析的行 {frame_num}: {line}")
            continue

        # 确保坐标在图像范围内
        xmin = max(0, min(img_width - 1, xmin))
        ymin = max(0, min(img_height - 1, ymin))
        xmax = max(0, min(img_width - 1, xmax))
        ymax = max(0, min(img_height - 1, ymax))

        # 添加对象信息
        obj = ET.SubElement(annotation, 'object')
        name = ET.SubElement(obj, 'name')
        name.text = class_name
        pose = ET.SubElement(obj, 'pose')
        pose.text = 'Unspecified'
        truncated = ET.SubElement(obj, 'truncated')
        truncated.text = '0'
        difficult = ET.SubElement(obj, 'difficult')
        difficult.text = '0'

        # 添加边界框信息
        bndbox = ET.SubElement(obj, 'bndbox')
        xmin_elem = ET.SubElement(bndbox, 'xmin')
        xmin_elem.text = str(int(round(xmin)))
        ymin_elem = ET.SubElement(bndbox, 'ymin')
        ymin_elem.text = str(int(round(ymin)))
        xmax_elem = ET.SubElement(bndbox, 'xmax')
        xmax_elem.text = str(int(round(xmax)))
        ymax_elem = ET.SubElement(bndbox, 'ymax')
        ymax_elem.text = str(int(round(ymax)))

    # 生成XML文件名 (与图像文件名相同，扩展名为.xml)
    xml_filename = os.path.splitext(img_filename)[0] + '.xml'
    xml_path = os.path.join(output_dir, xml_filename)

    # 写入XML文件
    with open(xml_path, 'w') as f:
        f.write(prettify(annotation))


def batch_convert_uav123_to_voc(data_root, output_root, img_size=(1280, 720), class_name='object'):
    """
    批量转换UAV123数据集中的所有标注文件为VOC格式

    参数:
        data_root: UAV123数据集根目录
        output_root: 输出根目录
        img_size: (width, height) 图像尺寸元组
        class_name: 类别名称 (默认为'object')
    """
    # 查找所有标注文件 (假设在data_root/anno子目录中)
    annot_files = glob(os.path.join(data_root, 'anno', '*.txt'))

    for annot_file in annot_files:
        # 获取序列名称
        seq_name = os.path.splitext(os.path.basename(annot_file))[0]

        # 创建对应的输出目录
        seq_output_dir = os.path.join(output_root, seq_name, 'annotations')
        os.makedirs(seq_output_dir, exist_ok=True)

        # 假设图像在data_root/data_seq_name目录中
        img_dir = os.path.join(data_root, 'data', seq_name)
        img_files = sorted(glob(os.path.join(img_dir, '*.jpg')))

        if not img_files:
            print(f"警告: 未找到序列 {seq_name} 的图像文件")
            continue

        # 读取标注文件内容
        with open(annot_file, 'r') as f:
            annotations = f.readlines()

        # 检查标注数量是否与图像数量匹配
        if len(annotations) != len(img_files):
            print(f"警告: 序列 {seq_name} 的标注数量({len(annotations)})与图像数量({len(img_files)})不匹配")

        # 为每帧图像创建XML文件
        print(f"正在转换序列: {seq_name}")
        for i, img_file in enumerate(img_files):
            if i >= len(annotations):
                break  # 如果标注比图像少，停止处理

            img_filename = os.path.basename(img_file)
            # 为每帧创建一个临时标注文件
            temp_annot_path = os.path.join(seq_output_dir, f'temp_{i}.txt')
            with open(temp_annot_path, 'w') as f:
                f.write(annotations[i])

            # 转换为VOC格式
            convert_uav123_to_voc(
                temp_annot_path,
                seq_output_dir,
                img_size[0],
                img_size[1],
                img_filename,
                class_name
            )

            # 删除临时文件
            os.remove(temp_annot_path)

def main():
    """
       确保数据集格式为
       UAV123/
           ├── anno/
           │   ├── seq1.txt
           │   ├── seq2.txt
           │   └── ...
           ├── data/
           │   ├── seq1/
           │   │   ├── 000001.jpg
           │   │   ├── 000002.jpg
           │   │   └── ...
           │   ├── seq2/
           │   └── ...
       """

    # 示例用法
    UAV123_ROOT = fr"E:\02dataset\droneData\UAV123\Dataset_UAV123\format_data"  # 数据集根目录UAV123
    OUTPUT_ROOT = r"E:\02dataset\droneData\UAV123\out"  # 输出目录

    # 假设图像尺寸为1280x720 (请根据实际尺寸调整)
    IMG_SIZE = (1280, 720)

    # 批量转换
    batch_convert_uav123_to_voc(UAV123_ROOT, OUTPUT_ROOT, IMG_SIZE, class_name='person')


if __name__ == "__main__":
    main()
