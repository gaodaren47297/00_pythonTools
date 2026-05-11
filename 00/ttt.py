import os
import xml.etree.ElementTree as ET
from PIL import Image


def get_image_size(image_path):
    """
    获取图片的尺寸
    
    Args:
        image_path: 图片文件路径
        
    Returns:
        tuple: (width, height)
    """
    try:
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except Exception as e:
        print(f"错误：无法读取图片 {image_path}: {e}")
        return None, None


def parse_xml_to_bboxes(xml_file_path):
    """
    解析 XML 文件，提取所有边界框

    Args:
        xml_file_path: XML 文件路径

    Returns:
        list: 边界框列表 [(x, y, width, height), ...]
    """
    bboxes = []

    # 解析 XML
    tree = ET.parse(xml_file_path)
    root = tree.getroot()

    # 遍历所有 Object 节点
    for obj in root.findall('.//Object'):
        rect = obj.find('Rect')
        if rect is not None:
            x = int(rect.get('x'))
            y = int(rect.get('y'))
            width = int(rect.get('width'))
            height = int(rect.get('height'))
            bboxes.append((x, y, width, height))

    return bboxes


def bbox_to_yolo_format(x, y, width, height, img_width=640, img_height=640):
    """
    将边界框从 [x, y, width, height] 转换为 YOLO 格式 [class, center_x, center_y, w, h]

    Args:
        x, y: 左上角坐标
        width, height: 边界框的宽度和高度
        img_width: 图像宽度（用于归一化）
        img_height: 图像高度（用于归一化）

    Returns:
        str: YOLO 格式的字符串
    """
    # 计算中心点坐标
    center_x = x + width / 2.0
    center_y = y + height / 2.0

    # 归一化到 [0, 1]
    norm_center_x = center_x / img_width
    norm_center_y = center_y / img_height
    norm_width = width / img_width
    norm_height = height / img_height

    # YOLO 格式：class_id center_x center_y width height
    return f"0 {norm_center_x:.6f} {norm_center_y:.6f} {norm_width:.6f} {norm_height:.6f}"


def convert_xml_to_yolo(xml_file_path, image_file_path, output_dir='yolo_labels'):
    """
    将 XML 格式的标签转换为 YOLO 格式

    Args:
        xml_file_path: XML 标签文件路径
        image_file_path: 图片文件路径
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取图片实际尺寸
    img_width, img_height = get_image_size(image_file_path)
    
    if img_width is None or img_height is None:
        print(f"错误：无法获取图片尺寸，跳过处理：{image_file_path}")
        return
    
    print(f"图片尺寸：{img_width} x {img_height}")

    # 解析 XML 获取边界框
    bboxes = parse_xml_to_bboxes(xml_file_path)

    if not bboxes:
        print(f"警告：{xml_file_path} 中没有找到边界框")
        return

    # 从图片路径中提取文件名（不含扩展名）
    filename = os.path.basename(image_file_path)
    name_without_ext = os.path.splitext(filename)[0]

    # YOLO 标签文件名（与图片名相同，扩展名为.txt）
    label_filename = f"{name_without_ext}.txt"
    label_filepath = os.path.join(output_dir, label_filename)

    # 写入 YOLO 格式的标签
    with open(label_filepath, 'w', encoding='utf-8') as label_file:
        for x, y, width, height in bboxes:
            yolo_line = bbox_to_yolo_format(x, y, width, height, img_width, img_height)
            label_file.write(yolo_line + '\n')


def batch_convert_directory(imgs_dir,xml_dir, output_dir='yolo_labels'):
    """
    批量转换目录下所有的图片和 XML 标签

    Args:
        data_dir: 数据目录（包含图片和 XML 文件）
        output_dir: 输出目录
    """
    # 获取目录下所有 XML 文件
    xml_files = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]

    if not xml_files:
        print(f"在 {xml_dir} 中未找到 XML 文件")
        return

    total_images = 0
    total_boxes = 0

    for xml_file in xml_files:
        xml_path = os.path.join(xml_dir, xml_file)

        # 根据 XML 文件名找到对应的图片文件
        base_name = os.path.splitext(xml_file)[0][:-3]

        # 尝试不同的图片扩展名
        image_extensions = ['.bmp', '.jpg', '.jpeg', '.png', '.gif', '.tiff']
        image_path = None

        for ext in image_extensions:
            potential_image = os.path.join(imgs_dir, base_name + ext)
            if os.path.exists(potential_image):
                image_path = potential_image
                break

        if image_path is None:
            print(f"警告：未找到 {base_name} 对应的图片文件")
            continue

        # 解析 XML 获取边界框数量
        bboxes = parse_xml_to_bboxes(xml_path)
        
        # 转换标签
        convert_xml_to_yolo(xml_path, image_path, output_dir)

        total_images += 1
        total_boxes += len(bboxes)

    print(f"\n批量转换完成！")
    print(f"总图片数：{total_images}")
    print(f"总目标框数：{total_boxes}")
    print(f"标签保存目录：{output_dir}")


if __name__ == '__main__':
    # 方式 1: 转换单个文件
    image_file = r'C:\Users\13777\Desktop\temp_files\USC_person\images'
    xml_file = r'C:\Users\13777\Desktop\temp_files\USC_person\xmls'

    output_directory = xml_file.replace("xmls", "labels",)
        
    # 转换单个文件（自动获取图片尺寸）
    # convert_xml_to_yolo(xml_file, image_file, output_directory)
        
    # 方式 2: 批量转换整个目录
    batch_convert_directory(image_file,xml_file, output_directory)
