import os
import cv2
import random
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import List, Tuple


def rotate_image_and_bbox(
        img: np.ndarray,
        angle: float,
        bboxes: List[Tuple[float, float, float, float]]) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]]]:
    """
    旋转图像和对应的边界框（改进版）
    Args:
       img: 输入图像 (H,W,C)
       angle: 旋转角度(度)，正值表示逆时针旋转
       bboxes: 边界框列表，每个边界框格式为(xmin, ymin, xmax, ymax)
    Returns:
       rotated_img: 旋转后的图像
       rotated_bboxes: 旋转后的边界框列表
    """
    h, w = img.shape[:2]


    center = (w // 2, h // 2)

    # 获取旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 计算旋转后的图像尺寸
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # 调整旋转矩阵以考虑平移
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    # 旋转图像（使用BORDER_REFLECT避免黑边）
    rotated_img = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    # 旋转边界框
    rotated_bboxes = []
    for bbox in bboxes:
        xmin, ymin, xmax, ymax = bbox

        # 获取四个角点
        corners = np.array([
            [xmin, ymin],
            [xmin, ymax],
            [xmax, ymin],
            [xmax, ymax]
        ], dtype=np.float32)

        # 转换为齐次坐标
        corners_homogeneous = np.column_stack((corners, np.ones(4)))

        # 应用旋转矩阵
        rotated_corners = np.dot(M, corners_homogeneous.T).T

        # 计算旋转后的最小外接矩形
        new_xmin = max(0, np.min(rotated_corners[:, 0]))
        new_ymin = max(0, np.min(rotated_corners[:, 1]))
        new_xmax = min(new_w, np.max(rotated_corners[:, 0]))
        new_ymax = min(new_h, np.max(rotated_corners[:, 1]))

        # 确保边界框有效（宽度和高度>0）
        if new_xmax - new_xmin > 1 and new_ymax - new_ymin > 1:
            rotated_bboxes.append((new_xmin, new_ymin, new_xmax, new_ymax))

    return rotated_img, rotated_bboxes


def parse_voc_xml(xml_path: str) -> Tuple[str, List[Tuple[str, Tuple[float, float, float, float]]]]:
    """解析VOC格式的XML文件（同上）"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    depth = int(size.find('depth').text) if size.find('depth') is not None else 3

    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        objects.append((name, (xmin, ymin, xmax, ymax)))

    return (width, height, depth, objects)


def create_voc_xml(
        xml_path: str,
        img_width: int,
        img_height: int,
        img_depth: int,
        objects: List[Tuple[str, Tuple[float, float, float, float]]],
        folder: str = None,
        filename: str = None
):
    """创建VOC格式的XML文件（同上）"""
    root = ET.Element('annotation')

    if folder is not None:
        ET.SubElement(root, 'folder').text = folder
    if filename is not None:
        ET.SubElement(root, 'filename').text = filename

    source = ET.SubElement(root, 'source')
    ET.SubElement(source, 'database').text = 'Unknown'

    size = ET.SubElement(root, 'size')
    ET.SubElement(size, 'width').text = str(img_width)
    ET.SubElement(size, 'height').text = str(img_height)
    ET.SubElement(size, 'depth').text = str(img_depth)

    ET.SubElement(root, 'segmented').text = '0'

    for name, (xmin, ymin, xmax, ymax) in objects:
        obj = ET.SubElement(root, 'object')
        ET.SubElement(obj, 'name').text = name
        ET.SubElement(obj, 'pose').text = 'Unspecified'
        ET.SubElement(obj, 'truncated').text = '0'
        ET.SubElement(obj, 'difficult').text = '0'

        bndbox = ET.SubElement(obj, 'bndbox')
        ET.SubElement(bndbox, 'xmin').text = str(int(round(xmin)))
        ET.SubElement(bndbox, 'ymin').text = str(int(round(ymin)))
        ET.SubElement(bndbox, 'xmax').text = str(int(round(xmax)))
        ET.SubElement(bndbox, 'ymax').text = str(int(round(ymax)))

    xml_str = ET.tostring(root, encoding='utf-8')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent='  ')

    with open(xml_path, 'w', encoding='utf-8') as f:
        f.write(pretty_xml)


def rotate_dataset(
        input_img_dir: str,
        input_xml_dir: str,
        output_img_dir: str,
        output_xml_dir: str,
        angle_list: List[float],
        prefix: str = 'rotated_',
        skip_empty: bool = True
):
    """
    对数据集进行旋转增强（改进版）
    Args:
        input_img_dir: 输入图像目录
        input_xml_dir: 输入XML目录
        output_img_dir: 输出图像目录
        output_xml_dir: 输出XML目录
        angle_list: 可能的旋转角度列表
        prefix: 输出文件前缀
        skip_empty: 是否跳过旋转后没有有效边界框的图像
    """
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_xml_dir, exist_ok=True)

    img_files = [f for f in os.listdir(input_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    for img_file in img_files:
        img_path = os.path.join(input_img_dir, img_file)
        img = cv2.imread(img_path)
        if img is None:
            print(f"无法读取图像: {img_path}")
            continue

        xml_file = os.path.splitext(img_file)[0] + '.xml'
        xml_path = os.path.join(input_xml_dir, xml_file)

        if not os.path.exists(xml_path):
            print(f"未找到对应的XML文件: {xml_path}")
            continue

        width, height, depth, objects = parse_voc_xml(xml_path)

        if img.shape[1] != width or img.shape[0] != height:
            print(f"图像尺寸与XML不匹配: {img_path}")
            continue

        angle = random.choice(angle_list)
        bboxes = [bbox for _, bbox in objects]
        names = [name for name, _ in objects]

        rotated_img, rotated_bboxes = rotate_image_and_bbox(img, angle, bboxes)

        # 如果没有有效的边界框且设置为跳过，则跳过此图像
        if skip_empty and not rotated_bboxes:
            print(f"跳过 {img_file} (旋转后无有效边界框)")
            continue

        rotated_objects = list(zip(names[:len(rotated_bboxes)], rotated_bboxes))

        base_name = os.path.splitext(img_file)[0]
        output_img_name = f"{prefix}{base_name}_rot{int(angle)}.jpg"
        output_xml_name = f"{prefix}{base_name}_rot{int(angle)}.xml"

        output_img_path = os.path.join(output_img_dir, output_img_name)
        cv2.imwrite(output_img_path, rotated_img)

        output_xml_path = os.path.join(output_xml_dir, output_xml_name)
        create_voc_xml(
            output_xml_path,
            rotated_img.shape[1],
            rotated_img.shape[0],
            rotated_img.shape[2],
            rotated_objects,
            folder=os.path.basename(output_img_dir),
            filename=output_img_name
        )

        print(f"已处理: {img_file} -> 旋转角度: {angle}°, 边界框数: {len(rotated_bboxes)}")


if __name__ == '__main__':
    # 示例用法
    input_img_dir = r'C:\Users\Administrator\Desktop\555'
    input_xml_dir = r'C:\Users\Administrator\Desktop\555'
    output_img_dir =  r'C:\Users\Administrator\Desktop\555\rotated'
    output_xml_dir =  r'C:\Users\Administrator\Desktop\555\rotated'
    angle_list = [-30, -15, 15, 30, 45, 60, 90, 180]  # 可旋转的角

    rotate_dataset(
        input_img_dir=input_img_dir,
        input_xml_dir=input_xml_dir,
        output_img_dir=output_img_dir,
        output_xml_dir=output_xml_dir,
        angle_list=angle_list,
        prefix='rot_',
        skip_empty=True)
