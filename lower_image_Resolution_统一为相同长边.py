import os
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple, Optional
import argparse
import numpy as np


class ImageLabelProcessor:
    def __init__(self, target_long_edge: int, min_short_edge: int = 5,
                 allowed_classes: Optional[List[str]] = None):
        """
        初始化图像标签处理器

        Args:
            target_long_edge: 目标长边尺寸
            min_short_edge: 最小短边尺寸，小于此值的框将被过滤
            allowed_classes: 允许的类别列表，如果为None则保留所有类别
        """
        self.target_long_edge = target_long_edge
        self.min_short_edge = min_short_edge
        self.allowed_classes = allowed_classes if allowed_classes else []

    def process_image(self, image_path: str, output_image_path: str) -> Tuple[Optional[np.ndarray], float]:
        """
        处理图像：读取、缩放并保存

        Args:
            image_path: 输入图像路径
            output_image_path: 输出图像路径

        Returns:
            Tuple[缩放后的图像, 缩放比例] 或 (None, 0) 如果处理失败
        """
        try:
            # 读取图像
            img = cv2.imread(image_path)
            if img is None:
                print(f"无法读取图像: {image_path}")
                return None, 0

            # 获取原始尺寸
            h, w = img.shape[:2]
            long_edge = max(w, h)

            # 计算缩放比例
            scale = self.target_long_edge / long_edge

            # 计算新尺寸
            new_w = int(w * scale)
            new_h = int(h * scale)

            # 缩放图像
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=interp)
            resized_img = cv2.resize(img, (new_w, new_h), )

            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_image_path), exist_ok=True)

            # 保存图像
            cv2.imwrite(output_image_path, resized_img)

            return resized_img, scale

        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None, 0

    def process_yolo_label(self, label_path: str, scale: float,
                           output_label_path: str) -> bool:
        """
        处理YOLO格式标签文件

        Args:
            label_path: 输入标签文件路径
            scale: 缩放比例
            output_label_path: 输出标签文件路径

        Returns:
            bool: 是否成功处理并保存了标签（如果有有效框）
        """
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()

            valid_boxes = []

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                # 解析YOLO格式
                class_id = parts[0]
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                # 类别过滤
                if self.allowed_classes and class_id not in self.allowed_classes:
                    continue

                # 缩放边界框
                scaled_width = width * scale
                scaled_height = height * scale

                # 短边过滤
                if min(scaled_width, scaled_height) < self.min_short_edge:
                    continue

                # 更新坐标（YOLO格式已经是相对坐标，只需缩放宽高）
                valid_boxes.append(f"{class_id} {x_center} {y_center} {scaled_width} {scaled_height}\n")

            # 如果没有有效框，不保存标签
            if not valid_boxes:
                return False

            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_label_path), exist_ok=True)

            # 保存标签文件
            with open(output_label_path, 'w') as f:
                f.writelines(valid_boxes)

            return True

        except Exception as e:
            print(f"处理YOLO标签 {label_path} 时出错: {e}")
            return False

    def process_voc_label(self, label_path: str, scale: float,
                          output_label_path: str) -> bool:
        """
        处理VOC格式标签文件

        Args:
            label_path: 输入标签文件路径
            scale: 缩放比例
            output_label_path: 输出标签文件路径

        Returns:
            bool: 是否成功处理并保存了标签（如果有有效框）
        """
        try:
            tree = ET.parse(label_path)
            root = tree.getroot()

            # 获取图像尺寸信息
            size_elem = root.find('size')
            if size_elem is not None:
                width_elem = size_elem.find('width')
                height_elem = size_elem.find('height')
                if width_elem is not None and height_elem is not None:
                    width_elem.text = str(int(float(width_elem.text) * scale))
                    height_elem.text = str(int(float(height_elem.text) * scale))

            # 处理所有object元素
            objects_to_remove = []
            for obj in root.findall('object'):
                # 类别过滤
                class_elem = obj.find('name')
                if class_elem is None:
                    objects_to_remove.append(obj)
                    continue

                if self.allowed_classes and class_elem.text not in self.allowed_classes:
                    objects_to_remove.append(obj)
                    continue

                # 处理边界框
                bndbox = obj.find('bndbox')
                if bndbox is None:
                    objects_to_remove.append(obj)
                    continue

                xmin_elem = bndbox.find('xmin')
                ymin_elem = bndbox.find('ymin')
                xmax_elem = bndbox.find('xmax')
                ymax_elem = bndbox.find('ymax')

                if not all([xmin_elem, ymin_elem, xmax_elem, ymax_elem]):
                    objects_to_remove.append(obj)
                    continue

                # 缩放坐标
                xmin = float(xmin_elem.text) * scale
                ymin = float(ymin_elem.text) * scale
                xmax = float(xmax_elem.text) * scale
                ymax = float(ymax_elem.text) * scale

                # 更新坐标
                xmin_elem.text = str(int(xmin))
                ymin_elem.text = str(int(ymin))
                xmax_elem.text = str(int(xmax))
                ymax_elem.text = str(int(ymax))

                # 短边过滤
                box_width = xmax - xmin
                box_height = ymax - ymin
                if min(box_width, box_height) < self.min_short_edge:
                    objects_to_remove.append(obj)

            # 移除无效的对象
            for obj in objects_to_remove:
                root.remove(obj)

            # 检查是否还有有效的对象
            if len(root.findall('object')) == 0:
                return False

            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_label_path), exist_ok=True)

            # 保存XML文件
            tree.write(output_label_path, encoding='utf-8')

            return True

        except Exception as e:
            print(f"处理VOC标签 {label_path} 时出错: {e}")
            return False

    def process_single_pair(self, image_path: str, label_path: Optional[str],
                            output_image_path: str,
                            output_label_path: Optional[str] = None) -> bool:
        """
        处理单张图像；若提供标签路径则同步处理标签。

        Args:
            image_path: 输入图像路径
            label_path: 输入标签路径，为 None 时仅处理图像
            output_image_path: 输出图像路径
            output_label_path: 输出标签路径，仅在处理标签时需要

        Returns:
            bool: 是否成功处理并保存了文件
        """
        # 处理图像
        resized_img, scale = self.process_image(image_path, output_image_path)
        if resized_img is None:
            return False

        # 仅处理图像
        if label_path is None:
            return True

        # 确定标签格式并处理
        label_ext = os.path.splitext(label_path)[1].lower()
        label_saved = False

        if label_ext == '.txt':
            label_saved = self.process_yolo_label(label_path, scale, output_label_path)
        elif label_ext == '.xml':
            label_saved = self.process_voc_label(label_path, scale, output_label_path)
        else:
            print(f"不支持的标签格式: {label_ext}")
            return False

        # 如果没有保存标签，删除对应的图像
        if not label_saved:
            if os.path.exists(output_image_path):
                os.remove(output_image_path)
            return False

        return True


IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']


def find_images(input_image_dir: str) -> List[str]:
    """查找目录下所有图像文件。"""
    images = []
    for image_ext in IMAGE_EXTENSIONS:
        for image_path in Path(input_image_dir).rglob(f'*{image_ext}'):
            images.append(str(image_path))
    return images


def find_matching_files(input_image_dir: str, input_label_dir: str) -> List[Tuple[str, str]]:
    """
    查找匹配的图像和标签文件对

    Returns:
        List[Tuple[图像路径, 标签路径]]
    """
    matched_pairs = []

    # 扫描图像目录
    for image_path in find_images(input_image_dir):
        stem = Path(image_path).stem

        # 在标签目录中查找匹配的文件
        possible_label_paths = [
            Path(input_label_dir) / f"{stem}.txt",
            Path(input_label_dir) / f"{stem}.xml",
            Path(input_label_dir) / f"{Path(image_path).parent.name}" / f"{stem}.txt",
            Path(input_label_dir) / f"{Path(image_path).parent.name}" / f"{stem}.xml"
        ]

        label_path = None
        for possible_path in possible_label_paths:
            if possible_path.exists():
                label_path = str(possible_path)
                break

        if label_path:
            matched_pairs.append((image_path, label_path))
        else:
            print(f"警告: 未找到 {stem} 的标签文件")

    return matched_pairs


def main():
    target_long_edge=960     #图形的长边尺寸
    min_short_edge=3  #box 短边下限
    allowed_classes= None   #None时，不做筛选； ['vehicle']

    # 标签目录为 None 时仅做图像分辨率处理；指定路径时同步处理标签
    input_image_dir=r'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/images'
    output_image_dir=input_image_dir[:-3]+f"_{960}_LINEAR"
    input_label_dir=None
    output_label_dir=None
    # input_label_dir=r'/home/gaoping/桌面/ZZY/cut_data20250116/test/xmls'
    # output_label_dir=r'/home/gaoping/桌面/ZZY/cut_data20250116/lower_640/test/xmls'

    parser = argparse.ArgumentParser(description='处理图像和标签文件的缩放、过滤和筛选')
    parser.add_argument('--input_image_dir', default=input_image_dir,type=str, help='输入图像目录')
    parser.add_argument('--input_label_dir', default=input_label_dir,type=str, help='输入标签目录，为None时仅处理图像')
    parser.add_argument('--output_image_dir',default=output_image_dir, type=str, help='输出图像目录')
    parser.add_argument('--output_label_dir', default=output_label_dir,type=str, help='输出标签目录，仅在处理标签时需要')
    parser.add_argument('--target_long_edge', default=target_long_edge,type=int,  help='目标长边尺寸')
    parser.add_argument('--min_short_edge', type=int, default=min_short_edge, help='最小短边尺寸，默认5像素')
    parser.add_argument('--allowed_classes', default=allowed_classes,nargs='*', help='允许的类别列表，用空格分隔')
    parser.add_argument('--copy_structure', action='store_true', help='保持输入目录结构')

    args = parser.parse_args()

    process_labels = args.input_label_dir is not None

    # 创建输出目录
    os.makedirs(args.output_image_dir, exist_ok=True)
    if process_labels:
        if args.output_label_dir is None:
            print("错误: 指定了输入标签目录时，必须同时指定输出标签目录")
            return
        os.makedirs(args.output_label_dir, exist_ok=True)

    # 初始化处理器
    processor = ImageLabelProcessor(
        target_long_edge=args.target_long_edge,
        min_short_edge=args.min_short_edge,
        allowed_classes=args.allowed_classes
    )

    processed_count = 0
    skipped_count = 0

    if process_labels:
        matched_pairs = find_matching_files(args.input_image_dir, args.input_label_dir)
        if not matched_pairs:
            print("未找到匹配的图像和标签文件对")
            return

        print(f"找到 {len(matched_pairs)} 对图像和标签文件")

        for image_path, label_path in matched_pairs:
            if args.copy_structure:
                image_rel_path = os.path.relpath(image_path, args.input_image_dir)
                label_rel_path = os.path.relpath(label_path, args.input_label_dir)
                output_image_path = os.path.join(args.output_image_dir, image_rel_path)
                output_label_path = os.path.join(args.output_label_dir, label_rel_path)
            else:
                output_image_path = os.path.join(args.output_image_dir, os.path.basename(image_path))
                output_label_path = os.path.join(args.output_label_dir, os.path.basename(label_path))

            success = processor.process_single_pair(
                image_path, label_path,
                output_image_path, output_label_path
            )

            if success:
                processed_count += 1
                print(f"成功处理: {os.path.basename(image_path)}")
            else:
                skipped_count += 1
                print(f"跳过: {os.path.basename(image_path)} (无有效边界框)")

        print(f"\n处理完成！")
        print(f"成功处理: {processed_count} 对文件")
        print(f"跳过: {skipped_count} 对文件")
    else:
        images = find_images(args.input_image_dir)
        if not images:
            print("未找到图像文件")
            return

        print(f"找到 {len(images)} 张图像（仅处理分辨率）")

        for image_path in images:
            if args.copy_structure:
                image_rel_path = os.path.relpath(image_path, args.input_image_dir)
                output_image_path = os.path.join(args.output_image_dir, image_rel_path)
            else:
                output_image_path = os.path.join(args.output_image_dir, os.path.basename(image_path))

            success = processor.process_single_pair(
                image_path, None, output_image_path, None
            )

            if success:
                processed_count += 1
                print(f"成功处理: {os.path.basename(image_path)}")
            else:
                skipped_count += 1
                print(f"跳过: {os.path.basename(image_path)} (图像处理失败)")

        print(f"\n处理完成！")
        print(f"成功处理: {processed_count} 张图像")
        print(f"跳过: {skipped_count} 张图像")


if __name__ == "__main__":
    main()
