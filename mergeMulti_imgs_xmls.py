import random

import cv2
import numpy as np
import os
from lxml import etree

import cv2
import numpy as np
from lxml import etree
from sympy.codegen.ast import continue_
from tqdm import tqdm

import cv2
import numpy as np
import xml.etree.ElementTree as ET


def read_yolo_txt(txt_path):
    """读取 yolo 标签: class cx cy w h (normalized)."""
    labels = []
    if not os.path.exists(txt_path):
        return labels
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            labels.append((cls, cx, cy, w, h))
    return labels


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    xmin = (cx - w / 2.0) * img_w
    ymin = (cy - h / 2.0) * img_h
    xmax = (cx + w / 2.0) * img_w
    ymax = (cy + h / 2.0) * img_h
    return xmin, ymin, xmax, ymax


def xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    bw = max(0.0, xmax - xmin)
    bh = max(0.0, ymax - ymin)
    cx = xmin + bw / 2.0
    cy = ymin + bh / 2.0
    return cx / img_w, cy / img_h, bw / img_w, bh / img_h


def save_merged_voc(output_xml_path, output_image_path, all_boxes, target_width, target_height):
    """保存 VOC XML 标签。"""
    merged_xml = etree.Element("annotation")
    folder_elem = etree.SubElement(merged_xml, "folder")
    folder_elem.text = "VOC"
    filename_elem = etree.SubElement(merged_xml, "filename")
    filename_elem.text = os.path.basename(output_image_path)
    source_elem = etree.SubElement(merged_xml, "source")
    database_elem = etree.SubElement(source_elem, "Database")
    database_elem.text = "Unknown"
    annotation_elem = etree.SubElement(source_elem, "annotation")
    annotation_elem.text = "Unknown"
    size_elem = etree.SubElement(merged_xml, "size")
    width_elem = etree.SubElement(size_elem, "width")
    width_elem.text = str(target_width)
    height_elem = etree.SubElement(size_elem, "height")
    height_elem.text = str(target_height)
    segmented_elem = etree.SubElement(merged_xml, "segmented")
    segmented_elem.text = "0"

    for box in all_boxes:
        object_elem = etree.SubElement(merged_xml, "object")
        name_elem = etree.SubElement(object_elem, "name")
        name_elem.text = str(box['label'])
        bndbox_elem = etree.SubElement(object_elem, "bndbox")
        xmin_elem = etree.SubElement(bndbox_elem, "xmin")
        xmin_elem.text = str(int(round(box['xmin'])))
        ymin_elem = etree.SubElement(bndbox_elem, "ymin")
        ymin_elem.text = str(int(round(box['ymin'])))
        xmax_elem = etree.SubElement(bndbox_elem, "xmax")
        xmax_elem.text = str(int(round(box['xmax'])))
        ymax_elem = etree.SubElement(bndbox_elem, "ymax")
        ymax_elem.text = str(int(round(box['ymax'])))

    tree = etree.ElementTree(merged_xml)
    tree.write(output_xml_path, pretty_print=True)


def save_merged_yolo(output_txt_path, all_boxes, target_width, target_height):
    """保存 YOLO TXT 标签。"""
    lines = []
    for box in all_boxes:
        cls = int(box["label"])
        cx, cy, bw, bh = xyxy_to_yolo(
            box["xmin"], box["ymin"], box["xmax"], box["ymax"], target_width, target_height
        )
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def resize_and_merge_images(image_paths, label_paths, N, output_image_path, output_label_path, min_size=5, target_width=960,
                            target_height=960, background_color=(114, 114, 114), label_format="voc"):
    """
    合并N张图像到指定大小的画布，并更新标签文件，保持等比缩放，XML文件格式化换行。
    :param image_paths: 各个图像文件路径列表
    :param label_paths: 各个标签文件路径列表（xml 或 txt）
    :param target_width: 合并后图像的目标宽度
    :param target_height: 合并后图像的目标高度
    :param N: 合并图像的数量（如 4，9，16）
    :param output_image_path: 输出合并后的图像文件路径
    :param output_label_path: 输出合并后的标签文件路径
    :param background_color: 背景填充颜色 (B, G, R)
    """
    # 假设合并后图像为一个 N x N 格局
    grid_size = int(N ** 0.5)  # 例如 N=16，grid_size=4


    # 创建合并后的图像，背景色填充
    merged_image = np.full((target_height, target_width, 3), background_color, dtype=np.uint8)
    # background_image = cv2.imread(fr'C:\Users\Administrator\Desktop\0819\single_car\background.png')    #指定一张图片作为背景
    # merged_image=cv2.resize(background_image, (target_width, target_height))


    # 合并图片和调整坐标
    all_boxes = []
    for idx, (image_path, label_path) in enumerate(zip(image_paths, label_paths)):

        try:
            image = cv2.imread(image_path)
        except Exception as e:
            print(f"{os.path.basename(image_path)}文件解析出错：",e)
            continue
        if image is None: 
            print(f"{os.path.basename(image_path)}读取失败。")
            continue

            
        if label_format.lower() == "voc":
            try:
                xml_tree = ET.parse(label_path)
                root = xml_tree.getroot()
            except Exception as e:
                print(f"{os.path.basename(label_path)}文件解析出错：", e)
                continue
            raw_boxes = []
            for object_elem in root.findall('object'):
                name = object_elem.find('name').text
                bndbox = object_elem.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)
                raw_boxes.append((name, xmin, ymin, xmax, ymax))
        elif label_format.lower() == "yolo":
            yolo_labels = read_yolo_txt(label_path)
            raw_boxes = []
            for cls, cx, cy, bw, bh in yolo_labels:
                xmin, ymin, xmax, ymax = yolo_to_xyxy(cx, cy, bw, bh, image.shape[1], image.shape[0])
                raw_boxes.append((cls, xmin, ymin, xmax, ymax))
        else:
            raise ValueError("label_format must be 'voc' or 'yolo'")

        # 计算目标缩放比例，保持等比缩放
        if image is None:
            print('')

        image_width, image_height = image.shape[1], image.shape[0]
        wide_aspect_ratio = target_width / grid_size / image_width
        high_aspect_ratio = target_height / grid_size / image_height
        box_ratio = 0
        if wide_aspect_ratio <= high_aspect_ratio:
            new_width = int(image_width * wide_aspect_ratio)
            new_height = int(image_height * wide_aspect_ratio)
            box_ratio = wide_aspect_ratio
        else:
            new_width = int(image_width * high_aspect_ratio)
            new_height = int(image_height * high_aspect_ratio)
            box_ratio = high_aspect_ratio



        # 缩放图像
        resized_image = cv2.resize(image, (new_width, new_height))

        # 计算当前图像应该放置的位置
        row = idx // grid_size
        col = idx % grid_size
        x_offset = col * (target_width // grid_size)
        y_offset = row * (target_height // grid_size)

        # 将图像放置到合并后的图像中
        merged_image[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized_image

        # 处理每个图像的标签
        for label, xmin, ymin, xmax, ymax in raw_boxes:

            # 调整 box 坐标（等比缩放 + 偏移）
            xmin = float(xmin * box_ratio) + x_offset
            ymin = float(ymin * box_ratio) + y_offset
            xmax = float(xmax * box_ratio) + x_offset
            ymax = float(ymax * box_ratio) + y_offset

            #在1280*1280图中，短边小于N个像素的box，过滤掉--------------------------------
            if xmax - xmin < min_size or ymax - ymin < min_size:
                continue

            # 更新标签
            all_boxes.append({
                'label': label,
                'xmin': xmin,
                'ymin': ymin,
                'xmax': xmax,
                'ymax': ymax
            })


    if len(all_boxes) == 0:
        return

    # 保存合并后的大图
    cv2.imwrite(output_image_path, merged_image)

    if label_format.lower() == "voc":
        save_merged_voc(output_label_path, output_image_path, all_boxes, target_width, target_height)
    else:
        save_merged_yolo(output_label_path, all_boxes, target_width, target_height)

def main():

    label_format = "yolo"  # "voc" 或 "yolo"
    img_dir = fr"D:\2472_shootTarget\0729new\target_20260729ok\val\images"
    label_dir = img_dir.replace("images", "xmls" if label_format == "voc" else "labels")
    save_dir =img_dir.replace("val\images","images_merge") # 合并后的数据保存路径
    save_dir =fr"D:\2472_shootTarget\0729new\target_20260729ok"
    num_per_image = [4,9]  # 随机选择几张图/home/gp/0workspace/01project/CSY2472/project_gai/imgsmerged/train片合并成一张
    min_size=5   # box的尺寸下线，小于该尺寸就会被过滤掉
    target_size=640   #合并图的尺寸

    img_paths = [os.path.join(img_dir, img_name) for img_name in os.listdir(img_dir)]
    # 随机打乱顺序
    random.shuffle(img_paths)
    # xml_paths = [os.path.join(xml_dir, xml_name) for xml_name in os.listdir(xml_dir)]
    count=0
    total = len(img_paths)
    nums_merged=[]
    #随机获得每次拼接的数量
    while count<=total:
        num = random.choice(num_per_image, )  # 随机选择合并的数量
        count+=num
        nums_merged.append(num)

    start=0
    end=0
    for i in range(len(nums_merged)):
        start = end
        end=end+nums_merged[i]
        img_path = img_paths[start:end]   #根据索引获取拼接的图片路径
        label_ext = ".xml" if label_format == "voc" else ".txt"
        label_path = [os.path.join(label_dir, os.path.basename(img).rsplit('.', 1)[0] + label_ext) for img in img_path]

        img_save_name = f"merge{nums_merged[i]}_{str(i).zfill(5)}.jpg"
        label_save_name = f"merge{nums_merged[i]}_{str(i).zfill(5)}{label_ext}"
        dir_=''
        if "val" in img_dir:
            dir_ = "val"
        elif "train" in img_dir:
            dir_ = "train"
        elif "test" in img_dir:
            dir_ = "test"

        img_savedir = os.path.join(save_dir, "images_merged", dir_)
        label_savedir = os.path.join(save_dir, "xmls_merged" if label_format == "voc" else "labels_merged", dir_)
        os.makedirs(img_savedir, exist_ok=True)
        os.makedirs(label_savedir, exist_ok=True)
        imgsave_path = os.path.join(img_savedir, img_save_name)
        labelsave_path = os.path.join(label_savedir, label_save_name)


        resize_and_merge_images(img_path, label_path, N=nums_merged[i], output_image_path=imgsave_path,
                                output_label_path=labelsave_path, target_width=target_size, target_height=target_size,
                                min_size=min_size, label_format=label_format)
        print(f"merge {i} done")

if __name__ == '__main__':
    main()
