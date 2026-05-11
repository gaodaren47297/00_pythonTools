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


def resize_and_merge_images(image_paths, xml_paths, N, output_image_path, output_xml_path, min_size=5,target_width=960,
                            target_height=960, background_color=(114, 114, 114)):
    """
    合并N张图像到指定大小的画布，并更新标签文件，保持等比缩放，XML文件格式化换行。
    :param image_paths: 各个图像文件路径列表
    :param xml_paths: 各个xml标签文件路径列表
    :param target_width: 合并后图像的目标宽度
    :param target_height: 合并后图像的目标高度
    :param N: 合并图像的数量（如 4，9，16）
    :param output_image_path: 输出合并后的图像文件路径
    :param output_xml_path: 输出合并后的xml文件路径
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
    for idx, (image_path, xml_path) in enumerate(zip(image_paths, xml_paths)):

        try:
            image = cv2.imread(image_path)
        except Exception as e:
            print(f"{os.path.basename(image_path)}文件解析出错：",e)
            continue

        try:
            xml_tree = ET.parse(xml_path)
        except Exception as e:
            print(f"{os.path.basename(xml_path)}文件解析出错：",e)
            continue

        root = xml_tree.getroot()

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
        for object_elem in root.findall('object'):
            name = object_elem.find('name').text
            bndbox = object_elem.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            # 调整 box 坐标（等比缩放 + 偏移）
            xmin = int(xmin * box_ratio) + x_offset
            ymin = int(ymin * box_ratio) + y_offset
            xmax = int(xmax * box_ratio) + x_offset
            ymax = int(ymax * box_ratio) + y_offset

            #在1280*1280图中，短边小于N个像素的box，过滤掉--------------------------------
            if xmax-xmin<min_size or ymax-ymin<min_size:
                continue

            # 更新标签
            all_boxes.append({
                'name': name,
                'xmin': xmin,
                'ymin': ymin,
                'xmax': xmax,
                'ymax': ymax
            })


    if len(all_boxes) == 0:
        return

    # 保存合并后的大图
    cv2.imwrite(output_image_path, merged_image)

    # 创建新的xml文件
    merged_xml = etree.Element("annotation")
    folder_elem = etree.SubElement(merged_xml, "folder")
    folder_elem.text = "VOC"
    filename_elem = etree.SubElement(merged_xml, "filename")
    filename_elem.text = os.path.basename(output_xml_path)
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
        name_elem.text = box['name']
        bndbox_elem = etree.SubElement(object_elem, "bndbox")
        xmin_elem = etree.SubElement(bndbox_elem, "xmin")
        xmin_elem.text = str(box['xmin'])
        ymin_elem = etree.SubElement(bndbox_elem, "ymin")
        ymin_elem.text = str(box['ymin'])
        xmax_elem = etree.SubElement(bndbox_elem, "xmax")
        xmax_elem.text = str(box['xmax'])
        ymax_elem = etree.SubElement(bndbox_elem, "ymax")
        ymax_elem.text = str(box['ymax'])

    # 保存合并后的xml文件，并换行
    tree = etree.ElementTree(merged_xml)
    tree.write(output_xml_path, pretty_print=True)

def main():
    img_dir = fr"C:\Users\13777\Desktop\2472RGB\2472_target\images"
    xml_dir =img_dir.replace("images", "xmls")
    save_dir =img_dir.replace("\images", "")  # 合并后的数据保存路径
    num_per_image = [16,9,4]  # 随机选择几张图/home/gp/0workspace/01project/CSY2472/project_gai/imgsmerged/train片合并成一张
    min_size=3   # box的尺寸下线，小于该尺寸就会被过滤掉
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
        xml_path = [os.path.join(xml_dir, os.path.basename(img).rsplit('.')[0] + ".xml") for img in img_path]

        img_save_name = f"merge{nums_merged[i]}_{str(i).zfill(5)}.jpg"
        xml_save_name = f"merge{nums_merged[i]}_{str(i).zfill(5)}.xml"
        dir_=''
        if "val" in img_dir:
            dir_ = "val"
        elif "train" in img_dir:
            dir_ = "train"
        elif "test" in img_dir:
            dir_ = "test"

        img_savedir = os.path.join(save_dir, "imgsmerged", dir_)
        xml_savedir = os.path.join(save_dir, "xmlsmerged", dir_)
        os.makedirs(img_savedir, exist_ok=True)
        os.makedirs(xml_savedir, exist_ok=True)
        imgsave_path = os.path.join(img_savedir, img_save_name)
        xmlsave_path = os.path.join(xml_savedir, xml_save_name)


        resize_and_merge_images(img_path, xml_path, N=nums_merged[i], output_image_path=imgsave_path,
                                output_xml_path=xmlsave_path,target_width=target_size,target_height=target_size,min_size=min_size)
        print(f"merge {i} done")

if __name__ == '__main__':
    main()
