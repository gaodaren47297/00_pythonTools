import random

import cv2
import numpy as np
import os
from lxml import etree

import cv2
import numpy as np
from lxml import etree
from tqdm import tqdm

import cv2
import numpy as np
from lxml import etree


def resize_and_merge_images(image_paths, xml_paths, N, output_image_path, output_xml_path,scale, target_width=960,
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

    if len(background_color)!=3 and os.path.isfile(background_color):
        background_image = cv2.imread(background_color)    #指定一张图片作为背景

    if len(background_color)!=3 and isinstance(background_color[0], int):
        background_image = np.full((target_height, target_width, 3), background_color, dtype=np.uint8)

    merged_image=cv2.resize(background_image, (target_width, target_height))


    # 合并图片和调整坐标
    all_boxes = []


    index_used=[]

    indexes=[]
    for colid in range(grid_size):
        for rowid in range(grid_size):

            indexes.append((rowid, colid))

    for i,(image_path, xml_path) in enumerate(zip(image_paths, xml_paths)):

        # while True:
        #     # 每次随机产生一个位置索引
        #     colid = random.randint(0, grid_size-1)
        #     rowid = random.randint(0, grid_size-1)
        #     if (rowid,colid) in index_used:   #已经用过了，重新索取
        #         continue
        #     break

        rowid,colid=indexes[i]
        colid
        try:
            image = cv2.imread(image_path)
        except Exception as e:
            print(f"{os.path.basename(image_path)}文件解析出错：",e)
            continue

        try:
            xml_tree = etree.parse(xml_path)
        except Exception as e:
            print(f"{os.path.basename(xml_path)}文件解析出错：",e)
            continue

        root = xml_tree.getroot()

        # 计算目标缩放比例，保持等比缩放
        if image is None:
            print('图形读取失败：',image_path)
        h,w,_ = image.shape


        new_width=int(w / scale)
        new_height=int(h / scale)
        resized_image = cv2.resize(image, (new_width, new_height))


        # 计算当前图像应该放置的位置
        x_offset = rowid * (target_width // grid_size)
        y_offset = colid * (target_height // grid_size)

        # 将图像放置到合并后的图像中
        if resized_image.shape==(0,12,3):
            print('')
        merged_image[y_offset:y_offset + new_height, x_offset:x_offset + new_width,:] = resized_image

        # 处理每个图像的标签
        for object_elem in root.findall('object'):
            name = object_elem.find('name').text
            bndbox = object_elem.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            # 调整 box 坐标（等比缩放 + 偏移）
            xmin = int(xmin /scale) + x_offset
            ymin = int(ymin /scale) + y_offset
            xmax = int(xmax /scale) + x_offset
            ymax = int(ymax / scale) + y_offset

            #在1280*1280图中，短边小于N个像素的box，过滤掉--------------------------------
            if xmax-xmin<3 or ymax-ymin<3:
                continue

            # 更新标签
            all_boxes.append({
                'name': name,
                'xmin': xmin,
                'ymin': ymin,
                'xmax': xmax,
                'ymax': ymax
            })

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
    img_dir = fr"F:\01project\tiny_target_detect\data_person_car\single_car_V3\imgs"
    xml_dir = fr"F:\01project\tiny_target_detect\data_person_car\single_car_V3\xmls"
    save_dir = fr"F:\01project\tiny_target_detect\data_person_car\single_car_V3\building"

    img_dir = fr"F:\01project\tiny_target_detect\data_person_car\single_car_V2\short_edge_12\images"
    xml_dir = fr"F:\01project\tiny_target_detect\data_person_car\single_car_V2\short_edge_12\xmls"
    save_dir = fr"F:\01project\tiny_target_detect\data_person_car\single_car_V2\sky"



    num_per_image = [900]  # 一张图分成多少个格子数    #单个格子的尺寸要大于box最长边的像素

    scale =1 # box的缩小比例
    background_color=fr"F:\01project\tiny_target_detect\data_person_car\background\sky2.jpg"      #sky2.jpg    grass2.png    building.png

    img_paths = [os.path.join(img_dir, img_name) for img_name in os.listdir(img_dir) if img_name.endswith(('.jpg','.jpeg','.png'))]
    # 随机打乱顺序
    # random.shuffle(img_paths)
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
        xml_path = [os.path.join(xml_dir, os.path.basename(img).split('.')[0] + ".xml") for img in img_path]

        img_name = f"merge{nums_merged[i]}_decre{scale}_{str(i).zfill(5)}.jpg"
        xml_name = f"merge{nums_merged[i]}_decre{scale}_{str(i).zfill(5)}.xml"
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
        imgsave_path = os.path.join(img_savedir, img_name)
        xmlsave_path = os.path.join(xml_savedir, xml_name)


        resize_and_merge_images(img_path, xml_path, N=nums_merged[i], output_image_path=imgsave_path,
                                output_xml_path=xmlsave_path,scale=scale,target_width=960,
                            target_height=960,background_color=background_color)
        print(f"merge {i} done")

if __name__ == '__main__':
    main()