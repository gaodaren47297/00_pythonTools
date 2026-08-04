import os
import xml.etree.ElementTree as ET
from xml.dom import minidom

import numpy as np
import tqdm


def convert_dronevehicle_to_voc(dronevehicle_xml_path, img_path,output_voc_path):



    # 解析原始XML
    tree = ET.parse(dronevehicle_xml_path)
    root = tree.getroot()

    # 创建VOC格式的XML结构
    annotation = ET.Element("annotation")

    # 添加文件夹和文件名
    folder = ET.SubElement(annotation, "folder")
    folder.text = "VOC2012"  # 可根据需要修改

    path = ET.SubElement(annotation, "path")
    path.text = root.find("path").text if root.find("path") else "unknown"
    filename = ET.SubElement(annotation, "filename")
    # filename.text = root.find("filename").text if root.find("filename") is not None else "unknown.jpg"
    filename.text = os.path.basename(dronevehicle_xml_path).rsplit(".",1)[0]+".jpg"


    # 添加源信息
    source = ET.SubElement(annotation, "source")
    database = ET.SubElement(source, "database")
    database.text = "DroneVehicle"

    # 添加图像尺寸信息
    size = ET.SubElement(annotation, "size")
    width = ET.SubElement(size, "width")
    height = ET.SubElement(size, "height")
    depth = ET.SubElement(size, "depth")

    size_info = root.find("size")
    if size_info is not None:
        width.text = size_info.find("width").text
        height.text = size_info.find("height").text
        depth.text = "3"  # 假设是RGB图像
    else:
        # 设置默认值或从图像中获取
        width.text = "1920"
        height.text = "1080"
        depth.text = "3"

    # 添加分割信息
    segmented = ET.SubElement(annotation, "segmented")
    if root.find("segmented"):
        segmented.text =root.find("segmented").text # 通常为0，除非有分割标注
    else:
        segmented.text ="0"

    # 转换每个对象
    for obj in root.findall("object"):
        #解析每个box的信息
        # DroneVehicle可能有不同的标签名，这里需要根据实际情况调整
        class_name = obj.find("name").text
        if class_name== "feright car":
            class_name="feright_car"
        pose_info=obj.find("pose").text if obj.find("pose") else "Unspecified"
        truncated_info=obj.find("truncated").text if obj.find("truncated") is not None else "0"
        difficult_info=obj.find("difficult").text if obj.find("difficult") is not None else "0"
        x=[]
        y=[]
        polygons=obj.findall("polygon")
        for polygon in polygons:
            x.append(int(polygon.find("x1").text))
            x.append(int(polygon.find("x2").text))
            x.append(int(polygon.find("x3").text))
            x.append(int(polygon.find("x4").text))

            y.append(int(polygon.find("y1").text))
            y.append(int(polygon.find("y2").text))
            y.append(int(polygon.find("y3").text))
            y.append(int(polygon.find("y4").text))

        for bnd in obj.findall("bndbox"):

        # if bnd.find("ymin"):
            y.append(int(bnd.find("ymin").text))
        # if polygon.find("ymax"):
            y.append(int(bnd.find("ymax").text))
        # if polygon.find("xmin"):
            x.append(int(bnd.find("xmin").text))
        # if polygon.find("xmax"):
            x.append(int(bnd.find("xmax").text))

        #没解析到x/y值时
        if len(x)==0:
            continue
        x=np.array(x)
        y=np.array(y)

        # 创建VOC对象
        voc_obj = ET.SubElement(annotation, "object")

        name = ET.SubElement(voc_obj, "name")
        name.text = class_name

        pose = ET.SubElement(voc_obj, "pose")
        pose.text = pose_info

        truncated = ET.SubElement(voc_obj, "truncated")
        truncated.text = truncated_info  # 根据实际情况调整

        difficult = ET.SubElement(voc_obj, "difficult")
        difficult.text = difficult_info  # 根据实际情况调整



        # 添加边界框
        voc_bndbox = ET.SubElement(voc_obj, "bndbox")
        # try:
        xmin = ET.SubElement(voc_bndbox, "xmin")
        # print(x)
        # print(dronevehicle_xml_path)
        xmin.text = str(max(x.min(),100))

        ymin = ET.SubElement(voc_bndbox, "ymin")
        ymin.text =str(max(y.min(),100))

        xmax = ET.SubElement(voc_bndbox, "xmax")
        xmax.text = str(min(x.max(),int(width.text)-100))

        ymax = ET.SubElement(voc_bndbox, "ymax")
        ymax.text =str(min(y.max(),int(height.text)-100))
        # except ValueError:
        #     print("ValueError:", ValueError, f"file path:{dronevehicle_xml_path}")


    # 美化输出XML
    rough_string = ET.tostring(annotation, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ")

    # 写入文件
    with open(output_voc_path, 'w') as f:
        f.write(pretty_xml)


# 批量转换
def batch_convert(input_dir,img_directory, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for xml_file in tqdm.tqdm(os.listdir(input_dir)):
        if xml_file.endswith(".xml"):
            input_path = os.path.join(input_dir, xml_file)
            output_path = os.path.join(output_dir, xml_file)
            img_path=os.path.join(img_directory, xml_file.rsplit(".",1)[0]+".jpg")
            convert_dronevehicle_to_voc(input_path,img_path, output_path)
            # print(f"Converted {xml_file} to VOC format")


if __name__ == '__main__':

    img_directory= fr"C:\Users\Administrator\Desktop\数据\DroneVihecle\test\testimg"
    input_directory=fr"C:\Users\Administrator\Desktop\数据\DroneVihecle\test\testlabel"
    output_directory =rf"C:\Users\Administrator\Desktop\数据\DroneVihecle\test\xmls"
    batch_convert(input_directory,img_directory, output_directory)