import json
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def convert_flir2_to_voc(json_path, output_dir, class_mapping=None):
    """
    将FLIR_2格式的JSON标注转换为VOC格式的XML文件

    Args:
        json_path: FLIR_2 JSON标注文件路径
        output_dir: 输出VOC XML文件的目录
        class_mapping: 可选，类别映射字典，将FLIR类别映射到VOC标准类别
    """
    # 默认类别映射（FLIR_2中常见的类别）
    default_mapping = {
        "person": "person",
        "car": "car",
        "truck": "truck",
        "bus": "bus",
        "bicycle": "bicycle",
        "motorcycle": "motorcycle"
    }

    if class_mapping is None:
        class_mapping = default_mapping

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 读取JSON文件
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 处理每张图片
    for image in data.get("images", []):
        image_id = image.get("id")
        file_name = image.get("file_name")
        if "data/" in file_name:
            file_name = file_name.replace("data/", "")

        # 跳过没有文件名的图片
        if not file_name:
            continue

        # 构建XML结构
        annotation = ET.Element("annotation")

        # folder
        folder = ET.SubElement(annotation, "folder")
        folder.text = "VOC2012"

        # filename
        filename = ET.SubElement(annotation, "filename")
        filename.text = file_name

        # source
        source = ET.SubElement(annotation, "source")
        database = ET.SubElement(source, "database")
        database.text = "FLIR_2 Database"
        annotation_source = ET.SubElement(source, "annotation")
        annotation_source.text = "FLIR_2"
        image_source = ET.SubElement(source, "image")
        image_source.text = "FLIR"

        # size
        size = ET.SubElement(annotation, "size")
        width_elem = ET.SubElement(size, "width")
        height_elem = ET.SubElement(size, "height")
        depth_elem = ET.SubElement(size, "depth")

        # 获取图片尺寸（优先使用FLIR中的width/height，如果没有则尝试从annotations中推断）
        width = image.get("width", 640)
        height = image.get("height", 512)
        depth = image.get("depth", 3)

        width_elem.text = str(width)
        height_elem.text = str(height)
        depth_elem.text = str(depth)

        # segmented
        segmented = ET.SubElement(annotation, "segmented")
        segmented.text = "0"

        # 获取该图片的所有标注
        image_annotations = [ann for ann in data.get("annotations", [])
                             if ann.get("image_id") == image_id]

        # 添加每个目标对象
        for ann in image_annotations:
            # 跳过iscrowd为1的标注
            if ann.get("iscrowd", 0) == 1:
                continue

            category_id = ann.get("category_id")
            bbox = ann.get("bbox", [])

            # 确保bbox有效
            if len(bbox) != 4:
                continue

            # 获取类别名称
            # 查找类别信息
            category_name = None
            for cat in data.get("categories", []):
                if cat.get("id") == category_id:
                    category_name = cat.get("name", "unknown")
                    break

            # 如果找不到类别信息，使用默认值
            if category_name is None:
                category_name = "unknown"

            # 映射类别名称到VOC标准类别
            voc_category = class_mapping.get(category_name, category_name)

            # 创建object元素
            obj = ET.SubElement(annotation, "object")

            name_elem = ET.SubElement(obj, "name")
            name_elem.text = voc_category

            pose = ET.SubElement(obj, "pose")
            pose.text = "Unspecified"

            truncated = ET.SubElement(obj, "truncated")
            truncated.text = "0"

            difficult = ET.SubElement(obj, "difficult")
            difficult.text = "0"

            # bndbox
            bndbox = ET.SubElement(obj, "bndbox")

            # VOC格式坐标: [xmin, ymin, width, height]
            xmin, ymin, w, h = bbox

            # 确保坐标有效
            if xmin < 0: xmin = 0
            if ymin < 0: ymin = 0
            if xmin + w > width: w = width - xmin
            if ymin + h > height: h = height - ymin

            # 转换为VOC格式的坐标: [xmin, ymin, xmax, ymax]
            xmin_int = int(xmin)
            ymin_int = int(ymin)
            xmax_int = int(xmin + w)
            ymax_int = int(ymin + h)

            xmin_elem = ET.SubElement(bndbox, "xmin")
            xmin_elem.text = str(xmin_int)

            ymin_elem = ET.SubElement(bndbox, "ymin")
            ymin_elem.text = str(ymin_int)

            xmax_elem = ET.SubElement(bndbox, "xmax")
            xmax_elem.text = str(xmax_int)

            ymax_elem = ET.SubElement(bndbox, "ymax")
            ymax_elem.text = str(ymax_int)

        # 生成XML文件
        xml_filename = os.path.splitext(file_name)[0] + ".xml"
        xml_path = os.path.join(output_dir, xml_filename)

        # 美化XML输出
        xml_str = ET.tostring(annotation, encoding='unicode')
        dom = minidom.parseString(xml_str)
        pretty_xml = dom.toprettyxml(indent="  ")

        # 写入文件
        with open(xml_path, 'w') as f:
            f.write(pretty_xml)


# 使用示例
if __name__ == "__main__":

    json_file=fr"C:\Users\13777\Desktop\2472_shootTarget\FLIR_2\images_thermal_val\coco.json"
    images_folder=fr'C:\Users\13777\Desktop\2472_shootTarget\FLIR_2\images_thermal_val\images'
    labels_folder=fr"C:\Users\13777\Desktop\2472_shootTarget\FLIR_2\images_thermal_val"

    # FLIR_2 JSON文件路径
    json_file =fr"C:\Users\13777\Desktop\2472_shootTarget\FLIR_2\images_thermal_train\coco.json"  # 请替换为实际路径

    # 输出目录
    output_directory = fr"C:\Users\13777\Desktop\2472_shootTarget\FLIR_2\images_thermal_train\xmls"

    # 可选：自定义类别映射
    custom_mapping = {
        "person": "person",
        "bike": "bike",
        "car": "car",
        "motor": "motor",
        "bus": "bus",
        "truck": "truck",
        "light": "light",
        "hydrant": "hydrant",
        "sign": "sign",
        "skateboard": "skateboard",
        "stroller": "stroller",
        "other vehicle": "other vehicle"
    }

    # 执行转换
    print("开始转换FLIR_2 JSON到VOC XML格式...")
    convert_flir2_to_voc(json_file, output_directory, class_mapping=custom_mapping)
    print(f"转换完成！XML文件已保存到: {output_directory}")