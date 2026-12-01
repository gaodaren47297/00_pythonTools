import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET



def draw_bounding_boxes(image_path, xml_path, class_names, colors, alpha=0.5):
    """
    读取图像和对应的XML文件，在图像上绘制带透明度的边界框和标签
    :param image_path: 图像文件路径
    :param xml_path: XML标签文件路径
    :param class_names: 类别名称列表
    :param colors: 每个类别的BGR颜色
    :param alpha: 透明度（0.0 ~ 1.0）
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法读取图像: {image_path}")
        return

    # 复制图像用于叠加（保持原图不变）
    overlay = image.copy()

    # 解析XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 获取图像尺寸
    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)

    # 绘制每个object
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if cls_name not in class_names:
            print(f"⚠️ 跳过未知类别: {cls_name}")
            continue
        cls_id = class_names.index(cls_name)
        color = tuple(int(c) for c in colors[cls_id])

        bndbox = obj.find('bndbox')
        xmin = int(float(bndbox.find('xmin').text))
        ymin = int(float(bndbox.find('ymin').text))
        xmax = int(float(bndbox.find('xmax').text))
        ymax = int(float(bndbox.find('ymax').text))

        # 绘制半透明矩形框
        cv2.rectangle(overlay, (xmin, ymin), (xmax, ymax), color, thickness=1)
        # cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, thickness=1)

        # 添加类别标签背景（半透明）
        label = f"{cls_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # 标签背景位置
        text_bg_x1, text_bg_y1 = xmin, ymin - text_h - 6
        text_bg_x2, text_bg_y2 = xmin + text_w + 2, ymin

        # 绘制半透明标签背景
        # cv2.rectangle(overlay, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), color, -1)

    # 将 overlay 与原图融合，实现透明效果
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    # 再次绘制文字（不透明，确保清晰）
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if cls_name not in class_names:
            continue
        cls_id = class_names.index(cls_name)
        color = tuple(int(c) for c in colors[cls_id])

        bndbox = obj.find('bndbox')
        xmin = int(float(bndbox.find('xmin').text))
        ymin = int(float(bndbox.find('ymin').text))

        label = f"{cls_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        # cv2.putText(image, label, (xmin + 1, ymin - 3), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # 显示图像（按 Esc 退出）
    cv2.imshow('Annotated Image', image)
    # key = cv2.waitKey(0)
    # if key == 27:  # Esc 键
    #     cv2.destroyAllWindows()
    return image

# 批量处理图像和XML文件
def visualize_voc_annotations(image_dir, xml_dir, class_names, colors, output_dir=None):
    """
    批量可视化 VOC 标注
    :param image_dir: 图像目录
    :param xml_dir: XML标签目录
    :param class_names: 类别列表
    :param colors: 颜色列表
    :param output_dir: 可选：保存标注图像的目录
    """
    for xml_file in os.listdir(xml_dir):
        if not xml_file.endswith('.xml'):
            continue
        base_name = os.path.splitext(xml_file)[0]
        image_file = f"{base_name}.jpg"  # 假设图像是 .jpg 格式，可改为 .png 等
        image_path = os.path.join(image_dir, image_file)
        xml_path = os.path.join(xml_dir, xml_file)

        if not os.path.exists(image_path):
            print(f"⚠️ 图像未找到: {image_path}")
            continue

        image_drawed=draw_bounding_boxes(image_path, xml_path, class_names, colors, alpha=0.5)

        # 可选：保存图像
        if output_dir:
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            output_path = os.path.join(output_dir, os.path.basename(image_path))
            cv2.imwrite(output_path, image_drawed)
            # 注意：保存前需重新绘制（上面显示后图像已被修改）
            # 这里简化处理，实际保存建议分离“显示”和“保存”逻辑
            print(f"💾 保存标注图像: {output_path}")
            # 你可以复制上面绘图逻辑并保存 image




# 使用示例
if __name__ == "__main__":
    image_dir = '/home/gaoping/0workspace/01project/CSY2472/project_gai/ultralytics_gai/runs/detect_withlabel/A1_s_100_5head_test_gai_merge_640_conf0.2'      # 替换为你的图像目录
    #gt
    xml_dir = '/home/gaoping/0workspace/01project/CSY2472/project_gai/data_bullet_gai/xmls/test_gai_merge'   # 替换为你的 XML 目录  gt
    colors=[(0,255,0),]

    output_dir = '/home/gaoping/0workspace/01project/CSY2472/project_gai/ultralytics_gai/runs/detect_withlabel/A1_s_100_5head_test_gai_merge_640_conf0.2_gt'     # 可选：保存路径


    class_names=['gai']

    visualize_voc_annotations(image_dir, xml_dir, class_names, colors, output_dir=output_dir)
