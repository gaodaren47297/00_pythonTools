'''
读 VOC XML-> 按目标框抠图并根据规则对原目标图进行缩放(非等比例)->保存扣出来的图
缩放规则：
W ≤ 150 且 H > 225，缩放为125*250(H)
150 < W ≤ 200 且 H > 225,缩放为125 × 178
W > 200 且 H > 200，缩放为125 × 125
W > 225 且 H < 150，缩放为250 × 125（H）
W > 225 且 H ≤ 200,178 × 125
'''

import os
import cv2
import xml.etree.ElementTree as ET
from xml.dom import minidom


def parse_xml(xml_path):
    """解析VOC格式的XML文件，返回图像名和目标列表"""
    tree = ET.parse(xml_path)
    root = tree.getroot()


    size_elem = root.find('size')
    width = int(size_elem.find('width').text)
    height = int(size_elem.find('height').text)
    depth = int(size_elem.find('depth').text)

    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        xmin = int(float(bndbox.find('xmin').text))
        ymin = int(float(bndbox.find('ymin').text))
        xmax = int(float(bndbox.find('xmax').text))
        ymax = int(float(bndbox.find('ymax').text))

        # 确保坐标合法
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(width, xmax)
        ymax = min(height, ymax)

        objects.append({
            'name': name,
            'bbox': (xmin, ymin, xmax, ymax)
        })

    return  width, height, depth, objects


def create_new_xml(filename, width, height, depth, obj_name, output_path):
    """创建新的VOC格式XML文件，目标框为整个图像"""
    annotation = ET.Element('annotation')

    ET.SubElement(annotation, 'filename').text = filename
    ET.SubElement(annotation, 'folder').text = 'VOC'

    size = ET.SubElement(annotation, 'size')
    ET.SubElement(size, 'width').text = str(width)
    ET.SubElement(size, 'height').text = str(height)
    ET.SubElement(size, 'depth').text = str(depth)

    obj = ET.SubElement(annotation, 'object')
    ET.SubElement(obj, 'name').text = obj_name
    ET.SubElement(obj, 'pose').text = 'Unspecified'
    ET.SubElement(obj, 'truncated').text = '0'
    ET.SubElement(obj, 'difficult').text = '0'

    bndbox = ET.SubElement(obj, 'bndbox')
    ET.SubElement(bndbox, 'xmin').text = '0'
    ET.SubElement(bndbox, 'ymin').text = '0'
    ET.SubElement(bndbox, 'xmax').text = str(width )
    ET.SubElement(bndbox, 'ymax').text = str(height )

    # 格式化写入
    rough_string = ET.tostring(annotation, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(pretty_xml)


def crop_and_resize_objects(image_path, xml_path, imgs_output_dir,xmlsoutput_dir, target_size=(224, 224)):
    """
    裁剪图像中的每个目标，缩放到 target_size，并保存图像和新XML
    :param image_path: 原始图像路径
    :param xml_path: 对应的XML标注文件
    :param output_dir: 输出目录
    :param target_size: 裁剪后缩放的目标尺寸 (width, height)
    """
    # 解析XML
    img_width, img_height, img_depth, objects = parse_xml(xml_path)

    img_filename=os.path.basename(image_path)

    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return

    # 创建输出目录
    os.makedirs(imgs_output_dir, exist_ok=True)
    os.makedirs(xmlsoutput_dir, exist_ok=True)

    base_name = os.path.splitext(img_filename)[0]

    for idx, obj in enumerate(objects):
        name = obj['name']
        xmin, ymin, xmax, ymax = obj['bbox']
        width = xmax - xmin
        height = ymax - ymin

        # 裁剪目标区域
        cropped = image[ymin:ymax, xmin:xmax]

        if cropped.size == 0:
            print(f"跳过空裁剪区域: {xml_path}, object {idx}")
            continue

        # 缩放到指定尺寸*****************************设置不同尺寸的区间
        if width <= 150 and height>225 :
            target_size=(125,250)   #w,h
            resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        elif width > 150 and width<=200 and height>225:
            target_size = (125, 178)  # w,h
            resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        elif width > 200 and height>200:
            target_size = (125, 125)
            resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        elif width >225 and height<150:
            target_size = (250, 125)
            resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        elif width >225 and height<=200:
            target_size = (178, 125)  # w,h
            resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)

        # 构造输出文件名
        out_img_name = 'crop_'+base_name+'.jpg'
        out_xml_name = 'crop_'+base_name+'.xml'
        out_img_path = os.path.join(imgs_output_dir,out_img_name )
        out_xml_path = os.path.join(xmlsoutput_dir, out_xml_name)

        # 保存裁剪并缩放的图像
        cv2.imwrite(out_img_path, resized)
        # print(f"保存图像: {out_img_path}")

        # 创建并保存新的XML（box为全图）
        create_new_xml(
            filename=out_img_name,
            width=target_size[0],
            height=target_size[1],
            depth=img_depth,
            obj_name=name,
            output_path=out_xml_path
        )
        # print(f"保存标签: {out_xml_path}")


# ========================
# 使用示例
# ========================
if __name__ == "__main__":
    image_dir = "/home/gaoping/桌面/single_car/imgs"  # 替换为你的图像路径
    xml_dir = "/home/gaoping/桌面/single_car/xmls"  # 替换为你的XML路径
    imgs_output_dir = "/home/gaoping/桌面/single_car/imgs_crop"  # 输出目录
    xmls_output_dir = "/home/gaoping/桌面/single_car/xmls_crop"  # 输出目录
    target_size = (224, 224)  # **** 更多目标尺寸处理    在函数中设置******
    count_notIMgs=0
    from tqdm import tqdm
    for img_file in tqdm(os.listdir(image_dir)):

        if img_file=='car1_noise.jpg':
            print(img_file)
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            count_notIMgs+=1
            continue
        name = os.path.splitext(img_file)[0]
        image_path = os.path.join(image_dir, img_file)
        xml_path = os.path.join(xml_dir, name + '.xml')
        if os.path.exists(xml_path):
            crop_and_resize_objects(image_path, xml_path, imgs_output_dir,xmls_output_dir, target_size)
        else:
            print('标签文件不存在：{xml_path}'.format(xml_path=xml_path))

    print(f'路径中的非图片文件数量：{count_notIMgs}')

