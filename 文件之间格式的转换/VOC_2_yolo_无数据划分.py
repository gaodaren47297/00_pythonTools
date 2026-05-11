import os
import xml.etree.ElementTree as ET

from tqdm import tqdm


def convert_voc_to_yolo(xml_file, output_dir,class_dict,box_short_edge=0):

    tree = ET.parse(xml_file)
    root = tree.getroot()

    # 获取图像尺寸
    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)

    # 输出文件路径
    base_name = os.path.splitext(os.path.basename(xml_file))[0]
    txt_file = os.path.join(output_dir, f"{base_name}.txt")

    boxes = []
    with open(txt_file, 'w') as f:

        for obj in root.findall('object'):
            cls_name = obj.find('name').text

            #把部分类别进行合并为一类
            if cls_name=="Bulk_Carrier":
                print("⚠️ 类别合并: Bulk_Carrier合并为 Cargo_Ship类")
                cls_name="Cargo_Ship"
            elif cls_name=="Fishing_Ship":
                print("⚠️ 类别合并: Fishing_Ship 合并为 Other_Ship 类")
                cls_name="Other_Ship"
            elif cls_name=="Pleasure_Craft":
                print("⚠️ 类别合并: Pleasure_Craft 合并为 Passenger_Ship 类")
                cls_name="Passenger_Ship"


            if cls_name not in class_dict:
                print(f"警告: 类别 '{cls_name}' 不在 class_dict 中，跳过。对应文件: {xml_file}")
                continue
            cls_id = class_dict[cls_name]

            bndbox = obj.find('bndbox')
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)

            #过滤短边太小的box
            if (xmax-xmin)<box_short_edge or (ymax-ymin) <box_short_edge:
                continue


            # 计算中心点和宽高（归一化）
            x_center = (xmin + xmax) / 2 / img_width
            y_center = (ymin + ymax) / 2 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height

            box=f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
            boxes.append(box)

        # 写入 YOLO 格式
        if len(boxes)>0:
            f.writelines(boxes)

def batch_convert(xml_dir, output_dir,class_names,box_short_edge=0):

    class_dict = {name: idx for idx, name in enumerate(class_names)}
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for xml_file in tqdm( os.listdir(xml_dir)):
        if xml_file.endswith('.xml'):
            convert_voc_to_yolo(os.path.join(xml_dir, xml_file), output_dir,class_dict,box_short_edge)

    with open(output_dir+"/classes.txt", 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")

if __name__ == '__main__':

    # 使用示例

    # 类别映射（根据你的数据集修改）
    classes = ['fire', 'smoke','person','car']  #  'vehicle','people'
    classes = ['Cargo_Ship', 'Other_Ship','Passenger_Ship','JunJian','buoy','lighthouse']  #  'vehicle','people'
    classes = ['person', 'drone','balloon','target']  #  2472
    classes = ['Cargo_ship', 'Passenger_ship','Other_ship','Warship']  #  2526 IR-ship


    xml_dir=fr"C:\Users\13777\Desktop\2526IR\datasets_IRshhip\IRship_noUse\1.v1i.yolov8_label_notGood\train\xmls"
    if 'images' in xml_dir:
        xml_dir=xml_dir.replace("images","xmls")

    output_dir=xml_dir.replace("xmls","labels")
    batch_convert(xml_dir, output_dir,classes,box_short_edge=5)
