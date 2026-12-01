import os
import xml.etree.ElementTree as ET
from tqdm import tqdm


def convert_voc_to_yolo(xml_file, output_dir, class_id=0):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find("size")
    img_width = int(size.find("width").text)
    img_height = int(size.find("height").text)

    base_name = os.path.splitext(os.path.basename(xml_file))[0]
    txt_file = os.path.join(output_dir, f"{base_name}.txt")

    lines = []
    for obj in root.findall("object"):
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height

        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        width = min(max(width, 0.0), 1.0)
        height = min(max(height, 0.0), 1.0)

        lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
        )

    with open(txt_file, "w", encoding="utf-8") as f:
        f.writelines(lines)


def batch_convert(xml_dir, output_dir, class_names=("ship",)):
    os.makedirs(output_dir, exist_ok=True)
    xmls = [x for x in os.listdir(xml_dir) if x.lower().endswith(".xml")]
    for xml_file in tqdm(xmls):
        convert_voc_to_yolo(os.path.join(xml_dir, xml_file), output_dir, class_id=0)

    with open(os.path.join(output_dir, "classes.txt"), "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(name + "\n")


if __name__ == "__main__":
    xml_dir = "/home/gaoping/桌面/pythonTools/123.v1i.voc/xmls"
    output_dir = "/home/gaoping/桌面/pythonTools/123.v1i.voc/labels"
    batch_convert(xml_dir, output_dir, class_names=("ship",))