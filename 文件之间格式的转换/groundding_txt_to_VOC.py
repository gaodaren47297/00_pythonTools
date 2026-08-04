import argparse
import os
import re
from xml.etree import ElementTree as ET

try:
    from PIL import Image
except Exception:
    Image = None


def parse_groundtruth(path):
    """
    解析格式：
    % File Format:
    % NumberOfFrames
    % [Filename NumberOfBoxesInFrame [ ( UpperLeftXPixel UpperLeftYPixel LowerRightXPixel LowerRightYPixel ) ]+ ]+
    31
    img_00001.bmp 5 (1 88 22 116) (23 189 41 213) ...
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("%")]

    if not lines:
        raise ValueError("groundTruth.txt is empty")

    frame_count = int(lines[0])
    records = []

    for line in lines[1:]:
        # 例如: img_00001.bmp 5 (1 88 22 116) (23 189 41 213)
        m = re.match(r'^(\S+)\s+(\d+)\s*(.*)$', line)
        if not m:
            continue

        filename = m.group(1)
        expected_box_count = int(m.group(2))
        rest = m.group(3)

        boxes = []
        # 从字符串中提取所有 (x1 y1 x2 y2)
        for x1, y1, x2, y2 in re.findall(r'\((\d+)\s+(\d+)\s+(\d+)\s+(\d+)\)', rest):
            boxes.append((int(x1), int(y1), int(x2), int(y2)))

        if len(boxes) != expected_box_count:
            raise ValueError(f"{filename}: expected {expected_box_count} boxes, but parsed {len(boxes)}")

        records.append((filename, boxes))

    if len(records) != frame_count:
        print(f"Warning: first line says {frame_count} frames, but parsed {len(records)} records")

    return records


def get_image_size(image_dirs, filename):
    """
    尝试从图片目录中读取图片尺寸。
    返回 (width, height)，找不到则返回 None。
    """
    for image_dir in image_dirs:
        if not image_dir:
            continue

        for candidate in [os.path.join(image_dir, filename),
                          os.path.join(image_dir, os.path.basename(filename))]:
            if not os.path.isfile(candidate):
                continue

            if Image is not None:
                try:
                    with Image.open(candidate) as im:
                        return im.size
                except Exception:
                    pass

            try:
                import cv2
                img = cv2.imread(candidate)
                if img is not None:
                    h, w = img.shape[:2]
                    return (w, h)
            except Exception:
                pass

    return None


def write_voc_xml(output_path, filename, width, height, boxes, class_name="object", depth=3):
    root = ET.Element("annotation")

    ET.SubElement(root, "folder").text = "VOC"
    ET.SubElement(root, "filename").text = filename

    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "Unknown"
    ET.SubElement(source, "annotation").text = "PASCAL VOC"
    ET.SubElement(source, "image").text = "flickr"

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = str(depth)

    ET.SubElement(root, "segmented").text = "0"

    for x1, y1, x2, y2 in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = class_name
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"

        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(x1)
        ET.SubElement(bndbox, "ymin").text = str(y1)
        ET.SubElement(bndbox, "xmax").text = str(x2)
        ET.SubElement(bndbox, "ymax").text = str(y2)

    tree = ET.ElementTree(root)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


def main():
    num="00010"
    input=fr"C:\Users\13777\Desktop\2472_shootTarget\OSU_Color_Thermal_Databas\{num}\groundTruth.txt"
    images_dir=fr"C:\Users\13777\Desktop\2472_shootTarget\OSU_Color_Thermal_Databas\{num}\images"
    output_dir=images_dir.replace("images", "xmls")
    class_name=fr"person"

    parser = argparse.ArgumentParser(description="Convert groundTruth.txt to VOC XML format")
    parser.add_argument(
        "--input",
        default=input,
        help="Input groundTruth.txt path"
    )
    parser.add_argument(
        "--images-dir",
        default=images_dir,
        help="Directory containing image files referenced by groundTruth.txt"
    )
    parser.add_argument(
        "--output-dir",
        default=output_dir,
        help="Directory to save VOC XML files"
    )
    parser.add_argument(
        "--class-name",
        default=class_name,
        help="VOC class name for each box (default: object)"
    )

    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    txt_dir = os.path.dirname(input_path)

    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        output_dir = os.path.join(txt_dir, "voc_xmls")

    os.makedirs(output_dir, exist_ok=True)

    # 尝试从多个位置查找图片
    image_dirs = []
    if args.images_dir:
        image_dirs.append(os.path.abspath(args.images_dir))
    image_dirs.append(txt_dir)
    image_dirs.append(os.path.join(txt_dir, "images"))
    image_dirs.append(os.path.join(txt_dir, "JPEGImages"))
    image_dirs = list(dict.fromkeys([d for d in image_dirs if d]))

    records = parse_groundtruth(input_path)

    for filename, boxes in records:
        stem = os.path.splitext(filename)[0]
        xml_path = os.path.join(output_dir, stem + ".xml")

        size = get_image_size(image_dirs, filename)
        if size is None:
            if args.default_size is not None:
                size = tuple(args.default_size)
            else:
                size = (0, 0)

        write_voc_xml(xml_path, filename, size[0], size[1], boxes, class_name=args.class_name)
        print(f"Generated: {xml_path}")

    print(f"Done! {len(records)} XML files saved to: {output_dir}")


if __name__ == "__main__":
    main()