
import os
import cv2
import xml.etree.ElementTree as ET
from xml.dom import minidom
import argparse
from pathlib import Path


def parse_args(image,left,top,right,bottom,output_dir,label=None):
    parser = argparse.ArgumentParser(description="Crop image and adjust labels (VOC XML or YOLO TXT)")
    parser.add_argument("--image", type=str,default=image,  help="Path to input image")
    parser.add_argument("--label", type=str, default=label, help="Path to label file (XML for VOC or TXT for YOLO)")
    parser.add_argument("--left", type=int, default=left, help="Pixels to crop from left")
    parser.add_argument("--top", type=int, default=top, help="Pixels to crop from top")
    parser.add_argument("--right", type=int, default=right, help="Pixels to crop from right")
    parser.add_argument("--bottom", type=int, default=bottom, help="Pixels to crop from bottom")
    parser.add_argument("--output_dir", type=str, default=output_dir, help="Output directory")
    return parser.parse_args()



def read_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    return img


def save_image(img, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)


def crop_image(img, left, top, right, bottom):
    h, w = img.shape[:2]
    if left + right >= w or top + bottom >= h:
        raise ValueError(f"Crop exceeds image size {w}x{h} with left={left}, right={right}, top={top}, bottom={bottom}")
    cropped = img[top:h - bottom, left:w - right]
    return cropped


def adjust_voc_labels(xml_path, crop_left, crop_top, crop_right, crop_bottom, output_xml_path, img_w, img_h):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print(f"Error parsing XML {xml_path}: {e}")
        return

    size = root.find('size')
    if size is not None:
        width_elem = size.find('width')
        height_elem = size.find('height')
        if width_elem is not None:
            width_elem.text = str(img_w - crop_left - crop_right)
        if height_elem is not None:
            height_elem.text = str(img_h - crop_top - crop_bottom)

    new_w = img_w - crop_left - crop_right
    new_h = img_h - crop_top - crop_bottom

    for obj in root.findall('object'):
        bbox = obj.find('bndbox')
        if bbox is None:
            continue

        try:
            xmin = int(bbox.find('xmin').text) - crop_left
            ymin = int(bbox.find('ymin').text) - crop_top
            xmax = int(bbox.find('xmax').text) - crop_left
            ymax = int(bbox.find('ymax').text) - crop_top

            xmin = max(0, min(xmin, new_w - 1))
            ymin = max(0, min(ymin, new_h - 1))
            xmax = max(0, min(xmax, new_w - 1))
            ymax = max(0, min(ymax, new_h - 1))

            if xmin >= xmax or ymin >= ymax:
                root.remove(obj)
                continue

            bbox.find('xmin').text = str(xmin)
            bbox.find('ymin').text = str(ymin)
            bbox.find('xmax').text = str(xmax)
            bbox.find('ymax').text = str(ymax)
        except Exception as e:
            print(f"Error processing bounding box in {xml_path}: {e}")
            continue

    try:
        rough_string = ET.tostring(root, 'utf-8')
        reparsed = minidom.parseString(rough_string)
        with open(output_xml_path, 'w') as f:
            f.write(reparsed.toprettyxml(indent="  "))
    except Exception as e:
        print(f"Failed to write XML {output_xml_path}: {e}")


def adjust_yolo_labels(txt_path, crop_left, crop_top, crop_right, crop_bottom, output_txt_path, img_w, img_h):
    try:
        with open(txt_path, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"Cannot read label file {txt_path}: {e}")
        return

    new_w = img_w - crop_left - crop_right
    new_h = img_h - crop_top - crop_bottom

    if new_w <= 0 or new_h <= 0:
        print(f"Invalid cropped size: {new_w}x{new_h}")
        return

    valid_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue  # Skip invalid lines

        try:
            class_id = parts[0]
            x_center_orig = float(parts[1])
            y_center_orig = float(parts[2])
            width_orig = float(parts[3])
            height_orig = float(parts[4])

            # Convert to absolute
            x_center = x_center_orig * img_w
            y_center = y_center_orig * img_h
            width = width_orig * img_w
            height = height_orig * img_h

            # Translate
            x_center -= crop_left
            y_center -= crop_top

            # Recalculate bounds
            xmin = x_center - width / 2
            ymin = y_center - height / 2
            xmax = x_center + width / 2
            ymax = y_center + height / 2

            # Clip
            xmin = max(0, min(xmin, new_w - 1))
            ymin = max(0, min(ymin, new_h - 1))
            xmax = max(0, min(xmax, new_w - 1))
            ymax = max(0, min(ymax, new_h - 1))

            if xmin >= xmax or ymin >= ymax:
                continue  # Invalid box

            # Back to normalized
            new_x_center = (xmin + xmax) / 2 / new_w
            new_y_center = (ymin + ymax) / 2 / new_h
            new_width = (xmax - xmin) / new_w
            new_height = (ymax - ymin) / new_h

            valid_lines.append(f"{class_id} {new_x_center:.6f} {new_y_center:.6f} {new_width:.6f} {new_height:.6f}\n")
        except Exception as e:
            print(f"Error processing line in {txt_path}: {line}, error: {e}")
            continue

    try:
        with open(output_txt_path, 'w') as f:
            f.writelines(valid_lines)
    except Exception as e:
        print(f"Failed to write YOLO label {output_txt_path}: {e}")


def get_file_list(path, extensions):
    p = Path(path)
    if p.is_file():
        return [p]
    elif p.is_dir():
        files = []
        for ext in extensions:
            files.extend(p.glob(f"*{ext}"))
        return sorted(files)
    else:
        return []


def process_single_pair(image_path, label_path, args, output_dir):
    try:
        img = read_image(str(image_path))
        h, w = img.shape[:2]
    except Exception as e:
        print(f"Skipped image (read failed): {image_path}, error: {e}")
        return

    try:
        cropped_img = crop_image(img, args.left, args.top, args.right, args.bottom)
    except ValueError as e:
        print(f"Skipped image (crop invalid): {image_path}, error: {e}")
        return

    # Output paths
    rel_path = image_path.relative_to(image_path.parent) if args.image.endswith(('.jpg', '.jpeg', '.png')) else image_path.name
    output_image_path = os.path.join(output_dir, "images", str(rel_path))
    output_image_path = os.path.splitext(output_image_path)[0] + "_cropped" + os.path.splitext(output_image_path)[1]

    save_image(cropped_img, output_image_path)
    print(f"Saved: {output_image_path}")

    if label_path and os.path.exists(label_path):
        label_suffix = Path(label_path).suffix
        output_label_path = os.path.splitext(output_image_path)[0] + label_suffix
        output_label_path = output_label_path.replace("/images/", "/labels/") if "/images/" in output_label_path else output_label_path

        os.makedirs(os.path.dirname(output_label_path), exist_ok=True)

        if label_suffix.lower() == '.xml':
            adjust_voc_labels(label_path, args.left, args.top, args.right, args.bottom,
                              output_label_path, w, h)
            print(f"Updated VOC label: {output_label_path}")
        elif label_suffix.lower() == '.txt':
            adjust_yolo_labels(label_path, args.left, args.top, args.right, args.bottom,
                               output_label_path, w, h)
            print(f"Updated YOLO label: {output_label_path}")
        else:
            print(f"Unsupported label format: {label_suffix}")


def main():


    image=r"C:\Users\Administrator\Desktop\bullet_gaiV1\dataset_20250822_151615_yolo\images"
    label=r"C:\Users\Administrator\Desktop\bullet_gaiV1\dataset_20250822_151615_yolo\xmls"   #None  只处理图片

    top=bottom=0
    left =right=840

    output_dir=r'C:\Users\Administrator\Desktop\bullet_gaiV1\dataset_20250822_151615_yolo\cropped_images'

    args = parse_args(image,left,top,right,bottom,output_dir,label=label)


    # Resolve image and label paths
    image_path = args.image
    label_path = args.label

    image_files = get_file_list(image_path, ['.jpg', '.jpeg', '.png', '.bmp', '.tiff'])
    if not image_files:
        print(f"No images found in: {image_path}")
        return

    # If label path is not given, assume same folder
    if label_path is None:
        label_root = Path(image_path).parent if Path(image_path).is_file() else Path(image_path)
    else:
        label_root = Path(label_path)

    label_files = {}
    if label_root.exists():
        for ext in ['.xml', '.txt']:
            for p in label_root.rglob(f"*{ext}"):
                name = p.stem
                label_files[name] = p

    print(f"Found {len(image_files)} images, {len(label_files)} label files.")

    # Process each image
    for img_file in image_files:
        stem = img_file.stem
        lbl_file = str(label_files.get(stem, "")) if label_files.get(stem) else None

        process_single_pair(img_file, lbl_file, args, args.output_dir)


if __name__ == "__main__":
    main()