"""

解析 LVIS v1 val 标注文件，提取 balloon (category_id=43) 的标注，
转换为 YOLO 格式的标签文件。

用法:
    python lvis_balloon_to_yolo.py

输出:
    - labels/balloon_yolo/        YOLO .txt 标签文件（每张图一个）
    - labels/balloon_yolo.yaml     YOLO dataset.yaml（可选，用于训练）
"""
import json
import os
from pathlib import Path

# ============== 配置 ==============
LVIS_JSON = "/home/gaoping/桌面/balloon20261204/lvis-dataset/lvis_v1_image_info_test_dev.json"
OUTPUT_DIR = "/home/gaoping/桌面/balloon20261204/lvis-dataset/labels_balloon_yolo"
BALLOON_CATEGORY_ID = 43          # LVIS 中 balloon 的类别 id
BALLOON_CATEGORY_NAME = "balloon"
YOLO_CLASS_ID = 0                 # 转换后 YOLO 的类别 id（单类时为 0）
# =================================


def parse_lvis(json_path):
    """读取 LVIS json，返回 (categories, annotations, images)"""
    print(f"正在读取: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["categories"], data["annotations"], data["images"]


def list_categories(categories):
    """打印所有类别信息"""
    print(f"\n共 {len(categories)} 个类别。前 20 个:")
    for c in categories[:20]:
        print(f"  id={c['id']:4d}  name={c['name']:25s}  freq={c['frequency']}  "
              f"images={c['image_count']}  instances={c['instance_count']}")
    print("  ...")


def find_balloon_categories(categories):
    """查找所有名称含 balloon 的类别"""
    found = []
    for c in categories:
        if "balloon" in c["name"].lower():
            found.append(c)
    print("\n含 'balloon' 的类别:")
    for c in found:
        print(f"  id={c['id']:4d}  name={c['name']:20s}  freq={c['frequency']}  "
              f"images={c['image_count']}  instances={c['instance_count']}")
    return found


def convert_to_yolo(json_path, output_dir,
                    target_category_id, yolo_class_id):
    """
    将 LVIS 中指定类别的标注转换为 YOLO 格式。
    每张图生成一个 <image_id>.txt，每行:
        class_id cx cy w h
    其中 cx,cy,w,h 均已归一化到 [0,1]。
    """
    categories, annotations, images = parse_lvis(json_path)
    list_categories(categories)
    find_balloon_categories(categories)

    # 构建图像信息表: image_id -> (width, height, file_name)
    img_info = {}
    for img in images:
        img_info[img["id"]] = {
            "width": img["width"],
            "height": img["height"],
            "file_name": img.get("coco_url", "").split("/")[-1]
                          or f"{img['id']:012d}.jpg",
        }

    # 筛选目标类别的标注，按 image_id 分组
    target_anns = [a for a in annotations
                   if a["category_id"] == target_category_id]
    print(f"\n目标类别 id={target_category_id} 的标注数: {len(target_anns)}")
    print(f"涉及图像数: {len(set(a['image_id'] for a in target_anns))}")

    # 按图像分组
    anns_by_image = {}
    for a in target_anns:
        anns_by_image.setdefault(a["image_id"], []).append(a)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    converted_count = 0
    image_count = 0

    for image_id, anns in anns_by_image.items():
        if image_id not in img_info:
            print(f"  [警告] image_id={image_id} 在 images 中找不到，跳过")
            continue
        info = img_info[image_id]
        w_img = info["width"]
        h_img = info["height"]
        file_name = info["file_name"]
        # YOLO 标签文件名与图像同名，扩展名 .txt
        txt_name = os.path.splitext(file_name)[0] + ".txt"
        txt_path = os.path.join(output_dir, txt_name)

        lines = []
        for a in anns:
            # LVIS / COCO bbox: [x_min, y_min, width, height] (绝对像素)
            x_min, y_min, bw, bh = a["bbox"]
            # 转为 YOLO: 中心点 + 宽高，并归一化
            cx = (x_min + bw / 2.0) / w_img
            cy = (y_min + bh / 2.0) / h_img
            w = bw / w_img
            h = bh / h_img

            # 裁剪到 [0, 1]，防止越界
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            w = max(0.0, min(1.0, w))
            h = max(0.0, min(1.0, h))

            lines.append(f"{yolo_class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            converted_count += 1

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        image_count += 1

    print(f"\n转换完成！")
    print(f"  生成标签文件数: {image_count}")
    print(f"  转换标注数:     {converted_count}")
    print(f"  输出目录:        {output_dir}")

    # 生成 classes.txt，方便查看
    classes_path = os.path.join(output_dir, "classes.txt")
    with open(classes_path, "w", encoding="utf-8") as f:
        f.write(BALLOON_CATEGORY_NAME + "\n")
    print(f"  类别文件:        {classes_path}")

    return image_count, converted_count


if __name__ == "__main__":
    convert_to_yolo(
        json_path=LVIS_JSON,
        output_dir=OUTPUT_DIR,
        target_category_id=BALLOON_CATEGORY_ID,
        yolo_class_id=YOLO_CLASS_ID,
    )