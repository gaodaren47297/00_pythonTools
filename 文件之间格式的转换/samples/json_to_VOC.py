import json
import os
from lxml import etree, objectify
import sys
# 把上级目录（文件之间格式的转换）加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from yolo_2_VOC import save_anno_to_xml


def json_to_voc(json_path, save_dir):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 0001.jpg.json -> 0001.jpg
    filename = os.path.basename(json_path).replace(".json", "")
    width = data["size"]["width"]
    height = data["size"]["height"]

    objs = []
    for obj in data.get("objects", []):
        if obj.get("geometryType") != "rectangle":
            continue
        cls_name = obj["classTitle"]
        (x1, y1), (x2, y2) = obj["points"]["exterior"]
        bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        objs.append([cls_name, bbox])

    # 复用 yolo_2_VOC.py 中的 save_anno_to_xml
    # size 格式: (height, width, depth)
    save_anno_to_xml(filename, (height, width, 3), objs, save_dir)


if __name__=="__main__":
    import glob

    script_dir = "/home/gp/桌面/2472_target/drone/drone-dataset-(uav)-DatasetNinja/train/ann"
    save_dir = os.path.join(script_dir, "xmls")
    os.makedirs(save_dir, exist_ok=True)
    for json_file in glob.glob(os.path.join(script_dir, "*.json")):
        json_to_voc(json_file, save_dir)