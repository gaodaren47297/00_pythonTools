#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gt.mat  ->  VOC xml
依赖：scipy, numpy, lxml, tqdm
用法:
    python mat2voc.py --mat gt.mat \
                      --img_dir ./images \
                      --out_dir ./Annotations \
                      --class_names person,boat,rock
"""

import os
import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from lxml import etree
from tqdm import tqdm


# ---------- 1. 把 mat 读成 numpy ----------
def load_boxes_from_mat(mat_path, class_names):
    """
    返回 dict:  {frame_id: [[x,y,w,h,cls_id], ...]}
    如果 mat 里结构不一样，改这里即可
    """
    data = loadmat(mat_path)  # 字典
    # 常见 key: 'gt' / 'data' / 'bbox'
    keys = [k for k in data.keys() if not k.startswith('__')]
    assert len(keys) == 1, f'找不到唯一数据字段，keys={keys}'
    raw = data[keys[0]]       # shape=(N,5 or 6)

    # 确保是 2-D ndarray
    if isinstance(raw, np.ndarray) and raw.ndim == 2:
        pass
    else:
        raise TypeError('mat 里不是 2-D ndarray，请检查结构')

    # 按列解析
    if raw.shape[1] == 5:          # [frame,x,y,w,h]
        frames, xywh = raw[:, 0].astype(int), raw[:, 1:]
        cls_ids = np.zeros(len(raw), dtype=int)  # 默认第 0 类
    elif raw.shape[1] == 6:        # [frame,x,y,w,h,cls]
        frames, xywh, cls_ids = raw[:, 0].astype(int), raw[:, 1:5], raw[:, 5].astype(int)
    else:
        raise ValueError('mat 列数既不是 5 也不是 6')

    # 组装成 dict
    collected = {}
    for frm, (x, y, w, h), cid in zip(frames, xywh, cls_ids):
        if frm not in collected:
            collected[frm] = []
        collected[frm].append([x, y, w, h, cid])
    return collected, class_names


# ---------- 2. 单张图生成 VOC xml ----------
def build_voc_xml(img_name, img_path, width, height, boxes, class_names):
    """
    boxes: list of [x,y,w,h,cls_id]
    """
    annotation = etree.Element('annotation')

    folder = etree.SubElement(annotation, 'folder')
    folder.text = img_path.parent.name

    filename = etree.SubElement(annotation, 'filename')
    filename.text = img_name

    path = etree.SubElement(annotation, 'path')
    path.text = str(img_path.resolve())

    source = etree.SubElement(annotation, 'source')
    database = etree.SubElement(source, 'database')
    database.text = 'Unknown'

    size = etree.SubElement(annotation, 'size')
    etree.SubElement(size, 'width').text = str(width)
    etree.SubElement(size, 'height').text = str(height)
    etree.SubElement(size, 'depth').text = '3'

    etree.SubElement(annotation, 'segmented').text = '0'

    for (x, y, w, h, cls_id) in boxes:
        obj = etree.SubElement(annotation, 'object')

        name = etree.SubElement(obj, 'name')
        name.text = class_names[int(cls_id)]

        pose = etree.SubElement(obj, 'pose')
        pose.text = 'Unspecified'

        truncated = etree.SubElement(obj, 'truncated')
        truncated.text = '0'

        difficult = etree.SubElement(obj, 'difficult')
        difficult.text = '0'

        bndbox = etree.SubElement(obj, 'bndbox')
        etree.SubElement(bndbox, 'xmin').text = str(int(x))
        etree.SubElement(bndbox, 'ymin').text = str(int(y))
        etree.SubElement(bndbox, 'xmax').text = str(int(x + w))
        etree.SubElement(bndbox, 'ymax').text = str(int(y + h))

    # 漂亮打印
    xml_str = etree.tostring(annotation, pretty_print=True, encoding='UTF-8', xml_declaration=True)
    return xml_str.decode('utf-8')


# ---------- 3. 主流程 ----------


# python tttt.py --mat   --img_dir   --out_dir D:\MID\01\xmls  --class_names A,B,C
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mat', default=r"D:\MID\01\gt.mat", help='ground-truth.mat 路径')
    parser.add_argument('--img_dir', default=r'D:\MID\01\images', help='原始 JPG/PNG 所在文件夹')
    parser.add_argument('--out_dir', default=r'D:\MID\01\xmls', help='输出 Annotations 文件夹')
    parser.add_argument('--class_names', default=['A','B','C','D'], nargs='?',
                        help='逗号分隔的类别名字符串，如 person,boat,rock')
    parser.add_argument('--img_ext', default='.jpg', help='图片扩展名')
    parser.add_argument('--img_w', type=int, default=1920, help='若读不到真实宽高，用默认')
    parser.add_argument('--img_h', type=int, default=1080)
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # class_names = [x.strip() for x in args.class_names.split(',')]
    class_names = args.class_names

    # 读 mat
    frame_dict, class_names = load_boxes_from_mat(args.mat, class_names)
    print(f'共解析到 {len(frame_dict)} 帧的标注')

    # 遍历每帧
    for frame_id, boxes in tqdm(frame_dict.items(), desc='write xml'):
        img_name = f'{frame_id:06d}{args.img_ext}'   # 000001.jpg
        img_path = img_dir / img_name
        # 如果图片真实存在，就读宽高；否则用默认
        if img_path.exists():
            from PIL import Image
            w, h = Image.open(img_path).size
        else:
            w, h = args.img_w, args.img_h

        xml_str = build_voc_xml(img_name, img_path, w, h, boxes, class_names)
        xml_path = out_dir / f'{frame_id:06d}.xml'
        xml_path.write_text(xml_str, encoding='utf-8')

    print('全部转换完成！')


if __name__ == '__main__':
    main()
