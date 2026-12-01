import random

import cv2
import os
import xml.etree.ElementTree as ET

# 水平镜像翻转
from tqdm import tqdm


def h_MirrorImg(img_path, img_write_path):
    img = cv2.imread(img_path)
    mirror_img = cv2.flip(img, 1)
    cv2.imwrite(img_write_path, mirror_img)


# 垂直翻转
def v_MirrorImg(img_path, img_write_path):
    img = cv2.imread(img_path)
    mirror_img = cv2.flip(img, 0)
    cv2.imwrite(img_write_path, mirror_img)


# 水平垂直翻转
def a_MirrorImg(img_path, img_write_path):
    img = cv2.imread(img_path)
    mirror_img = cv2.flip(img, -1)
    cv2.imwrite(img_write_path, mirror_img)


def h_MirrorAnno(anno_path, anno_write_path, img_write_path, img_h, img_w):
    if anno_path.lower().strip().endswith('xml'):
        tree = ET.parse(anno_path)
        root = tree.getroot()
        root.find('filename').text = os.path.basename(img_write_path)
        root.find('path').text = img_write_path
        size = root.find('size')
        w = int(size.find('width').text)
        objects = root.findall("object")
        for obj in objects:
            bbox = obj.find('bndbox')
            x1 = float(bbox.find('xmin').text)
            x2 = float(bbox.find('xmax').text)
            x1 = w - x1 + 1
            x2 = w - x2 + 1

            assert x1 >= 0
            assert x2 >= 0

            bbox.find('xmin').text = str(int(x2))
            bbox.find('xmax').text = str(int(x1))

        # for node in root.findall('filename'):
        #     if node != name:
        #         node.text = name

        tree.write(anno_write_path)  # 保存修改后的XML文件
    elif anno_path.lower().strip().endswith('txt'):
        with open(anno_path, 'r') as rstring:
            boxes = rstring.readlines()
            nboxes = []
            for box in boxes:
                box = box.strip().split(' ')
                xmin = float(box[1])* img_w - float(box[3]) * img_w * 0.5
                xmax = float(box[1]) * img_w + float(box[3]) * img_w * 0.5
                w = float(box[3]) * img_w
                nxmax = img_w - xmin + 1
                nxmin = img_w - xmax + 1
                assert nxmax >= 0
                assert nxmin >= 0
                # id x y w h
                nbox = box[0] + ' ' + str((nxmax - w * 0.5) / img_w) + ' ' + box[2] + ' ' + box[3] + ' ' + box[4] + '\n'
                nboxes.append(nbox)

            with  open(anno_write_path, 'w') as wstring:
                wstring.writelines(nboxes)


def v_MirrorAnno(anno_path, anno_write_path, img_write_path, img_h, img_w):
    if anno_path.lower().strip().endswith('xml'):
        tree = ET.parse(anno_path)
        root = tree.getroot()
        root.find('filename').text = os.path.basename(img_write_path)
        root.find('path').text = img_write_path
        size = root.find('size')
        h = int(size.find('height').text)
        objects = root.findall("object")
        for obj in objects:
            bbox = obj.find('bndbox')
            y1 = float(bbox.find('ymin').text)
            y2 = float(bbox.find('ymax').text)

            y1 = h - y1 + 1
            y2 = h - y2 + 1

            # print(h,'\t',y1,'\t',y2)
            assert y1 >= 0, print(img_write_path)
            assert y2 >= 0, print(img_write_path)

            bbox.find('ymin').text = str(int(y2))
            bbox.find('ymax').text = str(int(y1))

        # for node in root.findall('filename'):
        #     if node != img_write_path:
        #         node.text = img_write_path

        tree.write(anno_write_path)  # 保存修改后的XML文件
    elif anno_path.lower().strip().endswith('txt'):
        with open(anno_path, 'r') as rstring:
            boxes = rstring.readlines()
            nboxes = []
            for box in boxes:
                box = box.strip().split(' ')
                ymin = float(box[2]) * img_h - float(box[4]) * img_h * 0.5
                ymax = float(box[2]) * img_h + float(box[4]) * img_h * 0.5
                h = float(box[4]) * img_h
                nymax = img_h - ymin + 1
                nymin = img_h - ymax + 1
                assert nymax >= 0
                assert nymin >= 0
                # id x y w h
                nbox = box[0] + ' ' + box[1] + ' ' + str((nymax - h * 0.5) / img_h) + ' ' + box[3] + ' ' + box[4] + '\n'
                nboxes.append(nbox)

            with  open(anno_write_path, 'w') as wstring:
                wstring.writelines(nboxes)


def a_MirrorAnno(anno_path, anno_write_path, img_write_path, img_h, img_w):
    if anno_path.lower().strip().endswith('xml'):
        tree = ET.parse(anno_path)
        root = tree.getroot()
        root.find('filename').text = os.path.basename(img_write_path)
        root.find('path').text = img_write_path
        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)
        objects = root.findall("object")
        for obj in objects:
            bbox = obj.find('bndbox')
            x1 = float(bbox.find('xmin').text)
            y1 = float(bbox.find('ymin').text)
            x2 = float(bbox.find('xmax').text)
            y2 = float(bbox.find('ymax').text)

            x1 = w - x1 + 1
            x2 = w - x2 + 1

            y1 = h - y1 + 1
            y2 = h - y2 + 1

            assert x1 >= 0
            assert x2 >= 0
            assert y1 >= 0
            assert y2 >= 0

            bbox.find('xmin').text = str(int(x2))
            bbox.find('xmax').text = str(int(x1))
            bbox.find('ymin').text = str(int(y2))
            bbox.find('ymax').text = str(int(y1))

        # for node in root.findall('filename'):
        #     imgname = os.path.basename(img_write_path)
        #     if node != imgname:
        #         node.text = imgname

        tree.write(anno_write_path)  # 保存修改后的XML文件
    elif anno_path.lower().strip().endswith('txt'):
        with open(anno_path, 'r') as rstring:
            boxes = rstring.readlines()
            nboxes = []
            for box in boxes:
                box = box.strip().split(' ')
                xmin = float(box[1]) * img_w - float(box[3]) * img_w * 0.5
                xmax = float(box[1]) * img_w + float(box[3]) * img_w * 0.5
                ymin = float(box[2]) * img_h - float(box[4]) * img_h * 0.5
                ymax = float(box[2]) * img_h + float(box[4]) * img_h * 0.5
                w = float(box[3]) * img_w
                h = float(box[4]) * img_h

                nxmax = img_w - xmin + 1
                nxmin = img_w - xmax + 1
                nymax = img_h - ymin + 1
                nymin = img_h - ymax + 1
                assert nxmax >= 0
                assert nxmin >= 0
                assert nymax >= 0
                assert nymin >= 0
                # id x y w h
                nbox = box[0] + ' ' +  str((nxmax - w * 0.5) / img_w) + ' ' + str((nymax - h * 0.5) / img_h) + ' ' + box[3] + ' ' + box[4] + '\n'
                nboxes.append(nbox)

            with  open(anno_write_path, 'w') as wstring:
                wstring.writelines(nboxes)


def mirror(srcimgDir, srcxmlDir, img_save_dir, xml_save_dir, prob=0.5,flip_type=('h', 'v', 'a')):
    if not os.path.exists(img_save_dir):
        os.makedirs(img_save_dir)
    if not os.path.exists(xml_save_dir):
        os.makedirs(xml_save_dir)

    # img_name = os.listdir(img_dir)

    imgpaths = [os.path.join(srcimgDir, p) for p in os.listdir(srcimgDir) if p.endswith(('jpg', 'png', 'jpeg'))]
    if srcxmlDir in ['None', None, '']:
        xmlpaths = [None for _ in range(len(imgpaths))]
    elif len(imgpaths) == len(os.listdir(srcimgDir)):
        xmlpaths = [
            os.path.join(srcxmlDir, p.split('.')[0] + '.xml') if os.path.exists(os.path.join(srcxmlDir, p.split('.')[0] + '.xml'))
            else os.path.join(srcxmlDir, p.split('.')[0] + '.txt') for p in os.listdir(srcimgDir)]

    imgpaths = tqdm(imgpaths,)

    for imgpath,xmlpath  in zip(imgpaths,xmlpaths):
        img_h, img_w = cv2.imread(imgpath).shape[:2]

        suffix=''
        if xmlpath not in (None,'None','') and os.path.exists(xmlpath):  #根据传入的label，自动确定保存label的后缀
            suffix=os.path.splitext(xmlpath)[-1]

        if random.random() <= prob:  # 按照prob概率进行flip
            name = os.path.basename(imgpath)

            # 保存路径
            h_img_write_path = os.path.join(img_save_dir, name.split('.')[0] + '_hflip' + '.' +
                                            name.split('.')[1])
            # 根据出入的label后缀决定写入的文件后缀格式
            h_anno_write_path = os.path.join(xml_save_dir, name.split('.')[0] + '_hflip'+ suffix)

            v_img_write_path = os.path.join(img_save_dir, name.split('.')[0] + '_vflip' + '.' +
                                            name.split('.')[1])
            v_anno_write_path = os.path.join(xml_save_dir, name.split('.')[0] + '_vflip'+ suffix)

            a_img_write_path = os.path.join(img_save_dir, name.split('.')[0] + '_aflip' + '.' +
                                            name.split('.')[1])
            a_anno_write_path = os.path.join(xml_save_dir, name.split('.')[0] + '_aflip' + suffix)


            # 随机选择 h 、v 、a 模式之一进行翻转
            random_choice = random.choice(flip_type)
            for choice in [random_choice]:
                if choice == 'h':
                    h_MirrorImg(imgpath, h_img_write_path)
                    if xmlpath in [None, 'None', '']:  #没传xml文件时，只对img处理
                        continue
                    h_MirrorAnno(xmlpath, h_anno_write_path, h_img_write_path, img_h, img_w)

                elif choice == 'v':
                    v_MirrorImg(imgpath, v_img_write_path)
                    if xmlpath in [None, 'None', '']:
                        continue
                    v_MirrorAnno(xmlpath, v_anno_write_path, v_img_write_path, img_h, img_w)

                elif choice == 'a':
                    a_MirrorImg(imgpath, a_img_write_path)
                    if xmlpath in [None, 'None', '']:
                        continue
                    a_MirrorAnno(xmlpath, a_anno_write_path, a_img_write_path, img_h, img_w)

        imgpaths.set_description_str('fliping process...')


if __name__ == '__main__':

    imgs_path = r'/home/gaoping/桌面/single_car/imgs'
    xmls_path = r'/home/gaoping/桌面/single_car/xmls'
    # xmls_path = ''

    imgsave =  r'/home/gaoping/桌面/single_car/transfer'
    xmlsave =  r'/home/gaoping/桌面/single_car/transfer'
    mirror(imgs_path, xmls_path, imgsave, xmlsave, prob=1,flip_type=( 'h',))
