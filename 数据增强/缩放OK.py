import random

import cv2
import os
import xml.etree.ElementTree as ET

# 水平镜像翻转
import numpy as np
from tqdm import tqdm
def is_between(number, lower_bound, upper_bound):
    """
    判断一个数是否在两个数的范围之间（包括边界）。

    参数：
    number: 要检查的数
    lower_bound: 下界
    upper_bound: 上界

    返回值：
    如果 number 在 lower_bound 和 upper_bound 之间（包括边界），返回 True；否则返回 False。
    """
    return lower_bound <= number <= upper_bound

def resize(img, anns, scale=(2, 1)):
    h, w, _ = img.shape
    # scale_x, scale_y = scale
    # 随机生成缩放比例
    scale_x,scale_y = np.random.uniform(0.5, 1.4),np.random.uniform(0.5, 1.4)  # 随机缩放到 80% - 120% 之间
    while 0.85<scale_x<1.2 or 0.85<scale_y<1.2 or 0.8<scale_x/scale_y<1.2 or scale_x/scale_y<0.5 or scale_x/scale_y>1.5:
        scale_x, scale_y = np.random.uniform(0.5, 1.5), np.random.uniform(0.5, 1.5)  # 随机缩放到 80% - 120% 之间

    anns_change =np. array(anns.copy())
    # M = np.array([[scale_x, 0, 0], [0, scale_y, 0]], dtype=np.float32)  # 缩放矩阵
    # img_change = cv2.warpAffine(img, M, (int(w * scale_x), int(h * scale_y)))
    # 随机生成缩放后的图像和标签大小
    scaled_height = int(img.shape[0] * scale_y)
    scaled_width = int(img.shape[1] * scale_x)
    img_change = cv2.resize(img, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
    anns_change[:, 0], anns_change[:, 2] = anns_change[:, 0] * scale_x, anns_change[:, 2] * scale_x
    anns_change[:, 1], anns_change[:, 3] = anns_change[:, 1] * scale_y, anns_change[:, 3] * scale_y
    anns_change = np.int32(anns_change)
    return img_change, anns_change







def agument_scale( srcimgDir, srcxmlDir, img_savedir,xml_savedir,prob=0.5):
    imgpaths = [os.path.join(srcimgDir, p) for p in os.listdir(srcimgDir) if p.endswith(('jpg', 'png', 'jpeg'))]
    if srcxmlDir in ['None', None, '', ' ']:
        xmlpaths = [None for _ in range(len(imgpaths))]
    elif len(imgpaths) == len(os.listdir(srcimgDir)):
        xmlpaths = [os.path.join(srcxmlDir, p.split('.')[0] + '.xml') if os.path.exists(
            os.path.join(srcxmlDir, p.split('.')[0] + '.xml'))
                    else os.path.join(srcxmlDir, p.split('.')[0] + '.txt') for p in os.listdir(srcimgDir)]

    newtqdm = tqdm(zip(imgpaths, xmlpaths))
    for imgpath, xmlpath in newtqdm:
        name = os.path.basename(imgpath)
        img=cv2.imread(imgpath)
        boxes = []
        if 1 - prob > np.random.random():
            continue
        if xmlpath.lower().strip().endswith('xml'):
            tree = ET.parse(xmlpath)
            root = tree.getroot()
            for box in root.iter('bndbox'):
                xmin = float(box.find('xmin').text)
                ymin = float(box.find('ymin').text)
                xmax = float(box.find('xmax').text)
                ymax = float(box.find('ymax').text)
                boxes.append([xmin, ymin, xmax, ymax])

            sca_img,sca_boxes=resize(img, boxes, scale=(2, 1))
            # 写入图像路径
            output_image_file = os.path.join(img_savedir, name.split('.')[0] + '_scale' + '.' +
                                             name.split('.')[1])
            cv2.imwrite(output_image_file, sca_img, )

            # label
            root.find('filename').text = os.path.basename(output_image_file)
            root.find('path').text = output_image_file
            for wh in root.iter('size'):  # 更新平移后的w h
                wh.find('width').text = str(int(sca_img.shape[1]))
                wh.find('height').text = str(int(sca_img.shape[0]))
            # change the coord
            for i, box in enumerate(root.iter('bndbox')):
                box.find('xmin').text = str(int(sca_boxes[i][0]))
                box.find('ymin').text = str(int(sca_boxes[i][1]))
                box.find('xmax').text = str(int(sca_boxes[i][2]))
                box.find('ymax').text = str(int(sca_boxes[i][3]))
                box.set('updated', 'yes')
            # write into new xml
            output_xml_file = os.path.join(xml_savedir, name.split('.')[0] + '_scale' + '.xml')
            tree.write(output_xml_file)
        elif xmlpath.lower().strip().endswith('txt'):  # 对txt标签
            img_h,img_w=img.shape[:2]
            with open(xmlpath, 'r') as rstring:
                boxes = rstring.readlines()
                nboxes = []   #存放所有box坐标
                if len(boxes) > 0:
                    boxes = [box.strip().split(' ') for box in boxes]
                    for box in boxes:
                        xmin = float(box[1]) * img_w - float(box[3]) * img_w * 0.5
                        ymin = float(box[2]) * img_h - float(box[4]) * img_h * 0.5
                        xmax = xmin + float(box[3]) * img_w
                        ymax = ymin + float(box[4]) * img_h
                        nboxes.append([xmin, ymin, xmax, ymax])

                    sca_img,sca_boxes=resize(img, nboxes, scale=(2, 1)) # shift_bboxes [[x,y,x,y],...]
                    # 写入图像路径
                    output_image_file = os.path.join(img_savedir, name.split('.')[0] + '_scale' + '.' +
                                                     name.split('.')[1])
                    cv2.imwrite(output_image_file, sca_img, )
                    new_h, new_w = sca_img.shape[:2]
                    new_boxes = []
                    for i, (box, shift_box) in enumerate(zip(boxes, sca_boxes)):
                        new_boxes.append(box[0] + ' ' + str((shift_box[0] + shift_box[2]) * 0.5 / new_w) + ' '  # id+x+y+w+h
                                         + str((shift_box[1] + shift_box[3]) * 0.5 / new_h) + ' '
                                         + str((shift_box[2] - shift_box[0]) / new_w) + ' '
                                         + str((shift_box[3] - shift_box[1]) / new_h) + '\n')
                    # 写入标签
                    output_xml_file = os.path.join(xml_savedir,
                                                   name.split('.')[0] + '_scale' + '.txt')
                    with  open(output_xml_file, 'w') as wstring:
                        wstring.writelines(new_boxes)

if __name__ == '__main__':
    imgs_path =r'C:\Users\EDY\Desktop\ttt\img'
    xmls_path = r'C:\Users\EDY\Desktop\ttt\xml'
    # xmls_path = ''
    imgsave = r'C:\Users\EDY\Desktop\ttt\tar'
    xmlsave = r'C:\Users\EDY\Desktop\ttt\tar'
    agument_scale(imgs_path, xmls_path, imgsave, xmlsave, prob=1)
