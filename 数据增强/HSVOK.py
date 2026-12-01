import random
import shutil

import cv2
import os
import xml.etree.ElementTree as ET
from tqdm import tqdm

import numpy as np

def augment_hsv( srcimgDir, srcxmlDir, img_savedir,xml_savedir,prob=0.5, hgain=0.03, sgain=0.5, vgain=0.5):
    """
    HSV color-space augmentation
    :param image:       待增强的图片
    :param hgain:       HSV 中的 h 扰动系数，yolov5：0.015
    :param sgain:       HSV 中的 s 扰动系数，yolov5：0.7
    :param vgain:       HSV 中的 v 扰动系数，yolov5：0.4
    :return:
    """
    imgpaths = [os.path.join(srcimgDir, p) for p in os.listdir(srcimgDir) if p.endswith(('jpg', 'png', 'jpeg'))]
    if srcxmlDir in ['None', None, '', ' ']:
        xmlpaths = [None for _ in range(len(imgpaths))]
    elif len(imgpaths) == len(os.listdir(srcimgDir)):
        xmlpaths = [os.path.join(srcxmlDir, p.split('.')[0] + '.xml') if os.path.exists(
            os.path.join(srcxmlDir, p.split('.')[0] + '.xml'))
                    else os.path.join(srcxmlDir, p.split('.')[0] + '.txt') for p in os.listdir(srcimgDir)]

    newtqdm = tqdm(zip(imgpaths, xmlpaths))

    for imgpath, xmlpath in newtqdm:
        img = cv2.imread(imgpath)
        if 1-prob > random.random():
            continue
        if hgain or sgain or vgain:
            # 随机取-1到1三个实数，乘以 hsv 三通道扰动系数
            # r:【1-gain ~ 1+gain】
            r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1  # random gains

            image_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            # cv2.split：通道拆分
            # h:[0~180], s:[0~255], v:[0~255]
            hue, sat, val = cv2.split(image_hsv)
            dtype = img.dtype  # uint8

            # 构建查找表
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

            # cv2.LUT：dst(I) = lut(src(I) + d)，d为常数0 / 128
            hue = cv2.LUT(hue, lut_hue)
            sat = cv2.LUT(sat, lut_sat)
            val = cv2.LUT(val, lut_val)

            # 通道合并
            image_hsv = cv2.merge((hue, sat, val)).astype(dtype)

            # 将 hsv 格式转为 BGR 格式
            image_dst = cv2.cvtColor(image_hsv, cv2.COLOR_HSV2BGR)
            #存储
            imgname=os.path.basename(imgpath)
            img_save_path=os.path.join(img_savedir,imgname.split('.')[0]+'_HSV.'+imgname.split('.')[1])
            cv2.imwrite(img_save_path,image_dst)

            #label
            if xmlpath in [None,'None','']:   #没有传入对应标签时，不做标签处理
                continue
            lablename=os.path.basename(xmlpath)
            lable_save_path = os.path.join(xml_savedir, lablename.split('.')[0] + '_HSV.' + lablename.split('.')[1])
            # os.copy(xmlpath,lable_save_path)
            shutil.copy(xmlpath,lable_save_path)
            # return image_dst
        # else:
        #     return image




if __name__ == '__main__':
    imgs_path = r'/home/gaoping/桌面/single_car/imgs'
    xmls_path = r'/home/gaoping/桌面/single_car/xmls'
    # xmls_path = ''

    imgsave =  r'/home/gaoping/桌面/single_car/transfer'
    xmlsave =  r'/home/gaoping/桌面/single_car/transfer'
    augment_hsv(imgs_path, xmls_path, imgsave, xmlsave,prob=1, hgain=0.05, sgain=0.05, vgain=0.5)


