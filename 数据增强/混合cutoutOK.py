import shutil

import cv2
import os
import xml.etree.ElementTree as ET

# 水平镜像翻转
from tqdm import tqdm

import torch
import numpy as np


"""Randomly mask out one or more patches from an image.
Args:
    n_holes (int): Number of patches to cut out of each image.
    length (int): The length (in pixels) of each square patch.
"""

def cutout_img2(img, n_holes=1, ):
    """Randomly cut out a rectangle from the original img.
    Args:
        img (ndarray): Image to be cutout.
        shape (tuple[int]): Expected cutout shape (h, w).
        pad_val (float | tuple[int | float]): Values to be filled in the
            cut area. Defaults to 0.
    Returns:
        ndarray: The cutout image.
    """
    img_cutout = img.copy()
    for _ in range(n_holes):
        img_h, img_w = img.shape[:2]
        cut_h, cut_w = np.random.randint(int(img_h*0.03),int(img_h*0.05)), np.random.randint(int(img_w*0.03),int(img_w*0.05))
        y0 = np.random.uniform(img_h)
        x0 = np.random.uniform(img_w)
        y1 = int(max(0, y0 - cut_h / 2.))
        x1 = int(max(0, x0 - cut_w / 2.))
        y2 = min(img_h, y1 + cut_h)
        x2 = min(img_w, x1 + cut_w)
        img_cutout[y1:y2, x1:x2,0] = np.random.randint(0,255)   #每个通道分别赋予一个值
        img_cutout[y1:y2, x1:x2,1] = np.random.randint(0,255)
        img_cutout[y1:y2, x1:x2,2] = np.random.randint(0,255)

    return img_cutout


def cutout( srcimgDir, srcxmlDir, img_savedir,xml_savedir,prob=0.5,n_holes=2,):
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
        if 1 - prob > np.random.random():
            continue
        cutimg=cutout_img2(img,n_holes)
        # cutimg=cutout_img(img,n_holes,length)

        # 保存
        imgname = os.path.basename(imgpath)
        img_save_path = os.path.join(img_savedir, imgname.split('.')[0] + '_cutout.' + imgname.split('.')[1])
        cv2.imwrite(img_save_path, cutimg)
        # label
        if xmlpath in [None, 'None', '']:  # 没有传入对应标签时，不做标签处理
            continue
        lablename = os.path.basename(xmlpath)
        lable_save_path = os.path.join(xml_savedir, lablename.split('.')[0] + '_cutout.' + lablename.split('.')[1])
        # os.copy(xmlpath,lable_save_path)
        shutil.copy(xmlpath, lable_save_path)



if __name__ == '__main__':
    imgs_path =r'C:\Users\EDY\Desktop\ttt\img'
    xmls_path = r'C:\Users\EDY\Desktop\ttt\txt'
    # xmls_path = ''
    imgsave = r'C:\Users\EDY\Desktop\ttt\tar'
    xmlsave = r'C:\Users\EDY\Desktop\ttt\tar'
    cutout(imgs_path, xmls_path, imgsave, xmlsave, prob=1,n_holes=5)
