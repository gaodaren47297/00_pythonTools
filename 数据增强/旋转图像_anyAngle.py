import random

import cv2
import math
import numpy as np
import os
import glob
import json
import shutil
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import ElementTree, Element
from typing import Optional,List,Union

from tqdm import tqdm


def getRotatedImg(du_angle,img_path,img_write_path):
    img = cv2.imread(img_path)
    rows, cols = img.shape[:2]
    a, b = cols / 2, rows / 2
    M = cv2.getRotationMatrix2D((a, b), du_angle, 1)
    rotated_img = cv2.warpAffine(img, M, (cols, rows))  # 旋转后的图像保持大小不变
    cv2.imwrite(img_write_path,rotated_img)
    return a,b

def getRotatedAnno(Pi_angle,a,b,anno_path,anno_write_path):
    tree = ET.parse(anno_path)
    root = tree.getroot()
    objects = root.findall("object")
    for obj in objects:
        bbox = obj.find('bndbox')
        x1 = float(bbox.find('xmin').text) - 1
        y1 = float(bbox.find('ymin').text) - 1
        x2 = float(bbox.find('xmax').text) - 1
        y2 = float(bbox.find('ymax').text) - 1



        #方法1-----------------------------
        '''
         x3=x1
        y3=y2
        x4=x2
        y4=y1
        X1 = (x1 - a) * math.cos(Pi_angle) - (y1 - b) * math.sin(Pi_angle) + a
        Y1 = (x1 - a) * math.sin(Pi_angle) + (y1 - b) * math.cos(Pi_angle) + b

        X2 = (x2 - a) * math.cos(Pi_angle) - (y2 - b) * math.sin(Pi_angle) + a
        Y2 = (x2 - a) * math.sin(Pi_angle) + (y2 - b) * math.cos(Pi_angle) + b

        X3 = (x3 - a) * math.cos(Pi_angle) - (y3 - b) * math.sin(Pi_angle) + a
        Y3 = (x3 - a) * math.sin(Pi_angle) + (y3 - b) * math.cos(Pi_angle) + b

        X4 = (x4 - a) * math.cos(Pi_angle) - (y4 - b) * math.sin(Pi_angle) + a
        Y4 = (x4 - a) * math.sin(Pi_angle) + (y4 - b) * math.cos(Pi_angle) + b

        X_MIN=min(X1,X2,X3,X4)
        X_MAX = max(X1, X2, X3, X4)
        Y_MIN = min(Y1, Y2, Y3, Y4)
        Y_MAX = max(Y1, Y2, Y3, Y4)
        '''
        # 方法2-----------------------------
        corners = np.array([
            [xmin, ymin],
            [xmin, ymax],
            [xmax, ymin],
            [xmax, ymax]
        ], dtype=np.float32)

        # 转换为齐次坐标
        corners_homogeneous = np.column_stack((corners, np.ones(4)))

        # 应用旋转矩阵
        rotated_corners = np.dot(M, corners_homogeneous.T).T

        # 计算旋转后的最小外接矩形
        new_xmin = max(0, np.min(rotated_corners[:, 0]))
        new_ymin = max(0, np.min(rotated_corners[:, 1]))
        new_xmax = min(new_w, np.max(rotated_corners[:, 0]))
        new_ymax = min(new_h, np.max(rotated_corners[:, 1]))

        # 确保边界框有效（宽度和高度>0）
        if new_xmax - new_xmin > 1 and new_ymax - new_ymin > 1:
            rotated_bboxes.append((new_xmin, new_ymin, new_xmax, new_ymax))




        bbox.find('xmin').text=str(int(X_MIN))
        bbox.find('ymin').text=str(int(Y_MIN))
        bbox.find('xmax').text=str(int(X_MAX))
        bbox.find('ymax').text=str(int(Y_MAX))

    tree.write(anno_write_path)  # 保存修改后的XML文件

def rotate_sigle(angle,img_dir,anno_dir,img_write_dir,anno_write_dir):
    if not os.path.exists(img_write_dir):
        os.makedirs(img_write_dir)

    if not os.path.exists(anno_write_dir):
        os.makedirs(anno_write_dir)

    Pi_angle = -angle * math.pi / 180.0  # 弧度制，后面旋转坐标需要用到，注意负号！！！
    img_names=os.listdir(img_dir)
    for img_name in img_names:
        img_path=os.path.join(img_dir,img_name)
        img_write_path=os.path.join(img_write_dir,img_name[:-4]+'R'+str(angle)+'.jpg')
        #
        anno_path=os.path.join(anno_dir,img_name[:-4]+'.xml')
        anno_write_path = os.path.join(anno_write_dir, img_name[:-4]+'R'+str(angle)+'.xml')
        #
        a,b=getRotatedImg(Pi_angle,img_path,img_write_path)
        getRotatedAnno(Pi_angle,a,b,anno_path,anno_write_path)


def rotate( img_dir, anno_dir, outpu_dir,angle:Union[int,List]):

    # 旋转较度
    if isinstance(angle,int):
        angle = [angle]
    files=[i for i in os.listdir(img_dir) if i.endswith(('.jpg','.bmp','.png','.jpeg'))]

    imgs_dir=outpu_dir+'/imgs'
    xmldir=outpu_dir+'/xmls'
    os.makedirs(imgs_dir,exist_ok=True)
    os.makedirs(xmldir,exist_ok=True)

    for file in tqdm(files):
        img_path=os.path.join(img_dir,file)
        file_xmlname=file.split(".")[0]+'.xml'
        anno_path=os.path.join(anno_dir,file_xmlname)
        angle_choice=random.choice(angle)   #每次随机选取一个角度旋转
        Pi_angle = -angle_choice * math.pi / 180.0  # 弧度制，后面旋转坐标需要用到，注意负号！！！


        if not os.path.exists(anno_path):
            print(fr'{file_xmlname}:标签文件不存，不对图像进行旋转增强')
            continue   #对应标签不存在时，不进行旋转
        elif anno_dir in [None,'']:
            anno_path=None    #不带标签，只有图片进行旋转的情况

        img_write=os.path.join(imgs_dir,"R"+str(angle_choice)+'_'+file)
        anno_write=os.path.join(xmldir,"R"+str(angle_choice)+'_'+file_xmlname)
        a,b=getRotatedImg(angle_choice,img_path,img_write)
        if anno_path is not None:
            getRotatedAnno(Pi_angle,a,b,anno_path,anno_write)


if __name__ == '__main__':
    angle=[30,45,90]


    # 原始图片地址
    img_dir = r'C:\Users\Administrator\Desktop\555'
    # 原始标签地址
    anno_dir = r'C:\Users\Administrator\Desktop\555'
    # 旋转后图片地址
    img_write_dir = r'C:\Users\Administrator\Desktop\555\rotated'


    rotate( img_dir, anno_dir, img_write_dir,angle)


    # 示例用法
    input_img_dir = r'C:\Users\Administrator\Desktop\555'
    input_xml_dir = r'C:\Users\Administrator\Desktop\555'
    output_img_dir =  r'C:\Users\Administrator\Desktop\555\rotated'
    output_xml_dir =  r'C:\Users\Administrator\Desktop\555\rotated'
    angle_list = [-30, -15, 15, 30, 45, 60, 90, 180]  # 可旋转的角度列表