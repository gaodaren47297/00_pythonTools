import random
import shutil

import cv2
import os
import xml.etree.ElementTree as ET
import numpy as np

#添加椒盐噪声
from tqdm import tqdm

import cv2
import random
def salt_pepper_noise(img,percentage=0.04):
    num=int(percentage*img.shape[0]*img.shape[1])#  椒盐噪声点数量
    random.randint(0, img.shape[0])
    img2=img.copy()
    for i in range(num):
        X=random.randint(0,img2.shape[0]-1)#从0到图像长度之间的一个随机整数,因为是闭区间所以-1
        Y=random.randint(0,img2.shape[1]-1)
        if random.randint(0,1) ==0: #黑白色概率55开
            img2[X,Y] = (255,255,255)#白色
        else:
            img2[X,Y] =(0,0,0)#黑色
    return img2



#高斯噪音
def gasuss_noise(image, mean=0, var=0.001):
    '''
        添加高斯噪声
        mean : 均值
        var : 方差
    '''
    image = np.array(image / 255, dtype=float)
    noise = np.random.normal(mean, var ** 0.5, image.shape)
    out = image + noise
    # if out.min() < 0:
    #     low_clip = -1.
    # else:
    #     low_clip = 0.
    out = np.clip(out, 0, 1.0)
    out = np.uint8(out * 255)
    return out

# 添加盐和胡椒噪音
def add_salt_pepper_noise(image, salt_prob=0.05, pepper_prob=0.05):
    noisy_image = np.copy(image)
    salt = np.random.rand(*image.shape[:2]) < salt_prob
    pepper = np.random.rand(*image.shape[:2]) < pepper_prob
    noisy_image[salt] = 255
    noisy_image[pepper] = 0
    return noisy_image

def augment_noise( srcimgDir, srcxmlDir, img_savedir,xml_savedir,prob=0.5,):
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
        if 1 - prob > random.random():
            continue
        #添加噪音
        if np.random.random()<=0.5:
            nimg=salt_pepper_noise(img)
        else:
            nimg=gasuss_noise(img, mean=0, var=0.01)
        #滤波
        if np.random.random()<=0.33:
            nimg=cv2.blur(nimg, (5, 5))  # 均值滤波
        elif np.random.random()>=0.66:
            nimg = cv2.medianBlur(nimg, 5)  # 中值滤波
        else:
            nimg = cv2.GaussianBlur(nimg, (5, 5),0)  # 高斯滤波

        #保存
        imgname = os.path.basename(imgpath)
        img_save_path = os.path.join(img_savedir, imgname.split('.')[0] + '_noise.' + imgname.split('.')[1])
        cv2.imwrite(img_save_path, nimg)
        # label
        if xmlpath in [None, 'None', '']:  # 没有传入对应标签时，不做标签处理
            continue
        lablename = os.path.basename(xmlpath)
        lable_save_path = os.path.join(xml_savedir, lablename.split('.')[0] + '_noise.' + lablename.split('.')[1])
        # os.copy(xmlpath,lable_save_path)
        shutil.copy(xmlpath, lable_save_path)

if __name__ == '__main__':
    imgs_path = r'/home/gaoping/桌面/single_car/imgs'
    xmls_path = r'/home/gaoping/桌面/single_car/xmls'
    # xmls_path = ''

    imgsave =  r'/home/gaoping/桌面/single_car/transfer'
    xmlsave =  r'/home/gaoping/桌面/single_car/transfer'


    augment_noise(imgs_path, xmls_path, imgsave, xmlsave, prob=1)
