import random

import cv2
import os
import xml.etree.ElementTree as ET

import numpy as np
from tqdm import tqdm
import torch
# 下述代码来自于mmclassification/mmcls/models/utils/augment/cutmix.py
def mixup(self, img, gt_label):
    # 将gt_label转换成one-hot编码
    one_hot_gt_label = one_hot_encoding(gt_label, self.num_classes)
    # 参数lambda 生成
    lam = np.random.beta(self.alpha, self.alpha)
    # 将0~n-1（包括0和n-1）随机打乱后获得的数字序列
    batch_size = img.size(0)
    index = torch.randperm(batch_size)

    # 生成mask  M
    (bby1, bby2, bbx1,
     bbx2), lam = self.cutmix_bbox_and_lam(img.shape, lam)
    # 填充
    img[:, :, bby1:bby2, bbx1:bbx2] = \
        img[index, :, bby1:bby2, bbx1:bbx2]
    # 分类结果按照一定比例分配
    mixed_gt_label = lam * one_hot_gt_label + (
        1 - lam) * one_hot_gt_label[index, :]
    return img, mixed_gt_label


def mixup_data(x, y, alpha=1.0):
    # 随机生成一个 beta 分布的参数 lam，用于生成随机的线性组合，以实现 mixup 数据扩充。
    lam = np.random.beta(alpha, alpha)
    # 生成一个随机的序列，用于将输入数据进行 shuffle。
    batch_size = x.size()[0]
    index = torch.randperm(batch_size)
    # 得到混合后的新图片
    mixed_x = lam * x + (1 - lam) * x[index, :]
    # 得到混图对应的两类标签
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam



if __name__ == '__main__':
    imgs_path =r'C:\Users\EDY\Desktop\ttt\img'
    xmls_path = r'C:\Users\EDY\Desktop\ttt\xml'
    # xmls_path = ''
    imgsave = r'C:\Users\EDY\Desktop\ttt\tar'
    xmlsave = r'C:\Users\EDY\Desktop\ttt\tar'
    mixup(imgs_path, xmls_path, imgsave, xmlsave, prob=1)
