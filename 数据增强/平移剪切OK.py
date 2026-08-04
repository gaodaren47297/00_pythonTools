import random

import cv2
import os
import xml.etree.ElementTree as ET


# 平移
import numpy as np
from tqdm import tqdm


def _shift_pic_bboxes( img, bboxes):
    '''
    参考:https://blog.csdn.net/sty945/article/details/79387054
    平移后的图片要包含所有的框
    输入:
        img:图像array
        bboxes:该图像包含的所有boundingboxs,一个list,每个元素为[x_min, y_min, x_max, y_max],要确保是数值
    输出:
        shift_img:平移后的图像array
        shift_bboxes:平移后的bounding box的坐标list
    '''
    # ---------------------- 平移图像 ----------------------
    w = img.shape[1]
    h = img.shape[0]
    x_min = w  # 裁剪后的包含所有目标框的最小的框
    x_max = 0
    y_min = h
    y_max = 0
    for bbox in bboxes:
        x_min = min(x_min, bbox[0])
        y_min = min(y_min, bbox[1])
        x_max = max(x_max, bbox[2])
        y_max = max(y_max, bbox[3])

    d_to_left = x_min  # 包含所有目标框的最大左移动距离
    d_to_right = w - x_max  # 包含所有目标框的最大右移动距离
    d_to_top = y_min  # 包含所有目标框的最大上移动距离
    d_to_bottom = h - y_max  # 包含所有目标框的最大下移动距离

    # x = random.uniform(-(d_to_left - 1) / 3, (d_to_right - 1) / 3)
    # y = random.uniform(-(d_to_top - 1) / 3, (d_to_bottom - 1) / 3)
    x = random.uniform(-(d_to_left - 1) , (d_to_right - 1) )
    y = random.uniform(-(d_to_top - 1) / 1, (d_to_bottom - 1) / 1)

    M = np.float32([[1, 0, x], [0, 1, y]])  # x为向左或右移动的像素值,正为向右负为向左; y为向上或者向下移动的像素值,正为向下负为向上
    shift_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

    # ---------------------- 平移boundingbox ----------------------
    shift_bboxes = list()
    for bbox in bboxes:
        shift_bboxes.append([bbox[0] + x, bbox[1] + y, bbox[2] + x, bbox[3] + y])

    return shift_img, shift_bboxes

def random_shit(srcimgDir, srcxmlDir, img_savedir,xml_savedir,prob=0.5):

    imgpaths = [os.path.join(srcimgDir, p) for p in os.listdir(srcimgDir) if p.endswith(('jpg', 'png', 'jpeg'))]
    if srcxmlDir in ['None', None, '', ' ']:
        xmlpaths = [None for _ in range(len(imgpaths))]
    elif len(imgpaths) == len(os.listdir(srcimgDir)):
        xmlpaths = [os.path.join(srcxmlDir, p.split('.')[0] + '.xml') if os.path.exists(
            os.path.join(srcxmlDir, p.split('.')[0] + '.xml'))
                    else os.path.join(srcxmlDir, p.split('.')[0] + '.txt') for p in os.listdir(srcimgDir)]

    newtqdm = tqdm(zip(imgpaths, xmlpaths))

    for imgpath, xmlpath in newtqdm:
        img=cv2.imread(imgpath)
        img_h,img_w=img.shape[0],img.shape[1]
        boxes=[]
        if 1-prob>np.random.random():
            continue
        name = os.path.basename(imgpath)
        if xmlpath.lower().strip().endswith('xml'):
            tree = ET.parse(xmlpath)
            root = tree.getroot()
            for box in root.iter('bndbox'):
                xmin = float(box.find('xmin').text)
                ymin = float(box.find('ymin').text)
                xmax = float(box.find('xmax').text)
                ymax = float(box.find('ymax').text)
                boxes.append([xmin,ymin,xmax,ymax])

            shift_img, shift_bboxes=_shift_pic_bboxes(img,boxes)  #boxs [[x,y,x,y],...]

            # 写入图像路径
            output_image_file = os.path.join(img_savedir, name.split('.')[0] + '_shift'+ '.' +
                                             name.split('.')[1])
            cv2.imwrite(output_image_file,shift_img,)

            #label
            root.find('filename').text = os.path.basename(output_image_file)
            root.find('path').text = output_image_file
            for wh in root.iter('size'):  # 更新平移后的w h
                wh.find('width').text = str(int(shift_img.shape[1]))
                wh.find('height').text = str(int(shift_img.shape[0]))
            #change the coord
            for i, box in enumerate(root.iter('bndbox')):
                box.find('xmin').text = str(int(shift_bboxes[i][0]))
                box.find('ymin').text = str(int(shift_bboxes[i][1]))
                box.find('xmax').text = str(int(shift_bboxes[i][2]))
                box.find('ymax').text = str(int(shift_bboxes[i][3]))
                box.set('updated', 'yes')
            # write into new xml
            output_xml_file = os.path.join(xml_savedir, name.split('.')[0] + '_shift' + '.xml')
            tree.write(output_xml_file)

        elif xmlpath.lower().strip().endswith('txt'):   #对txt标签
            with open(xmlpath, 'r') as rstring:
                boxes = rstring.readlines()
                nboxes = []
                if len(boxes) > 0:
                    boxes = [box.strip().split(' ') for box in boxes]
                    for box in boxes:
                        xmin = float(box[1]) * img_w - float(box[3]) * img_w * 0.5
                        ymin = float(box[2]) * img_h - float(box[4]) * img_h * 0.5
                        xmax = xmin + float(box[3]) * img_w
                        ymax = ymin + float(box[4]) * img_h
                        nboxes.append([xmin, ymin, xmax, ymax])
                    shift_img, shift_bboxes = _shift_pic_bboxes(img, nboxes)  # shift_bboxes [[x,y,x,y],...]
                    # 写入图像路径
                    output_image_file = os.path.join(img_savedir, name.split('.')[0] + '_shift' + '.' +
                                                     name.split('.')[1])
                    cv2.imwrite(output_image_file, shift_img, )
                    new_h,new_w= shift_img.shape[:2]
                    new_boxes=[]
                    for i,(box,shift_box) in enumerate(zip(boxes,shift_bboxes)):
                        new_boxes.append(box[0]+' '+str((shift_box[0]+shift_box[2])*0.5/new_w)+' '   #id+x+y+w+h
                                        + str((shift_box[1]+shift_box[3])*0.5/new_h)+' '
                                         +str((shift_box[2]-shift_box[0])/new_w)+' '
                                      + str((shift_box[3] - shift_box[1]) / new_h )+'\n')
                    # 写入标签
                    output_xml_file = os.path.join(xml_savedir,
                                                   name.split('.')[0] + '_shift' + '.txt')
                    with  open(output_xml_file, 'w') as wstring:
                        wstring.writelines(new_boxes)


if __name__ == '__main__':
    imgs_path =r'C:\Users\EDY\Desktop\ttt\img'
    xmls_path = r'C:\Users\EDY\Desktop\ttt\txt'
    # xmls_path = ''
    imgsave = r'C:\Users\EDY\Desktop\ttt\tar'
    xmlsave = r'C:\Users\EDY\Desktop\ttt\tar'
    random_shit(imgs_path, xmls_path, imgsave, xmlsave, prob=1)
