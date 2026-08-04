import os
import cv2 as cv
import xml.etree.ElementTree as ET
import random
import numpy as np
from PIL import ImageFont,ImageDraw,Image


# def show_chinese(img, text, pos):
#     img_pil = Image.fromarray(img[:, :, ::-1])
#     font = ImageFont.truetype(font='msyh.ttc', size=25)
#     draw = ImageDraw.Draw(img_pil)
#     draw.text(pos, text, font=font, fill=(255, 0, 0))  # PIL中RGB=(255,0,0)表示红色
#     img_cv = np.array(img_pil)  # PIL图片转换为numpy
#     img = cv.cvtColor(img_cv, cv.COLOR_RGB2BGR)  # PIL格式转换为OpenCV的BGR格式
#     return img
def show_chinese(imgsrc, text, pos):
    img_font=np.zeros(imgsrc.shape,dtype=np.uint8)
    img_font = Image.fromarray(img_font)
    font = ImageFont.truetype(font='simhei.ttf', size=35)
    draw = ImageDraw.Draw(img_font)

    draw.text(pos, text, font=font, fill=(1, 1, 255),embedded_color=True)  # PIL中RGB=(255,0,0)表示红色
    img_font = np.array(img_font)  # PIL图片转换为numpy
    # img_font = cv.cvtColor(img_font, cv.COLOR_RGB2BGR)  # PIL格式转换为OpenCV的BGR格式
    return img_font



###实现对标注好的数据集进行验证（验证标注情况的实际情况）
def show_label_inImg(imgDir, labelDir, classes:list=None):
    # k=0
    imgfiles = os.listdir(imgDir)
    for imgfile in imgfiles:
        if random.random()<0.2:
            continue

        imgPath=os.path.join(imgDir,imgfile)
        img = cv.imread(imgPath)
        #实现同一个类别使用同一种颜色
        colordic={}

        #自动判别是txt还是xml
        path_txt=os.path.join(labelDir,os.path.splitext(imgfile)[0]+".txt")
        path_xml=os.path.join(labelDir,os.path.splitext(imgfile)[0]+".xml")
        labePath=path_txt if os.path.exists(path_txt) else path_xml
        if labePath.endswith('xml'):
            root = ET.parse(labePath).getroot()
            objects = root.findall('object')
            for obj in objects:
                bbox = obj.find('bndbox')
                xmin = int(float(bbox.find('xmin').text.strip()))
                ymin = int(float(bbox.find('ymin').text.strip()))
                xmax = int(float(bbox.find('xmax').text.strip()))
                ymax = int(float(bbox.find('ymax').text.strip()))
                clsname = obj.find('name').text
               #自动分配颜色值
                if clsname not in list(colordic.keys()):
                    colordic[clsname]=[random.randint(30,255) for _ in range(3)]
                labelimg=cv.rectangle(img, (xmin, ymin), (xmax, ymax), colordic[clsname], 2)    #labelled
                txtres=show_chinese(labelimg, clsname,(int(xmin)+1, ymin-40 ))
                labelimg[txtres>0]=txtres[txtres>0]
                # cv.putText(labelimg,clsname,(int(xmin)+1, ymin-15 ),cv.FONT_ITALIC,1,(0,0,255),2)
        if labePath.endswith("txt"):
            width=img.shape[1]
            height=img.shape[0]
            with open(labePath) as rstring:
                lines=rstring.readlines()
                for line in lines:
                    clsnum,xc,yc,w,h=[float(i) for i in line.strip().split()]
                    if int(clsnum) not in list(colordic.keys()):
                        colordic[int(clsnum)] = [random.randint(30, 255) for _ in range(3)]
                    w=w*width
                    h=h*height
                    xmin=int(xc*width-0.5*w)
                    xmax=int(xc*width+0.5*w)
                    ymin=int(yc*height-0.5*h)
                    ymax=int(yc*height+0.5*h)
                    labelimg=cv.rectangle(img, (xmin, ymin), (xmax, ymax), colordic[int(clsnum)], 2)
                    txtres=show_chinese(labelimg, classes[int(clsnum)],(int(xmin)+1, ymin-40))
                    labelimg[txtres > 0] = txtres[txtres > 0]
        cv.namedWindow(imgfile,cv.WINDOW_KEEPRATIO)
        cv.resizeWindow(imgfile,1080,762)
        cv.imshow(imgfile, labelimg)
        cv.waitKey()
        cv.destroyWindow(imgfile)

if __name__ == '__main__':
    imgDir=r'D:\transeData\images\train2017'          #图片所在文件夹,不能有中文
    labelDir=r'D:\transeData\labels\train2017'            #label所在文件夹,不能有中文

    # 如果是yolo格式，必须传入classes参数
    classes = ["wheelchair", "stroller"]
    show_label_inImg(imgDir, labelDir,classes)
