import cv2
import math
import numpy as np
import os
import xml.etree.ElementTree as ET
import random
import xml.dom.minidom as DOC
from skimage import exposure


# 从xml文件中提取bounding box信息, 格式为[[x_min, y_min, x_max, y_max, name]]
def parse_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objs = root.findall('object')
    coords = list()
    for ix, obj in enumerate(objs):
        name = obj.find('name').text
        box = obj.find('bndbox')
        x_min = int(box[0].text)
        y_min = int(box[1].text)
        x_max = int(box[2].text)
        y_max = int(box[3].text)
        coords.append([x_min, y_min, x_max, y_max, name])
    return coords


# 将bounding box信息写入xml文件中, bouding box格式为[[x_min, y_min, x_max, y_max, name]]
def generate_xml(img_name, coords, img_size, out_root_path,name):
    '''
    输入：
        img_name：图片名称，如a.jpg
        coords:坐标list，格式为[[x_min, y_min, x_max, y_max, name]]，name为概况的标注
        img_size：图像的大小,格式为[h,w,c]
        out_root_path: xml文件输出的根路径
    '''
    doc = DOC.Document()  # 创建DOM文档对象

    annotation = doc.createElement('annotation')
    doc.appendChild(annotation)

    title = doc.createElement('folder')
    title_text = doc.createTextNode('VOC2007')
    title.appendChild(title_text)
    annotation.appendChild(title)

    title = doc.createElement('filename')
    title_text = doc.createTextNode(img_name)
    title.appendChild(title_text)
    annotation.appendChild(title)

    source = doc.createElement('source')
    annotation.appendChild(source)

    title = doc.createElement('database')
    title_text = doc.createTextNode('The VOC2007 Database')
    title.appendChild(title_text)
    source.appendChild(title)

    title = doc.createElement('annotation')
    title_text = doc.createTextNode('PASCAL VOC2007')
    title.appendChild(title_text)
    source.appendChild(title)

    size = doc.createElement('size')
    annotation.appendChild(size)

    title = doc.createElement('width')
    title_text = doc.createTextNode(str(img_size[1]))
    title.appendChild(title_text)
    size.appendChild(title)

    title = doc.createElement('height')
    title_text = doc.createTextNode(str(img_size[0]))
    title.appendChild(title_text)
    size.appendChild(title)

    title = doc.createElement('depth')
    title_text = doc.createTextNode(str(img_size[2]))
    title.appendChild(title_text)
    size.appendChild(title)

    for coord in coords:
        object = doc.createElement('object')
        annotation.appendChild(object)

        title = doc.createElement('name')
        title_text = doc.createTextNode(coord[4])
        title.appendChild(title_text)
        object.appendChild(title)

        pose = doc.createElement('pose')
        pose.appendChild(doc.createTextNode('Unspecified'))
        object.appendChild(pose)
        truncated = doc.createElement('truncated')
        truncated.appendChild(doc.createTextNode('1'))
        object.appendChild(truncated)
        difficult = doc.createElement('difficult')
        difficult.appendChild(doc.createTextNode('0'))
        object.appendChild(difficult)

        bndbox = doc.createElement('bndbox')
        object.appendChild(bndbox)
        title = doc.createElement('xmin')
        title_text = doc.createTextNode(str(int(float(coord[0]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)
        title = doc.createElement('ymin')
        title_text = doc.createTextNode(str(int(float(coord[1]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)
        title = doc.createElement('xmax')
        title_text = doc.createTextNode(str(int(float(coord[2]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)
        title = doc.createElement('ymax')
        title_text = doc.createTextNode(str(int(float(coord[3]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)

    # 将DOM对象doc写入文件
    f = open(os.path.join(out_root_path, name + img_name[:-4] + '.xml'), 'w')
    f.write(doc.toprettyxml(indent=''))
    f.close()


# 高斯模糊
def addGaussi(self, img_path, xml_path, img_savedir, xml_savedir):
    k = 0
    for imgs in os.listdir(img_path):
        choice = random.random()
        # 按照enhprob的概率随机
        if choice > self.enhprob:
            continue
        # k += 1
        # if k >= 20:
        #     break
        img = cv2.imread(img_path + '/' + imgs)
        size = random.choice((5, 9, 13))
        Gau_img = cv2.GaussianBlur(img, ksize=(size, size), sigmaX=0, sigmaY=0)
        # 写入图像
        cv2.imwrite(img_savedir + '/' + "Gau_img" + imgs, Gau_img)
        xml = xml_path + '/' + imgs[:-4] + ".xml"
        tree = ET.parse(xml)
        tree.write(xml_savedir + "/Gau_img" + imgs[:-4] + ".xml")

# 调整亮度
def changeLight(self, img_path, xml_path, img_savedir, xml_savedir):
    k=0
    for imgs in os.listdir(img_path):
        choice = random.random()
        # 按照enhprob的概率随机
        if choice > self.enhprob:
            continue
        # k+=1
        # if k>=20:
        #     break
        flag = random.uniform(0.5, 2)  # flag>1为调暗,小于1为调亮
        img = cv2.imread(img_path + '/' + imgs)
        light_img = exposure.adjust_gamma(img, flag)
        cv2.imwrite(img_savedir + '/' + "light_img" + imgs, light_img)
        xml = xml_path + '/' + imgs[:-4] + ".xml"
        tree = ET.parse(xml)
        tree.write(xml_savedir + '/' + "light_img" + imgs[:-4] + ".xml")

# 平移
def shift_pic_bboxes(self, img_path, xml_path, img_savedir, save_path_xml):
    k = 0
    for xmls in os.listdir(xml_path):
        choice = random.random()
        # 按照enhprob的概率随机
        if choice > self.enhprob:
            continue
        # k += 1
        # if k >= 20:
        #     break
        x = xml_path + '/' + xmls
        coords = parse_xml(x)  # 读xml文件
        img = cv2.imread(img_path + '/' + xmls[:-4] + ".jpg")
        names = [coord[4] for coord in coords]
        bboxes = [coord[:4] for coord in coords]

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

        x = random.uniform(-(d_to_left), d_to_right)
        y = random.uniform(-(d_to_top), d_to_bottom)

        M = np.float32([[1, 0, x], [0, 1, y]])  # x为向左或右移动的像素值,正为向右负为向左; y为向上或者向下移动的像素值,正为向下负为向上
        shift_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

        # ---------------------- 平移boundingbox ----------------------
        shift_bboxes = list()
        for bbox in bboxes:
            i = 0
            shift_bboxes.append([bbox[0] + x, bbox[1] + y, bbox[2] + x, bbox[3] + y, names[i]])
            i += 1
        cv2.imwrite(img_savedir + '/' + "shift_img" + xmls[:-4] + ".jpg", shift_img)
        file = xmls[:-4] + ".jpg"
        auged_img = shift_img
        auged_bboxes = shift_bboxes
        name = "shift_img"
        generate_xml(file, auged_bboxes, list(auged_img.shape), save_path_xml,name)

# 裁剪
def crop_img_bboxes(self, img_path,xml_path,  img_savedir, save_path_xml):

    # ---------------------- 裁剪图像 ----------------------
    k = 0
    for imgs in os.listdir(img_path):
        choice = random.random()
        # 按照enhprob的概率随机
        if choice > self.enhprob:
            continue
        # k += 1
        # if k >= 20:
        #     break
        img = cv2.imread(img_path + '/' + imgs)
        w = img.shape[1]
        h = img.shape[0]
        x_min = w  # 裁剪后的包含所有目标框的最小的框
        x_max = 0
        y_min = h
        y_max = 0
        xmlPath = xml_path + '/' + imgs[:-4] + ".xml"
        coords = parse_xml(xmlPath)  # 读xml文件
        names = [coord[4] for coord in coords]
        bboxes = [coord[:4] for coord in coords]
        for bbox in bboxes:
            x_min = min(x_min, bbox[0])
            y_min = min(y_min, bbox[1])
            x_max = max(x_max, bbox[2])
            y_max = max(y_max, bbox[3])

        d_to_left = x_min  # 包含所有目标框的最小框到左边的距离
        d_to_right = w - x_max  # 包含所有目标框的最小框到右边的距离
        d_to_top = y_min  # 包含所有目标框的最小框到顶端的距离
        d_to_bottom = h - y_max  # 包含所有目标框的最小框到底部的距离

        # 随机扩展这个最小框
        crop_x_min = int(x_min - random.uniform(0, d_to_left))
        crop_y_min = int(y_min - random.uniform(0, d_to_top))
        crop_x_max = int(x_max + random.uniform(0, d_to_right))
        crop_y_max = int(y_max + random.uniform(0, d_to_bottom))

        # 确保不要越界
        crop_x_min = max(0, crop_x_min)
        crop_y_min = max(0, crop_y_min)
        crop_x_max = min(w, crop_x_max)
        crop_y_max = min(h, crop_y_max)
        crop_img = img[crop_y_min:crop_y_max, crop_x_min:crop_x_max]

        # ---------------------- 裁剪boundingbox ----------------------
        # 裁剪后的boundingbox坐标计算
        crop_bboxes = list()
        for bbox in bboxes:
            i = 0
            crop_bboxes.append(
                [bbox[0] - crop_x_min, bbox[1] - crop_y_min, bbox[2] - crop_x_min, bbox[3] - crop_y_min, names[i]])
            i += 1
        cv2.imwrite(img_savedir + '/' + "crop_img" + imgs, crop_img)
        auged_img = crop_img
        auged_bboxes = crop_bboxes
        name="crop_img"
        generate_xml(imgs, auged_bboxes, list(auged_img.shape), save_path_xml,name)

##随机遮挡
def erase_Img(self, imgdir, xmldir, save_img, save_xml):
    k = 0
    for file in os.listdir(imgdir):
        choice = random.random()
        # 按照enhprob的概率随机
        if choice > self.enhprob:
            continue
        # k += 1
        # if k >= 20:
        #     break
        file_name, extension = os.path.splitext(file)
        xml_path = os.path.join(xmldir, '%s.xml' % file_name)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        image_path = os.path.join(imgdir, file)
        image = cv2.imread(image_path)
        for obj in root.findall('object'):
            # boundingbox遮挡的方向，参数可修改
            parameters = ['down', 'up', 'left', 'right']
            weights = [0.25, 0.25, 0.25, 0.25]
            erase_orientation = random.choices(parameters, weights=weights, k=1)
            # 遮挡方块的大小，参数可修改
            erase_scope = random.uniform(0.2, 0.3)
            xml_box = obj.find('bndbox')
            xmin = int(xml_box.find('xmin').text)
            xmax = int(xml_box.find('xmax').text)
            ymin = int(xml_box.find('ymin').text)
            ymax = int(xml_box.find('ymax').text)
            box_width = (xmax - xmin)* erase_scope
            box_height = (ymax - ymin)* erase_scope
            mid_x=(xmin+xmax)/2
            mid_y=(ymin+ymax)/2

            if 'down' in erase_orientation:
                ymin = int(ymax - box_height)
                xmin = int(mid_x - box_width)
                xmax = int(mid_x + box_width)
                image[ymin:ymax, xmin:xmax, :] = 125
            if 'up' in erase_orientation:
                ymax = int(ymin + box_height)
                xmin = int(mid_x - box_width)
                xmax = int(mid_x + box_width)
                image[ymin:ymax, xmin:xmax, :] = 125
            if 'left' in erase_orientation:
                ymin = int(mid_y - box_width)
                ymax = int(mid_y + box_width )
                xmax = int(xmin + box_width)
                image[ymin:ymax, xmin:xmax, :] = 125
            if 'right' in erase_orientation:
                ymin = int(mid_y - box_width)
                ymax = int(mid_y + box_width)
                xmin = int(xmax - box_width)
                image[ymin:ymax, xmin:xmax, :] = 125
            cv2.imwrite(os.path.join(save_img, "earse_" + file_name + '.jpg'), image)
            tree.write(os.path.join(save_xml, "earse_" + file_name + '.xml'))





if __name__ == '__main__':
    # 路径修改为自己的
    srcimgDir = r'C:\Users\EDY\Desktop\argutest\img'
    srcxmlDir = r'C:\Users\EDY\Desktop\argutest\xml'

    tarimgDir = r'C:\Users\EDY\Desktop\argutest'  # rm到新文件img路径

    imgpaths=[os.path.join(srcimgDir,p) for p in os.listdir(srcimgDir)]
    xmlpaths=[os.path.join(srcxmlDir,p.split('.')[0]+'.xml') for p in os.listdir(srcimgDir)]


    for img,xml in zip(imgpaths,xmlpaths):

        # print("start rorate!!!")
        angle_list = [45, 90, 135, 180, 225, 270]
        angle_list = [30,]
        rotate(img, xml, tarimgDir, tarimgDir, angle_list)
