#!/usr/bin/env python

import cv2
import math
import numpy as np
import os
import pdb
import xml.etree.ElementTree as ET

from tqdm import tqdm


class ImgRotated():
    def __init__(self,anglelist,prob=0.5):
        self.anglelist = anglelist
        self.prob = prob

    # rotate sing img
    def rotate_image(self, src, angle, scale=1.):
        w = src.shape[1]
        h = src.shape[0]
        # convet angle into rad
        rangle = np.deg2rad(angle)  # angle in radians
        # calculate new image width and height
        nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)) * scale
        nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale
        # ask OpenCV for the rotation matrix
        rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
        # calculate the move from the old center to the new center combined
        # with the rotation
        rot_move = np.dot(rot_mat, np.array([(nw - w) * 0.5, (nh - h) * 0.5, 0]))
        # the move only affects the translation, so update the translation
        # part of the transform
        rot_mat[0, 2] += rot_move[0]
        rot_mat[1, 2] += rot_move[1]
        # map
        return cv2.warpAffine(
            src, rot_mat, (int(math.ceil(nw)), int(math.ceil(nh))),
            flags=cv2.INTER_LANCZOS4) ,nw,nh


    # rotate single xml
    def rotate_xml(self, src, xmin, ymin, xmax, ymax, angle, scale=1.):
        w = src.shape[1]
        h = src.shape[0]
        rangle = np.deg2rad(angle)  # angle in radians
        # now calculate new image width and height
        # get width and heigh of changed image
        nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)) * scale
        nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale
        # ask OpenCV for the rotation matrix
        rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
        # calculate the move from the old center to the new center combined
        # with the rotation
        rot_move = np.dot(rot_mat, np.array([(nw - w) * 0.5, (nh - h) * 0.5, 0]))
        # the move only affects the translation, so update the translation
        # part of the transform
        rot_mat[0, 2] += rot_move[0]
        rot_mat[1, 2] += rot_move[1]
        # rot_mat: the final rot matrix
        # get the four center of edges in the initial martix，and convert the coord
        point1 = np.dot(rot_mat, np.array([(xmin + xmax) / 2, ymin, 1]))
        point2 = np.dot(rot_mat, np.array([xmax, (ymin + ymax) / 2, 1]))
        point3 = np.dot(rot_mat, np.array([(xmin + xmax) / 2, ymax, 1]))
        point4 = np.dot(rot_mat, np.array([xmin, (ymin + ymax) / 2, 1]))
        # concat np.array
        concat = np.vstack((point1, point2, point3, point4))
        # change type
        concat = concat.astype(np.int32)
        # print(concat)
        rx, ry, rw, rh = cv2.boundingRect(concat)
        return rx, ry, rw, rh

    def process_img(self, srcimgDir, srcxmlDir, img_savedir,xml_savedir):
        # assign the rot angles
        #建立文件夹
        if not os.path.exists(img_savedir):
            os.makedirs(img_savedir)
        if not os.path.exists(xml_savedir):
            os.makedirs(xml_savedir)

        xmlpaths=[]
        imgpaths=[]


        files = [file for file in os.listdir(srcimgDir) if file.endswith(('jpg', 'png', 'jpeg'))]

        for file in files:
            name=file.rsplit('.',1)[0]
            if  srcxmlDir in ['None', None,'',' ']:   #只对图片做旋转
                imgpaths.append(os.path.join(srcimgDir,file))
                xmlpaths.append(None)

            elif os.path.exists(os.path.join(srcxmlDir, name + '.xml')):
                imgpaths.append(os.path.join(srcimgDir, file))
                xmlpaths.append(os.path.join(srcxmlDir, name + '.xml'))

            elif os.path.exists(os.path.join(srcxmlDir, name + '.txt')):
                imgpaths.append(os.path.join(srcimgDir, file))
                xmlpaths.append(os.path.join(srcxmlDir, name + '.txt'))
            else:
                print(f"{file}无对应的标签存在，不做旋转处理")

        imgpaths = tqdm(imgpaths)
        for imgpath, xmlpath in zip(imgpaths, xmlpaths):
            name = os.path.basename(imgpath)
            #按一定概率旋转
            if  self.prob < np.random.random():
                continue

            # 旋转角度从anglelist中随机选择一个
            for angle in [np.random.choice(self.anglelist) ]:
                # img_path = os.path.join(imgs_path, img_name)
                img = cv2.imread(imgpath)
                if img is None:
                    print(f"Error: {imgpath}读取失败.")
                    continue
                img_h,img_w=img.shape[:2]
                rotated_img ,nw,nh= self.rotate_image(img, angle)
                # 写入图像
                output_image_file = os.path.join(img_savedir, name.split('.')[0] + '_rorated' + str(angle) + '.' +
                                                 name.split('.')[1])
                cv2.imwrite(output_image_file, rotated_img)

                if xmlpath is None :   #没有xmlpath时，只对图片操作。
                    continue

                if xmlpath.lower().strip().endswith('xml'):
                    tree = ET.parse(xmlpath)
                    root = tree.getroot()
                    root.find('filename').text=os.path.basename(output_image_file)
                    if root.find('path') :
                        root.find('path').text=output_image_file
                    for wh in root.iter('size'):     #更新旋转后的w h
                        wh.find('width').text=str(int(nw))
                        wh.find('height').text=str(int(nh))

                    for box in root.iter('bndbox'):
                        xmin = float(box.find('xmin').text)
                        ymin = float(box.find('ymin').text)
                        xmax = float(box.find('xmax').text)
                        ymax = float(box.find('ymax').text)
                        x, y, w, h = self.rotate_xml(img, xmin, ymin, xmax, ymax, angle)
                        # change the coord
                        box.find('xmin').text = str(x)
                        box.find('ymin').text = str(y)
                        box.find('xmax').text = str(x + w)
                        box.find('ymax').text = str(y + h)
                        box.set('updated', 'yes')
                    # write into new xml
                    output_xml_file = os.path.join(xml_savedir, name.split('.')[0] + '_rorated' + str(angle) + '.xml')
                    tree.write(output_xml_file)
                    # print("[%s] %s is processed." % (angle, name))
                elif xmlpath.lower().strip().endswith('txt'):   #对txt标签
                    with open(xmlpath,'r') as rstring:
                        boxes=rstring.readlines()
                        nboxes=[]
                        if len(boxes)>0:
                            for box in boxes:
                                box=box.strip().split(' ')
                                xmin=float(box[1])*img_w-float(box[3])*img_w*0.5
                                ymin=float(box[2])*img_h-float(box[4])*img_h*0.5
                                xmax=xmin+float(box[3])*img_w
                                ymax=ymin+float(box[4])*img_h

                                x, y, w, h = self.rotate_xml(img, xmin, ymin, xmax, ymax, angle)   #lx,ty,w,h
                                nbox=box[0]+' '+str((x+w*0.5)/nw)+' '+str((y+h*0.5)/nh)+' '+str(w/nw)+' '+str(h/nh)+'\n'
                                nboxes.append(nbox)
                        else:
                            nboxes=boxes
                        #写入标签
                        output_xml_file = os.path.join(xml_savedir,
                                                       name.split('.')[0] + '_rorated' + str(angle) + '.txt')
                        with  open(output_xml_file,'w') as wstring:
                            wstring.writelines(nboxes)
                    # print("[%s] %s is processed." % (angle, name))
            imgpaths.set_description('图像旋转数据增强中：')


if __name__ == '__main__':

    # for i in ['train2017buhaofen','train2017negative','train2017outdoor','train2017pet']:    #0.8
    # for i in [ 'train2017csdn']:    #'train2017csdn'   0.3
    # for i in [ 'train2017permonth']:    #'train2017permonth'   0.5
    #     imgs_path =r'E:\01project\02project_motorcycle\transeDataV2\images\{}'.format(i)
    #     xmls_path = r'E:\01project\02project_motorcycle\transeDataV2\labels\{}'.format(i)
    #     imgsave =r'E:\01project\02project_motorcycle\transeDataV2\images\argudataimgs1'
    #     xmlsave = r'E:\01project\02project_motorcycle\transeDataV2\labels\argudataimgs1'




    imgs_path = r'/home/gaoping/桌面/single_car/imgs'
    xmls_path = r'/home/gaoping/桌面/single_car/xmls'
    # xmls_path = ''

    imgsave =  r'/home/gaoping/桌面/single_car/transfer'
    xmlsave =  r'/home/gaoping/桌面/single_car/transfer'

    angle_list = [90,-90]    #只能按照90的倍数旋转，其它角度对应的标签框不准
    imgrotated = ImgRotated(angle_list,prob=1)
    imgrotated.process_img(imgs_path, xmls_path, imgsave,xmlsave)