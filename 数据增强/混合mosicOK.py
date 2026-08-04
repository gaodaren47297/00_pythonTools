import random

import cv2
import os
import xml.etree.ElementTree as ET
from lxml import etree, objectify

from xml.etree import ElementTree as ET  # xml文件解析方法
import numpy as np
import cv2

# （3）处理超出边缘的检测框
from tqdm import tqdm


def merge_bboxes(bboxes, cutx, cuty):
    # 保存修改后的检测框
    merge_box = []

    # 遍历每张图像，共4个
    for i, box in enumerate(bboxes):

        # 每张图片中需要删掉的检测框
        index_list = []

        # 遍历每张图的所有检测框,index代表第几个框
        for index, box in enumerate(box[0]):

            # axis=1纵向删除index索引指定的列，axis=0横向删除index指定的行
            # box[0] = np.delete(box[0], index, axis=0)

            # 获取每个检测框的宽高
            # x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

            # 如果是左上图，修正右侧和下侧框线
            if i == 0:
                # 如果检测框左上坐标点不在第一部分中，就忽略它
                if x1 > cutx or y1 > cuty:
                    index_list.append(index)

                    # 如果检测框右下坐标点不在第一部分中，右下坐标变成边缘点
                if y2 >= cuty and y1 <= cuty:
                    y2 = cuty
                    if y2 - y1 < 5:
                        index_list.append(index)

                if x2 >= cutx and x1 <= cutx:
                    x2 = cutx
                    # 如果修正后的左上坐标和右下坐标之间的距离过小，就忽略这个框
                    if x2 - x1 < 5:
                        index_list.append(index)

                        # 如果是右上图，修正左侧和下册框线
            if i == 1:
                if x2 < cutx or y1 > cuty:
                    index_list.append(index)

                if y2 >= cuty and y1 <= cuty:
                    y2 = cuty
                    if y2 - y1 < 5:
                        index_list.append(index)

                if x1 <= cutx and x2 >= cutx:
                    x1 = cutx
                    if x2 - x1 < 5:
                        index_list.append(index)

                        # 如果是左下图
            if i == 2:
                if x1 > cutx or y2 < cuty:
                    index_list.append(index)

                if y1 <= cuty and y2 >= cuty:
                    y1 = cuty
                    if y2 - y1 < 5:
                        index_list.append(index)

                if x1 <= cutx and x2 >= cutx:
                    x2 = cutx
                    if x2 - x1 < 5:
                        index_list.append(index)

                        # 如果是右下图
            if i == 3:
                if x2 < cutx or y2 < cuty:
                    index_list.append(index)

                if x1 <= cutx and x2 >= cutx:
                    x1 = cutx
                    if x2 - x1 < 5:
                        index_list.append(index)

                if y1 <= cuty and y2 >= cuty:
                    y1 = cuty
                    if y2 - y1 < 5:
                        index_list.append(index)

                        # 更新坐标信息
            bboxes[i][0][index][:4] = [x1, y1, x2, y2]  # 更新第i张图的第index个检测框的坐标

        # 删除不满足要求的框，并保存
        merge_box.append(np.delete(bboxes[i][0], index_list, axis=0))

    # 返回坐标信息
    return merge_box


# （1）对传入的四张图片数据增强
def get_random_data(imgs_list, input_shape):
    h, w = input_shape  # 获取图像的宽高

    '''设置拼接的分隔线位置'''
    min_offset_x = 0.4
    min_offset_y = 0.4
    scale_low = 1 - min(min_offset_x, min_offset_y)  # 0.6
    scale_high = scale_low + 0.2  # 0.8

    image_datas = []  # 存放图像信息
    box_datas = []  # 存放检测框信息
    index = 0  # 当前是第几张图

    # （1）图像分割  imgs_list [[img,boxes],...]
    for frame_list in imgs_list:

        frame = frame_list[0]  # 取出的某一张图像

        box = np.array(frame_list[1], dtype=object)  # 该图像对应的所有boxes框坐标 box:xyxy+cls，三维数组

        ih, iw = frame.shape[0:2]  # 图片的宽高

        cx = (box[0, :, 0] + box[0, :, 2]) // 2  # 检测框中心点的x坐标
        cy = (box[0, :, 1] + box[0, :, 3]) // 2  # 检测框中心点的y坐标

        # 对输入图像缩放
        new_ar = w / h  # 图像的宽高比
        scale = np.random.uniform(scale_low, scale_high)  # 缩放0.6--0.8倍
        # 调整后的宽高
        nh = int(scale * h)  # 缩放比例乘以要求的宽高
        # nw = int(nh * new_ar)  # 保持原始宽高比例
        nw = int(scale * w)  # 保持原始宽高比例

        # 缩放图像
        frame = cv2.resize(frame, (nw, nh))

        # 调整中心点坐标
        cx = cx * nw / iw
        cy = cy * nh / ih

        # 调整检测框的宽高
        bw = (box[0, :, 2] - box[0, :, 0]) * nw / iw  # 修改后的检测框的宽高
        bh = (box[0, :, 3] - box[0, :, 1]) * nh / ih

        # 创建一块[416,416]的底版
        new_frame = np.zeros((h, w, 3), np.uint8)
        new_frame[...] = 114

        # 确定每张图的位置
        if index == 0:
            new_frame[0:nh, 0:nw] = frame  # 第一张位于左上方
        elif index == 1:
            new_frame[0:nh, w - nw:w] = frame  # 第二张位于右上方
        elif index == 2:
            new_frame[h - nh:h, 0:nw] = frame  # 第三张位于左下方
        elif index == 3:
            new_frame[h - nh:h, w - nw:w] = frame  # 第四张位于右下方

        # 修正每个检测框的位置
        if index == 0:  # 左上图像
            box[0, :, 0] = cx - bw // 2  # x1
            box[0, :, 1] = cy - bh // 2  # y1
            box[0, :, 2] = cx + bw // 2  # x2
            box[0, :, 3] = cy + bh // 2  # y2

        if index == 1:  # 右上图像
            box[0, :, 0] = cx - bw // 2 + w - nw  # x1
            box[0, :, 1] = cy - bh // 2  # y1
            box[0, :, 2] = cx + bw // 2 + w - nw  # x2
            box[0, :, 3] = cy + bh // 2  # y2

        if index == 2:  # 左下图像
            box[0, :, 0] = cx - bw // 2  # x1
            box[0, :, 1] = cy - bh // 2 + h - nh  # y1
            box[0, :, 2] = cx + bw // 2  # x2
            box[0, :, 3] = cy + bh // 2 + h - nh  # y2

        if index == 3:  # 右下图像
            # box[0, :, 2] = cx - bw // 2 + w - nw  # x1
            # box[0, :, 3] = cy - bh // 2 + h - nh  # y1
            # box[0, :, 0] = cx + bw // 2 + w - nw # x2
            # box[0, :, 1] = cy + bh // 2 + h - nh # y2

            box[0, :, 0] = cx - bw // 2 + w - nw  # x1
            box[0, :, 1] = cy - bh // 2 + h - nh  # y1
            box[0, :, 2] = cx + bw // 2 + w - nw  # x2
            box[0, :, 3] = cy + bh // 2 + h - nh  # y2

        index = index + 1  # 处理下一张

        # 保存处理后的图像及对应的检测框坐标
        image_datas.append(new_frame)
        box_datas.append(box)

    # 取出某张图片以及它对应的检测框信息, i代表图片索引
    for image, boxes in zip(image_datas, box_datas):

        # 复制一份原图
        image_copy = image.copy()

        # 遍历该张图像中的所有检测框
        for box in boxes[0]:
            # 获取某一个框的坐标
            # x1, y1, x2, y2 = box[:4]
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image_copy, box[4], (x1, y1), 0, 1, (255, 0, 0), 1, lineType=cv2.LINE_AA)
            # cv2.putText(drawed_img,
            #             label, (p1[0], p1[1] - 2 if outside else p1[1] + th + 2),
            #             0,
            #             sf,
            #             txtcolor,
            #             thickness=tf,
            #             )
        # cv2.imshow('img', image_copy)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

    # （2）将四张图像拼接在一起
    # 在指定范围中选择横纵向分割线
    cutx = np.random.randint(int(w * min_offset_x), int(w * (1 - min_offset_x)))
    cuty = np.random.randint(int(h * min_offset_y), int(h * (1 - min_offset_y)))

    # 创建一块[416,416]的底版用来组合四张图
    new_image = np.zeros((h, w, 3), np.uint8)
    new_image[:cuty, :cutx, :] = image_datas[0][:cuty, :cutx, :]
    new_image[:cuty, cutx:, :] = image_datas[1][:cuty, cutx:, :]
    new_image[cuty:, :cutx, :] = image_datas[2][cuty:, :cutx, :]
    new_image[cuty:, cutx:, :] = image_datas[3][cuty:, cutx:, :]

    # 显示合并后的图像
    # cv2.imshow('new_img', new_image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # 复制一份合并后的原图
    final_image_copy = new_image.copy()

    # 显示有检测框并合并后的图像
    for boxes in box_datas:

        # 遍历该张图像中的所有检测框
        for box in boxes[0]:
            # 获取某一个框的坐标
            # x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3]),
            cv2.rectangle(final_image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # cv2.imshow('new_img_bbox', final_image_copy)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # 处理超出图像边缘的检测框
    new_boxes = merge_bboxes(box_datas, cutx, cuty)

    # 复制一份合并后的图像
    # modify_image_copy = new_image.copy()

    # 绘制修正后的检测框
    # for boxes in new_boxes:
    #     # 遍历每张图像中的所有检测框
    #     for box in boxes:
    #         # 获取某一个框的坐标
    #         # x1, y1, x2, y2 = box
    #         x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3]),
    #         cv2.rectangle(modify_image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
    #         cv2.putText(modify_image_copy, box[4], (x1, y1), 0, 1, (255, 0, 0), 1, lineType=cv2.LINE_AA)
    #
    # cv2.imshow('new_img_bbox', modify_image_copy)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    return new_image, new_boxes


def save_anno_to_xml(filename, size, imgs_objs, save_path):
    E = objectify.ElementMaker(annotate=False)  # bojs:[[cls,[xyxy]],...]  ,size  img shape ,
    anno_tree = E.annotation(
        E.folder("DATA"),
        E.filename(filename),
        E.source(
            E.database("The VOC Database"),
            E.annotation("PASCAL VOC"),
            E.image("flickr")
        ),
        E.size(
            E.width(size[1]),
            E.height(size[0]),
            E.depth(size[2])
        ),
        E.segmented(0)
    )

    for objs in imgs_objs:
        for obj in objs:
            E2 = objectify.ElementMaker(annotate=False)
            anno_tree2 = E2.object(
                E.name(obj[4]),
                E.pose("Unspecified"),
                E.truncated(0),
                E.difficult(0),
                E.bndbox(
                    # E.xmin(obj[1][0]),
                    # E.ymin(obj[1][1]),
                    # E.xmax(obj[1][2]),
                    # E.ymax(obj[1][3])
                    E.xmin(obj[0]),
                    E.ymin(obj[1]),
                    E.xmax(obj[2]),
                    E.ymax(obj[3])
                )
            )
            anno_tree.append(anno_tree2)
        etree.ElementTree(anno_tree).write(save_path, pretty_print=True)


def mosaic(srcimgDir, srcxmlDir, img_savedir, xml_savedir, prob=0.5, ):
    imgpaths = [os.path.join(srcimgDir, p) for p in os.listdir(srcimgDir) if p.endswith(('jpg', 'png', 'jpeg'))]

    xmlpaths=[]

    if srcxmlDir in ['None', None, '', ' ']:   #没给label路径，就用None，后续只对图片进行mosaic
        xmlpaths = [None for _ in range(len(imgpaths))]
    elif len(imgpaths) == len(os.listdir(srcimgDir)):   #获得和img对应的xml文件路径
        xmlpaths = [os.path.join(srcxmlDir, p.split('.')[0] + '.xml') if os.path.exists(
            os.path.join(srcxmlDir, p.split('.')[0] + '.xml'))
                    else os.path.join(srcxmlDir, p.split('.')[0] + '.txt') for p in os.listdir(srcimgDir)]

    newtqdm = tqdm(zip(imgpaths, xmlpaths))
    imgs_list = []  # 保存每张图+对应的box
    for imgpath, xmlpath in newtqdm:
        if prob < np.random.random():  #  prob的概率选取图片
            continue

        img = cv2.imread(imgpath)

        # 读取检测框信息
        img_boxs = []  # 存储每张图的对应的box（xyxy）

        # with open(xmlpath, 'r') as new_f:
        if xmlpath.lower().strip().endswith('xml'):
            #  getroot()获取根节点
            root = ET.parse(xmlpath).getroot()

            # findall查询根节点下的所有直系子节点，find查询根节点下的第一个直系子节点
            for obj in root.findall('object'):
                obj_name = obj.find('name').text  # 目标名称
                bndbox = obj.find('bndbox')
                left = eval(bndbox.find('xmin').text)  # 左上坐标x
                top = eval(bndbox.find('ymin').text)  # 左上坐标y
                right = eval(bndbox.find('xmax').text)  # 右下坐标x
                bottom = eval(bndbox.find('ymax').text)  # 右下坐标y

                # 保存一张图片的检测框信息
                img_boxs.append([left, top, right, bottom, obj_name])  # [[x1,y1,x2,y2],[..],[..]]
            # 保存所有图的box[[[x,y,x,y],],[next img],]

        elif xmlpath.lower().strip().endswith('txt'):
            with open(xmlpath, 'r') as rstring:
                img_h, img_w = img.shape[:2]
                boxes = rstring.readlines()
                img_boxs = []
                if len(boxes) > 0:
                    for box in boxes:
                        box = box.strip().split(' ')
                        xmin = float(box[1]) * img_w - float(box[3]) * img_w * 0.5
                        ymin = float(box[2]) * img_h - float(box[4]) * img_h * 0.5
                        xmax = xmin + float(box[3]) * img_w
                        ymax = ymin + float(box[4]) * img_h
                        # 保存一张图片的检测框信息
                        img_boxs.append([xmin, ymin, xmax, ymax, box[0]])
        if len(img_boxs)==0:
            continue  #如果遇到没标签的情况，跳过

        imgs_list.append([img, img_boxs])

        # 每获取到四张图时进行mosaic拼接
        if len(imgs_list) == 4:
            # 分割、缩放、拼接图片,new_boxes[图1box，图2box，...]    图1box=[[xyxy,],[xyxy],...]
            modify_image_copy, newimgs_boxes = get_random_data(imgs_list, input_shape=[640, 640])  # 返回imgs，

            # 保存拼接的图，基于第四张图的名字进行命名
            name = os.path.basename(imgpath)
            newname = name.split('.')[0] + '_merge.' + name.split('.')[1]
            write_img_path = os.path.join(img_savedir, newname)
            cv2.imwrite(write_img_path, modify_image_copy)

            # 保存标签
            labelname = os.path.basename(xmlpath)
            newlabelname= labelname.split('.')[0] + '_merge.' + labelname.split('.')[1]
            write_xml_path =os.path.join(xml_savedir,newlabelname)

            if xmlpath.lower().strip().endswith('xml'):
                save_anno_to_xml(newname,modify_image_copy.shape,newimgs_boxes,write_xml_path)

            elif xmlpath.lower().strip().endswith('txt'):
                nh,nw=modify_image_copy.shape[:2]
                allboxes=[]
                for boxes in newimgs_boxes:
                    for box in boxes:
                        cls=box[4]
                        xc=(box[0]+box[2])*0.5/nw
                        yc=(box[1]+box[3])*0.5/nh
                        bw=(box[2]-box[0])/nw
                        bh=(box[3]-box[1])/nh
                        allboxes.append(cls+' '+str(xc)+' '+str(yc)+' '+str(bw)+' '+str(bh)+'\n')
                with open(write_xml_path,'w') as wstring:
                    wstring.writelines(allboxes)

if __name__ == '__main__':

    # for i in ['train2017buhaofen','train2017negative','train2017outdoor','train2017pet']:
    imgs_path =r'E:\01project\02project_motorcycle\transeDataV2\images\train2017permonth'
    xmls_path = r'E:\01project\02project_motorcycle\transeDataV2\labels\train2017permonth'
    # xmls_path = ''
    imgsave = r'E:\01project\02project_motorcycle\transeDataV2\tem_imgs'
    xmlsave = r'E:\01project\02project_motorcycle\transeDataV2\tem_xmls'
    mosaic(imgs_path, xmls_path, imgsave, xmlsave, prob=1)
