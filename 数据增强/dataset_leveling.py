# -*- coding: utf-8 -*-

import os
import shutil
import random
import argparse
from 数据增强.augment_txt import ImgAugemention

# sys.path.append('D:/datasets/')
# 统计txt中各类别的数量，排序返回
def class_nu(path):
    total_label = os.listdir(path)
    for label_txt in total_label:
        with open(path + '/%s' % label_txt, 'r') as file:
            labels = file.readlines()
            for label in labels:
                cls = label.strip().split()[0]
                my_dict[cls] = int(my_dict[cls]) + 1

    sorted_dict = dict(sorted(my_dict.items(), key=lambda x: x[1], reverse=False))
    return sorted_dict

#将指定类的标签、图片移到其他位置
def move_src(srclabelDir, srcimgDir, tarlabelDir, tarimgDir, list):
    total_label = os.listdir(srclabelDir)
    for label_txt in total_label:
        txt_path = os.path.join(srclabelDir, label_txt)
        img_path = os.path.join(srcimgDir, '%s.jpg' % label_txt[:-4])
        with open(txt_path, 'r') as file:
            labels = file.readlines()
            for label in labels:
                cls = label.strip().split()[0]
                if cls in list:
                    file.close()
                    if not os.path.exists(tarlabelDir + '/' + label_txt):
                        shutil.move(txt_path, tarlabelDir)
                    if not os.path.exists(tarimgDir + '/' + ('%s.jpg' % label_txt[:-4])):
                        shutil.move(img_path, tarimgDir)
            file.close()
    return 'yes'

# 将多于给定阈值的类别做数据移除减少，对少于阈值的数据做数据增强。
def move_other(srclabelDir, linimg, tarlabelDir, tarimgDir, m):
    total_label = os.listdir(srclabelDir)
    n = len(total_label)
    k = 0
    if n > m:
        for label_txt in random.choices(total_label, k=n):
            k += 1
            if k > m:
                break
            txt_srclabelDir = os.path.join(srclabelDir, label_txt)
            img_srclabelDir = os.path.join(linimg, '%s.jpg' % label_txt[:-4])
            if not os.path.exists(tarlabelDir + '/' + label_txt):
                shutil.move(txt_srclabelDir, tarlabelDir)
            if not os.path.exists(tarimgDir + '/' + ('%s.jpg' % label_txt[:-4])):
                shutil.move(img_srclabelDir, tarimgDir)
    else:
        for label_txt in total_label:
            txt_srclabelDir = os.path.join(srclabelDir, label_txt)
            img_srclabelDir = os.path.join(linimg, '%s.jpg' % label_txt[:-4])
            img_aug = ImgAugemention()
            t = m // n
            for i in range(int(t)):
                if i == 0:
                    angle_list = [60, 90]
                    img_aug.process_img(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir,angle_list)
                elif i == 1:
                    img_aug.shift_pic_bboxes(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir)
                elif i == 2:
                    img_aug.crop_img_bboxes(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir)
                elif i == 3:
                    img_aug.erase_Img(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir)
                elif i == 4:
                    img_aug.addGaussi(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir)
                elif i == 5:
                    img_aug.changeLight(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir)
                elif i == 6:
                    angle_list = [120, 150]
                    img_aug.process_img(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir,angle_list)
                elif i == 7:
                    angle_list = [180, 270]
                    img_aug.process_img(img_srclabelDir, txt_srclabelDir, tarimgDir, tarlabelDir,angle_list)
                else:
                    pass
            if not os.path.exists(tarlabelDir + '/' + label_txt):
                shutil.move(txt_srclabelDir, tarlabelDir)
            if not os.path.exists(tarimgDir + '/' + ('%s.jpg' % label_txt[:-4])):
                shutil.move(img_srclabelDir, tarimgDir)
    return 'ok'




if __name__ == '__main__':

    # # sets = ['train', 'val', 'test']
    # classes = ['充电宝', '包', '洗护用品', '塑料玩具', '塑料器皿', '塑料衣架', '玻璃器皿', '金属器皿', '快递纸袋', '插头电线',
    #            '旧衣服', '易拉罐', '枕头', '毛绒玩具', '鞋', '砧板', '纸盒纸箱', '调料瓶', '酒瓶', '金属食品罐', '金属厨具',
    #            '锅', '食用油桶', '饮料瓶', '书籍纸张', '垃圾桶', '剩饭剩菜', '大骨头', '果皮果肉', '茶叶渣', '菜帮菜叶', '蛋壳',
    #            '鱼骨', '干电池', '软膏', '过期药物', '一次性快餐盒', '污损塑料', '烟蒂', '牙签', '花盆', '陶瓷器皿', '筷子', '污损用纸']  # 改成自己的类别
    classes = ["knife", "scissor", "glassbottle", "tongs", "metalcup", "umbrella", "lighter", "pressure", "laptop"]

    parser = argparse.ArgumentParser()
    # label文件的地址，根据自己的数据进行修改
    # parser.add_argument('--srclabel_Dir', default='../datasets/trainval/VOC2007/YOLOLabels', type=str,
    parser.add_argument('--srclabel_Dir', default=r'C:\Users\Administrator\Desktop\test\srclabel', type=str,
                        help='input label path')
    # image文件的地址，根据自己的数据进行修改
    # parser.add_argument('--srcimg_Dir', default='../datasets/trainval/VOC2007/JPEGImages', type=str,
    parser.add_argument('--srcimg_Dir', default=r'C:\Users\Administrator\Desktop\test\srcimg', type=str,
                        help='input image path')
    # 数据集标签存放位置
    # parser.add_argument('--tarlabel_Dir', default='../datasets/trainval/VOC2007/YOLOLabels_1', type=str,
    parser.add_argument('--tarlabel_Dir', default=r'C:\Users\Administrator\Desktop\test\tarlabel', type=str,
                        help='output label path')
    # 数据集图片存放位置
    # parser.add_argument('--tarimg_Dir', default='../datasets/trainval/VOC2007/JPEGImages_1', type=str,
    parser.add_argument('--tarimg_Dir', default=r'C:\Users\Administrator\Desktop\test\tarimg', type=str,
                        help='output image path')

    # 类别文件路径，每个类别排序的索引要和txt中的类别索引一致

    # parser.add_argument('--clsfile_Path', default='../datasets/trainval/VOC2007/class.txt', type=str,
    parser.add_argument('--clsfile_Path', default=r'C:\Users\Administrator\Desktop\test\classes.txt', type=str,
                        help='classes file path')


    opt = parser.parse_args()
    class_num = len(classes)
    increase_cla = class_num * 2 // 10  # 选取数据类别数量需要增强的最大下标
    hold_cla = class_num - increase_cla  # 选取数据类别可数量直接保存的类别最大下标
    # 解析文件路径参数
    srclabelDir = os.path.join(opt.srclabel_Dir)
    srcimgDir = os.path.join(opt.srcimg_Dir)
    tarlabelDir = os.path.join(opt.tarlabel_Dir)
    tarlimgDir = os.path.join(opt.tarimg_Dir)
    # 临时文件夹
    temp_imgDir = r'C:\Users\Administrator\Desktop\test\tempimg'
    temp_labelDir = r'C:\Users\Administrator\Desktop\test\templabel'
    # temp_imgDir = '../datasets/trainval/VOC2007/JPEGImages_lin'
    # temp_labelDir = '../datasets/trainval/VOC2007/YOLOLabels_lin'
    classes = ["knife", "scissor", "glassbottle", "tongs", "metalcup", "umbrella", "lighter", "pressure", "laptop"]

    my_dict = {str(key): 0 for key in range(len(classes))}
    if not os.path.exists(tarlabelDir):
        os.makedirs(tarlabelDir)
    if not os.path.exists(tarlimgDir):
        os.makedirs(tarlimgDir)
    if not os.path.exists(temp_labelDir):
        os.makedirs(temp_labelDir)
    if not os.path.exists(temp_imgDir):
        os.makedirs(temp_imgDir)
    dict_src = class_nu(srclabelDir)
    with open(opt.clsfile_Path, 'w') as file_class:
        for key, value in dict_src.items():
            file_class.write(key + ':' + str(value) + '\n')

    dict_src = {}
    with open(opt.clsfile_Path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip().split(':')
            dict_src[line[0]] = line[1]

    max_num = list(dict_src.values())[hold_cla - 1]
    hold_list = [i for index, i in enumerate(list(dict_src.keys()), start=0) if
                 index in range(hold_cla - 2, hold_cla + 1)]
    result = move_src(srclabelDir, srcimgDir, tarlabelDir, tarlimgDir, hold_list)

    for i in list(dict_src.keys()):
        if i not in hold_list:
            my_dict = {str(key): 0 for key in range(len(classes))}
            dict_sav = class_nu(tarlabelDir)
            ll = []
            ll.append(i)
            temporary_file = move_src(srclabelDir, srcimgDir, temp_labelDir, temp_imgDir, ll)
            if int(dict_sav[i]) >= int(max_num):
                back_file=move_src(temp_labelDir, temp_imgDir,srclabelDir, srcimgDir,ll)
                continue
            else:
                m = int(max_num) - int(dict_sav[i])
                last = move_other(temp_labelDir, temp_imgDir, tarlabelDir, tarlimgDir, m)
                back_file = move_src(temp_labelDir, temp_imgDir, srclabelDir, srcimgDir, ll)
        else:
            continue
