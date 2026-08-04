import os
import cv2
import math
import shutil
import random
import numpy as np
from skimage import exposure
import tqdm


class ImgAugemention():
    def __init__(self, enhpro,augtype=None):
        self.enhprob = enhpro
        self.augtype=augtype

    def __call__(self, srcimgDir, srclabelDir,tarDir):
        #建立目标文件夹
        tarlabelDir=tarDir+"//label"
        tarlimgDir=tarDir+"//image"
        os.makedirs(tarlabelDir,exist_ok=True)
        os.makedirs(tarlimgDir,exist_ok=True)

        #路径
        srcimgpaths=[os.path.join(srcimgDir,i) for i in os.listdir(srcimgDir) if i.lower().endswith(("jpg","jpeg","png"))]
        srclabelpaths = [os.path.join(srclabelDir, i[:i.rfind(".")]+".txt") for i in os.listdir(srcimgDir) if i.lower().endswith(
            ("jpg", "jpeg", "png"))]

        for simg,slabel in zip(srcimgpaths,srclabelpaths):
            # 随机增强的比例、随机增强的方式选择  待写
            choice="rote"
            if choice=="rote":
                # timg=os.path.join(tarlimgDir,"rote_"+os.path.split(simg)[-1])
                # tlabel=os.path.join(tarlimgDir,"rote_"+os.path.split(slabel)[-1])
                self.rotate(simg,slabel,tarlimgDir,tarlabelDir)






    # rotate img and label
    def rotate(self, srcimg, srctxt, tarimgdir, tartlabeldir, angle_list: tuple = (15, 30, 45, -15, -30, -45)):
        # rotate_img
        def rotate_image( src, angle, scale=1.):
            w = src.shape[1]
            h = src.shape[0]
            # convet angle into rad
            rangle = np.deg2rad(angle)  # angle in radians
            # calculate new image width and height
            nw = (abs(np.sin(rangle) * h+ np.cos(rangle) * w)) * scale
            nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale
            # get rotation matrix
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
                flags=cv2.INTER_LANCZOS4)

        # rotate_txt
        def rotate_txt( src, xmin, ymin, xmax, ymax, angle, scale=1.):
            w = src.shape[1]
            h = src.shape[0]
            rangle = np.deg2rad(angle)  # angle in radians
            nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)) * scale
            nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale
            # ask OpenCV for the rotation matrix
            rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
            # calculate the move  from the old center to the new center combined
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

        # 对img进行处理
        angle=random.choices(angle_list, k=1)[0]
        img = cv2.imread(srcimg)
        w = img.shape[1]
        h = img.shape[0]
        rotated_img = rotate_image(src=img,angle=angle)
        ww = rotated_img.shape[1]
        hh = rotated_img.shape[0]
        tarimg_path = os.path.join(tarimgdir,
                                   "roate_" + os.path.split(srcimg)[1].split(".")[0] + str(angle) + '.'+os.path.split(srcimg)[1].split(".")[1])
        cv2.imwrite(tarimg_path, rotated_img)  # 写入旋转的img

        # 对txt处理
        tarlabel_path = os.path.join(tartlabeldir,
                                     "roate_" + os.path.split(srcimg)[1].split(".")[0]  + str(angle) + '.txt')

        with open(srctxt, 'r') as rstring:
            scrlines = rstring.readlines()
            for line in scrlines:
                line = line.strip().split()
                xmin = (float(line[1]) - (float(line[3]) / 2)) * int(w)
                ymin = (float(line[2]) - (float(line[4]) / 2)) * int(h)
                xmax = (float(line[1]) + (float(line[3]) / 2)) * int(w)
                ymax = (float(line[2]) + (float(line[4]) / 2)) * int(h)
                x1, y1, w1, h1 = rotate_txt(img, xmin, ymin, xmax, ymax, angle)
                content = '%d %.16f %.16f %.16f %.16f' % (
                    int(line[0]), ((x1 + w1 / 2) / ww), ((y1 + h1 / 2) / hh), w1 / ww, h1 / hh)
                # 写入
                if os.path.exists(tarlabel_path):
                    with open(tarlabel_path, 'w') as wstring:
                        wstring.write(content + '\n')
                with open(tarlabel_path, 'a') as wstring:
                    wstring.write(content + '\n')

    # 高斯模糊
    def addGaussi(self,  srcimg, srctxt, tarimgdir, tartlabeldir,):
        #img
        img = cv2.imread(srcimgDir)
        size = random.choice((5, 15, 25))
        Gau_img = cv2.GaussianBlur(img, ksize=(size, size), sigmaX=0, sigmaY=0)
        #save img
        tarimg_path = os.path.join(tarimgdir,
                                   "gaussi_" +os.path.split(srcimg)[1].split(".")[0] +   '.' +
                                   os.path.split(srcimg)[1].split(".")[1])
        cv2.imwrite(tarimg_path, Gau_img)  # 写入旋转的img

        #label
        tarlabelPath = os.path.join(tartlabeldir, "gaussi_" +os.path.split(srcimg)[1].split(".")[0] +  ".txt")
        shutil.copyfile(srctxt, tarlabelPath)

    # 调整亮度
    def hsv_v(self,srcimg, srctxt, tarimgdir, tartlabeldir,):

        # img
        flag = random.uniform(0.5, 2)  # flag>1为调暗,小于1为调亮

        img = cv2.imread(srcimgDir)
        light_img = exposure.adjust_gamma(img, flag)
        #save img
        tarimgPath = os.path.join(tarimgdir,
                                   "hsV_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])
        cv2.imwrite(tarimgPath, light_img)
        #label
        tarlabelPath =os.path.join(tartlabeldir,
                                   "hsV_" + os.path.split(srcimg)[1].split(".")[0] +  '.txt')
        shutil.copyfile(srctxt, tarlabelPath)

    # 随机变换饱和度
    def random_saturation(self, srcimg, srctxt, tarimgdir, tartlabeldir, lower=0.5, upper=1.5):
        # img
        img = cv2.imread(srcimg)
        img[:, :, 1] = img[:, :, 1] * random.uniform(lower, upper)
        # img save
        tarimgPath = os.path.join(tarimgdir,
                                   "hSv_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])
        cv2.imwrite(tarimgPath, img)
        # label
        tarlabelPath =os.path.join(tartlabeldir,
                                   "hSv_" + os.path.split(srcimg)[1].split(".")[0] +  '.txt')
        shutil.copyfile(srctxt, tarlabelPath)

    # 随机变换通道
    def channel_swap(self, srcimg, srctxt, tarimgdir, tartlabeldir,):
            #img
            img = cv2.imread(srcimg)
            perms = ((0, 1, 2), (0, 2, 1),
                     (1, 0, 2), (1, 2, 0),
                     (2, 0, 1), (2, 1, 0))

            swap = perms[random.randrange(0, len(perms))]
            img[:, :, (0, 1, 2)] = img[:, :, swap]
            #save img
            tarimgPath =os.path.join(tarimgdir,
                                   "channel_swap_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])
            cv2.imwrite(tarimgPath, img)
            #label
            tarlabelPath = os.path.join(tartlabeldir,
                                        "channel_swap_" + os.path.split(srcimg)[1].split(".")[0] + '.txt')
            shutil.copyfile(srctxt, tarlabelPath)

    # 随机对比度和亮度 (概率：0.5)
    def random_bright(self,srcimg, srctxt, tarimgdir, tartlabeldir, lower=0.1, upper=4.):

        #img
        img = cv2.imread(srcimg)
        # mean = np.mean(img)
        # img = img - mean
        # img = img * random.uniform(lower, upper) + mean * random.uniform(lower, upper)  # 亮度
        # img = img / 255.
        rows, cols, channels = img.shape
        # 新建全零(黑色)图片数组:np.zeros(img1.shape, dtype=uint8)
        blank = np.zeros([rows, cols, channels], img.dtype)
        c = random.uniform(lower, upper)
        b = random.uniform(lower, upper)
        img = cv2.addWeighted(img, c, blank, 1 - c, b)
        #save img
        tarimgPath =  os.path.join(tarimgdir,
                                   "bright_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])
        cv2.imwrite(tarimgPath, img)
        # label
        tarlabelPath = os.path.join(tartlabeldir,
                                    "bright_" + os.path.split(srcimg)[1].split(".")[0] + '.txt')
        shutil.copyfile(srctxt, tarlabelPath)

    # 平移
    def shift(self, srcimg, srctxt, tarimgdir, tartlabeldir, ):
        img = cv2.imread(srcimg)
        srclabelPath = srctxt
        tarlabelPath =os.path.join(tartlabeldir,
                                   "shift_" + os.path.split(srcimg)[1].split(".")[0] +  '.txt')
        tarimgPath =os.path.join(tarimgdir,
                                   "shift_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])

        with open(srclabelPath, 'r') as rstring, open(tarlabelPath, 'w') as wstring:
            lines = rstring.readlines()
            w = img.shape[1]
            h = img.shape[0]
            x_min = w  # 裁剪后的包含所有目标框的最小的框
            x_max = 0
            y_min = h
            y_max = 0
            for line in lines:
                line = line.strip().split()
                xc, yc, w1, h1 = line[1], line[2], line[3], line[4]
                x1, x2 = (float(xc) - float(w1) / 2) * int(w), (float(xc) + float(w1) / 2) * int(w)
                y1, y2 = (float(yc) - float(h1) / 2) * int(h), (float(yc) + float(h1) / 2) * int(h)

                x_min = min(x_min, x1)
                y_min = min(y_min, y1)
                x_max = max(x_max, x2)
                y_max = max(y_max, y2)

            d_to_left = x_min  # 包含所有目标框的最大左移动距离
            d_to_right = w - x_max  # 包含所有目标框的最大右移动距离
            d_to_top = y_min  # 包含所有目标框的最大上移动距离
            d_to_bottom = h - y_max  # 包含所有目标框的最大下移动距离

            x = random.uniform(-(d_to_left), d_to_right)
            y = random.uniform(-(d_to_top), d_to_bottom)

            M = np.float32([[1, 0, x], [0, 1, y]])  # x为向左或右移动的像素值,正为向右负为向左; y为向上或者向下移动的像素值,正为向下负为向上
            shift_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
            cv2.imwrite(tarimgPath, shift_img)

            x_f = float(x / w)
            y_f = float(y / h)

            for lin in lines:
                elements = lin.strip().split()
                if len(elements) >= 4:
                    # 修改第四个元素
                    elements[1] = str(float(elements[1]) + x_f)
                    elements[2] = str(float(elements[2]) + y_f)
                # 将修改后的内容写入新文件中
                wstring.write(' '.join(elements) + '\n')

    # 裁剪
    def cropimg(self, srcimg, srctxt, tarimgdir, tartlabeldir):
        img = cv2.imread(srcimg)
        w = img.shape[1]
        h = img.shape[0]
        x_min = w  # 裁剪后的包含所有目标框的最小的框
        x_max = 0
        y_min = h
        y_max = 0

        srclabelPath = srctxt
        tarlabelPath = os.path.join(tartlabeldir,
                                   "crop_" + os.path.split(srcimg)[1].split(".")[0] +  '.txt')
        tarimgPath =os.path.join(tarimgdir,
                                   "crop_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])

        with open(srclabelPath, 'r') as rstring, open(tarlabelPath, 'w') as wstring:
            lines = rstring.readlines()
            for line in lines:
                line = line.strip().split()
                xc, yc, w1, h1 = line[1], line[2], line[3], line[4]
                x1, x2 = (float(xc) - float(w1) / 2) * int(w), (float(xc) + float(w1) / 2) * int(w)
                y1, y2 = (float(yc) - float(h1) / 2) * int(h), (float(yc) + float(h1) / 2) * int(h)

                x_min = min(x_min, x1)
                y_min = min(y_min, y1)
                x_max = max(x_max, x2)
                y_max = max(y_max, y2)

            d_to_left = x_min  # 包含所有目标框的最小框到左边的距离
            d_to_right = w - x_max  # 包含所有目标框的最小框到右边的距离
            d_to_top = y_min  # 包含所有目标框的最小框到顶端的距离
            d_to_bottom = h - y_max  # 包含所有目标框的最小框到底部的距离

            # 随机扩展这个最小框
            crop_x_min = int(x_min - random.uniform(0, d_to_left))
            crop_y_min = int(y_min - random.uniform(0, d_to_top))
            crop_x_max = int(x_max + random.uniform(0, d_to_right))
            crop_y_max = int(y_max + random.uniform(0, d_to_bottom))

            crop_img = img[crop_y_min:crop_y_max, crop_x_min:crop_x_max]
            cv2.imwrite(tarimgPath, crop_img)

            # ---------------------- 裁剪boundingbox ----------------------
            # 裁剪后的boundingbox坐标计算
            ww = crop_img.shape[1]
            hh = crop_img.shape[0]

            for lin in lines:
                elements = lin.strip().split()
                xc, yc, w1, h1 = elements[1], elements[2], elements[3], elements[4]
                x1, x2 = (float(xc) - float(w1) / 2) * int(w), (float(xc) + float(w1) / 2) * int(w)
                y1, y2 = (float(yc) - float(h1) / 2) * int(h), (float(yc) + float(h1) / 2) * int(h)
                x1, y1, x2, y2 = x1 - crop_x_min, y1 - crop_y_min, x2 - crop_x_min, y2 - crop_y_min
                xc1, yc1 = (x1 + x2) / (float(ww) * 2), (y1 + y2) / (float(hh) * 2)
                wc1, hc1 = (x2 - x1) / float(ww), (y2 - y1) / float(hh)

                elements[1] = str(xc1)
                elements[2] = str(yc1)
                elements[3] = str(wc1)
                elements[4] = str(hc1)
                # 将修改后的内容写入新文件中
                wstring.write(' '.join(elements) + '\n')

    # 随机垂直反转
    def random_vertical_flip(self, srcimgpath, srclabelpath, tarimgpath, tarlabelpath):
        pass

    # 随机水平反转
    def random_horizontal_flip(img, bboxes, p=0.5):
        pass

    ##随机遮挡
    def erase_img(self, srcimg, srctxt, tarimgdir, tartlabeldir, ):
        srclabelPath = srctxt
        tarimgPath =os.path.join(tarimgdir,
                                   "erase_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])

        tarlabelPath = os.path.join(tartlabeldir,
                                   "erase_" + os.path.split(srcimg)[1].split(".")[0] +  '.txt')
        image = cv2.imread(srcimg)
        w = image.shape[1]
        h = image.shape[0]
        # boundingbox遮挡的方向，参数可修改
        parameters = ['down', 'up', 'left', 'right']
        weights = [0.25, 0.25, 0.25, 0.25]
        erase_orientation = random.choices(parameters, weights=weights, k=1)
        # 遮挡方块的大小，参数可修改
        erase_scope = random.uniform(0.1, 0.3)
        with open(srclabelPath, 'r') as rstring, open(tarlabelPath, 'w') as wstring:
            lines = rstring.readlines()
            for line in lines:
                line = line.strip().split()
                xc, yc, w1, h1 = line[1], line[2], line[3], line[4]
                xmin, xmax = int((float(xc) - float(w1) / 2) * int(w)), int((float(xc) + float(w1) / 2) * int(w))
                ymin, ymax = int((float(yc) - float(h1) / 2) * int(h)), int((float(yc) + float(h1) / 2) * int(h))

                box_width = (xmax - xmin) * erase_scope
                box_height = (ymax - ymin) * erase_scope
                mid_x = (xmin + xmax) / 2
                mid_y = (ymin + ymax) / 2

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
                    ymax = int(mid_y + box_width)
                    xmax = int(xmin + box_width)
                    image[ymin:ymax, xmin:xmax, :] = 125
                if 'right' in erase_orientation:
                    ymin = int(mid_y - box_width)
                    ymax = int(mid_y + box_width)
                    xmin = int(xmax - box_width)
                    image[ymin:ymax, xmin:xmax, :] = 125
                cv2.imwrite(tarimgPath, image)
                wstring.write(' '.join(line) + '\n')

    # 灰度图直方图均衡化，有利于把黑的变得更黑，白的更白，特征更明显
    def equalizeHist(self,srcimg, srctxt, tarimgdir, tartlabeldir, ):
        """
        灰度图直方图均衡化，有利于把黑的变得更黑，白的更白，特征更明显
        :param img:
        :param boxes:
        :return:
        """
        # img
        img = cv2.imread(srcimg)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equ = cv2.equalizeHist(img)
        tarimgPath =os.path.join(tarimgdir,
                                   "equalizeHist_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])

        cv2.imwrite(tarimgPath, equ)
        # label
        tarlabelPath = os.path.join(tartlabeldir,
                                   "equalizeHist_" + os.path.split(srcimg)[1].split(".")[0] +  '.txt')
        shutil.copyfile(srctxt, tarlabelPath)

    # 主要提取边缘信息
    def cartoonise(self,srcimg, srctxt, tarimgdir, tartlabeldir,):
        """
        主要提取边缘信息
        :param img_rgb:
        :return:
        """
        num_down = 2  # 缩减像素采样的数目
        num_bilateral = 3  # 定义双边滤波的数目
        # img
        img_rgb = cv2.imread(srcimg)  # 读取图片
        # 用高斯金字塔降低取样
        img_color = img_rgb
        for _ in range(num_down):
            img_color = cv2.pyrDown(img_color)
        # 重复使用小的双边滤波代替一个大的滤波
        for _ in range(num_bilateral):
            img_color = cv2.bilateralFilter(img_color, d=9, sigmaColor=9, sigmaSpace=7)
        # 转换为灰度并且使其产生中等的模糊
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        img_blur = cv2.medianBlur(img_gray, 5)
        # 检测到边缘并且增强其效果
        img_edge = cv2.adaptiveThreshold(img_blur, 255,
                                         cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY,
                                         blockSize=9,
                                         C=2)
        tarimgPath = os.path.join(tarimgdir,
                                   "cartoonise_" + os.path.split(srcimg)[1].split(".")[0] +  '.' +
                                   os.path.split(srcimg)[1].split(".")[1])
        cv2.imwrite(tarimgPath, img_edge)
        # label
        tarlabelPath = os.path.join(tartlabeldir,
                                    "shift_" + os.path.split(srcimg)[1].split(".")[0] + '.txt')
        shutil.copyfile(srcimg, tarlabelPath)

    # def mixup(self, srcimg, srctxt, tarimgdir, tartlabeldir,):
    #     # Applies MixUp augmentation https://arxiv.org/pdf/1710.09412.pdf
    #
    #     alist = []
    #     blist = []
    #     for _ in range(len(imgfiles)):
    #     # for _ in range(5):
    #         # 按照50%的几率随机做增强
    #         a, b = random.randint(0, len(imgfiles) - 1), random.randint(0, len(imgfiles) - 1)
    #         if random.random() > self.enhprob or a == b or a in alist or b in blist:
    #             continue
    #         alist.append(a)
    #         blist.append(b)
    #         srcimg1_path = os.path.join(srcimgDir, imgfiles[a])
    #         srcimg2_path = os.path.join(srcimgDir, imgfiles[b])
    #         im = cv2.imread(srcimg1_path)
    #         im2 = cv2.imread(srcimg2_path)
    #
    #         r = np.random.beta(32.0, 32.0)  # mixup ratio, alpha=beta=32.0
    #         srclabel1 = os.path.join(srclabelDir, os.path.splitext(imgfiles[a])[0] + '.txt')
    #         srclabel2 = os.path.join(srclabelDir, os.path.splitext(imgfiles[b])[0] + '.txt')
    #
    #         with open(srclabel1) as r1, open(srclabel2) as r2:
    #             label1 = r1.readlines()
    #             label2 = r2.readlines()
    #         if im.shape[0] > im2.shape[0]:
    #             # hr = im.shape[0] / im2.shape[0]
    #             # wr = im.shape[1] / im2.shape[1]
    #             # newlabel2 = [l.split(' ')[0] + " " + str(float(l.split(' ')[1]) * wr) + " " + str(
    #             #     float(l.split(' ')[2]) * hr) + " "+str(float(l.split(' ')[3]) * wr) + " "+str(float(l.split(' ')[4].strip()) * hr) + "\n" for l in label2]
    #             im2 = cv2.resize(im2, (im.shape[1], im.shape[0]))
    #
    #             labels=label1+label2
    #         else:
    #         #     hr = im2.shape[0] / im.shape[0]
    #         #     wr = im2.shape[1] / im.shape[1]
    #         #
    #         #     newlabel1 = [l.split(' ')[0] + " " + str(float(l.split(' ')[1]) * wr) + " " + str(
    #         #         float(l.split(' ')[2]) * hr) + " "+str(float(l.split(' ')[3]) * wr) + " "+str(float(l.split(' ')[4].strip()) * hr) + "\n" for l in label1]
    #             im = cv2.resize(im, (im2.shape[1], im2.shape[0]))
    #             labels=label1+label2
    #         im0 = (im * r + im2 * (1 - r)).astype(np.uint8)
    #
    #         tarimgPath = os.path.join(tarimgDir,
    #                                   "_mixup" + os.path.splitext(imgfiles[a])[0] + '_' + imgfiles[b])
    #         cv2.imwrite(tarimgPath, im0)
    #
    #         tarlabelpath = os.path.join(tarlabelDir, "_mixup" + os.path.splitext(imgfiles[a])[0] + '_' +
    #                                     os.path.splitext(imgfiles[b])[0] + '.txt')
    #         with open(tarlabelpath, 'w') as w:
    #             w.writelines(labels)
    def agumenting(self,srcimgdir,srclabeldir,tardir,agument_method:list[str]=None):
        newtar=tardir
        num=1
        while os.path.exists(newtar) and len(tardir)!=0:
            newtar=tardir+"_"+str(num)
            num+=1
        tarlabels=os.path.join(newtar,"labels")
        tarimages=os.path.join(newtar,"images")
        os.makedirs(tarlabels,exist_ok=True)
        os.makedirs(tarimages,exist_ok=True)

        imglist=os.listdir(srcimgdir)
        random.shuffle(imglist)
        for img in tqdm(imglist):
            if random.random()<self.enhprob:   #随机针对一定比例的图片做增强处理
                continue
            srcimgpath=os.path.join(srcimgdir,img)
            srclabelpath=os.path.join(srclabeldir,os.path.splitext(img)[0]+".txt")

            method=random.choice(agument_method if agument_method else ["vflip","hflip", "rotate", "crop", "deform",
                                               "noise", "blur", "color", "erase", "fill"])    # 暂时不考虑 scale

            t_labelpath=os.path.join(tarimages,method+img)
            t_imagepath=os.path.join(tarimages,method+os.path.splitext(img)[0]+".txt")
            #左右上下翻转、
            if method=="vflip":
                self.random_vertical_flip(srcimgpath,srclabelpath,t_imagepath,t_labelpath,)
            elif method=="hflip":
                self.random_horizontal_flip(srcimgpath,srclabelpath,t_imagepath,t_labelpath,)
            elif method=="rotate":
                self.rotate()
            elif method=="crop":
                pass
            elif method=="deform":
                pass
            elif method=="resize":
                pass
            elif method=="hflip":
                pass
            elif method=="hflip":
                pass
            elif method=="hflip":
                pass



if __name__ == '__main__':

    # 源路径
    srclabelDir = r'C:\Users\EDY\Desktop\argutestdata\txt'
    srcimgDir = r'C:\Users\EDY\Desktop\argutestdata\img'

    tarDir = r'C:\Users\EDY\Desktop\argutestdata'  # rm到新文件img路径
    angle_list = [10, 20, 30]

    #1、类实例化对象时，传递标签、图像路径，保存路径。
    # 2、路径传给对应数据增强的函数


    img_aug = ImgAugemention(enhpro=0.3,augtype=None)
    print("start augment!!!")
    img_aug(srcimgDir, srclabelDir, tarDir,)

