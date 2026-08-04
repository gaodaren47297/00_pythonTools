import cv2
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

matplotlib.use('TkAgg')





#只能增亮
def auto_gamma(srcimg):
    def gamma_trans(img, gamma):  # gamma函数处理
        gamma_table = [np.power(x / 255.0, gamma) * 255.0 for x in range(256)]  # 建立映射表
        gamma_table = np.round(np.array(gamma_table)).astype(np.uint8)  # 颜色值为整数
        return cv2.LUT(img, gamma_table)  # 图片颜色查表。另外可以根据光强（颜色）均匀化原则设计自适应算法。

    img_gray = cv2.cvtColor(srcimg,cv2.COLOR_BGR2GRAY)  # 灰度图读取，用于计算gamma值
    mean = np.mean(img_gray)
    # mean = 128
    import math
    gamma_val = math.log10(0.5) / math.log10(mean / 255)  # 公式计算gamma
    # gamma_val = math.log(0.7,10) / math.log(mean / 255,10)  # 公式计算gamma

    image_gamma_correct = gamma_trans(srcimg, gamma_val)  # gamma变换
    print(mean,np.mean(image_gamma_correct))
    return image_gamma_correct


def auto_gammaA(srcimg):
    def gamma_trans(img, gamma):  # gamma函数处理
        gamma_table = [np.power(x / 255.0, gamma) * 255.0 for x in range(256)]  # 建立映射表
        gamma_table = np.round(np.array(gamma_table)).astype(np.uint8)  # 颜色值为整数
        return cv2.LUT(img, gamma_table)  # 图片颜色查表。另外可以根据光强（颜色）均匀化原则设计自适应算法。

    def gamma(srcimg, gamma=1):
        srcimg = srcimg / 255
        # 应用gamma校正
        adjusted = np.power(srcimg, gamma)
        return adjusted * 255

    hsv = cv2.cvtColor(srcimg,cv2.COLOR_BGR2HSV)  # 灰度图读取，用于计算gamma值
    v=hsv[...,2]
    mean = np.mean(v)
    # mean = 128
    import math
    gamma_val = math.log10(0.5) / math.log10(mean / 255)  # 公式计算gamma
    # gamma_val = math.log(0.6,10) / math.log(mean / 255,10)  # 公式计算gamma

    V1 = gamma(v, gamma_val)  # gamma变换

    print(mean,np.mean(V1))
    hsv[..., 2]=V1

    image_gamma_correct=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    return image_gamma_correct


def enhance_metal_contrast(image):
    # 将图像转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 计算图像的梯度
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
    # 将梯度值映射到[0, 255]范围内
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    # 应用对比度增强
    enhanced = cv2.equalizeHist(gradient_magnitude)
    return enhanced








#线性增强
def line_bright(srcimg,alph,belt):
    # maxmask=srcimg[...,:]>230
    # minmask=srcimg[...,:]<100
    # newimg=srcimg.copy()
    # newimg[minmask]=srcimg[minmask]*alph+belt
    # newimg[maxmask]=srcimg[maxmask]*0.9-belt
    newimg= srcimg* alph + belt
    newimg[newimg[...,:]>255]=255
    return np

#归一化
def normalize(srcimg,min=0,max=255):
    '''src-输入数组
    dst-输出数组，支持原地运算
    alpha-range normalization模式的最小值
    beta-range normalization模式的最大值，不用于norm normalization(范数归一化)模式。
    normType-归一化的类型，可以有以下的取值：
        NORM_MINMAX:数组的数值被平移或缩放到一个指定的范围，线性归一化，一般较常用。
        NORM_INF: 此类型的定义没有查到，根据OpenCV 1的对应项，可能是归一化数组的C-范数(绝对值的最大值)
        NORM_L1 :  归一化数组的L1-范数(绝对值的和)
        NORM_L2: 归一化数组的(欧几里德)L2-范数
    dtype-dtype为负数时，输出数组的type与输入数组的type相同；否则，输出数组与输入数组只是通道数相同，而tpye=CV_MAT_DEPTH(dtype).
    mask-操作掩膜，用于指示函数是否仅仅对指定的元素进行操作。'''
    dst = cv2.normalize(srcimg, None,min, max, cv2.NORM_MINMAX,)
    return dst



if __name__ == '__main__':
    # 读取图像
    path = r'C:\Users\EDY\Desktop\src\2024-04-26_140309_3101150099132000558400004.jpg'
    # path = r'C:\Users\EDY\Desktop\src\C.png'
    # path = r'C:\Users\EDY\Desktop\src\dark.jpg'
    # path = r'C:\Users\EDY\Desktop\src\light.jpg'
    srcimg = cv2.imread(path, )

    #
    brightened_image=auto_gammaA(srcimg,)
    normalized=normalize(brightened_image,)


    # brightened_image=zmIceColor(srcimg/255.0)*255
    cv2.imshow("Original Image", srcimg)
    cv2.imshow("Brightened Image ", brightened_image)
    cv2.imshow("normalized Image ", normalized)
    # cv2.imshow("Brightened Image Gauss", brightened_image_gauss)
    # cv2.imshow("Enhanced Metal Contrast Image", enhanced_contrast_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


