import cv2
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

matplotlib.use('TkAgg')
#直方图均衡化
def equalHist(srcimg):
    #灰度图处理
    if len(srcimg.shape) == 2:
        out=cv2.equalizeHist(srcimg)
    #彩色图处理
    elif len(srcimg.shape) ==3:
        # out=np.zeros_like(srcimg)
        # out[...,0]=cv2.equalizeHist(srcimg[...,0])
        # out[...,1]=cv2.equalizeHist(srcimg[...,1])
        # out[...,2]=cv2.equalizeHist(srcimg[...,2])

        hsv=cv2.cvtColor(srcimg,cv2.COLOR_BGR2HSV)
        # hsv[...,1]=cv2.equalizeHist(hsv[...,1])
        hsv[...,2]=cv2.equalizeHist(hsv[...,2])
        out=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    return out



#局部直方图均衡化 灰度图
def local_equalHist(srcimg,clipLimit=6.0,tileGridSize=(20,20)):
    # 灰度图处理
    if len(srcimg.shape) == 2:
        # 对图像进行局部直方图均衡化
        clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)  # 对图像进行分割，10*10
        out = clahe.apply(srcimg)  # 进行直方图均衡化
    # 彩色图处理
    elif len(srcimg.shape) == 3:
        clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)  # 对图像进行分割，10*10
        # out=np.zeros_like(srcimg)
        # out[...,0]=clahe.apply(srcimg[...,0])
        # out[...,1]=clahe.apply(srcimg[...,1])
        # out[...,2]=clahe.apply(srcimg[...,2])
        #
        hsv = cv2.cvtColor(srcimg, cv2.COLOR_BGR2HSV)
        hsv[...,1]=(clahe.apply(hsv[...,1])+hsv[...,1])*0.5
        # hsv[...,1]=clahe.apply(hsv[...,1])
        hsv[..., 2] =clahe.apply(hsv[..., 2])  # 进行直方图均衡化
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out

#归一化
def normalize(srcimg):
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
    dst = cv2.normalize(srcimg, None,0, 255, cv2.NORM_MINMAX,)
    return dst


if __name__ == '__main__':
    # 读取图像
    path = r'C:\Users\EDY\Desktop\src\26_140309_3101150099132000558400011.jpg'
    # path = r'C:\Users\EDY\Desktop\src\dark.jpg'
    # path = r'C:\Users\EDY\Desktop\src\light.jpg'
    srcimg = cv2.imread(path, )

    # brightened_image=local_equalHist(srcimg,clipLimit=4,tileGridSize=(100,100))
    brightened_image=equalHist(srcimg,)
    brightened_image=normalize(brightened_image)

    cv2.imshow("Original Image", srcimg)
    cv2.imshow("Brightened Image ", brightened_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()