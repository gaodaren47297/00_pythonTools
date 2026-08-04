import math
import os

import cv2
import numpy as np

#根据图像和多边形顶点坐标，生成掩码图像
def masked_image(image, polygon_points):
    '''
    imgs:ndarray, 输入图像
    polygon_points:ndarray, 多边形顶点坐标
    返回：掩码的图像
    '''
    if os.path.isfile(image) and image.endswith(('.jpg', '.png', '.jpeg',)):
        image = cv2.imread(image)

    # 将polygon_points转换为numpy数组
    if isinstance(polygon_points, (list, tuple,)):
        polygon_points = np.array(polygon_points, dtype=np.int32)
    elif isinstance(polygon_points, np.ndarray) :
        if  polygon_points.dtype != np.int32:
            polygon_points = polygon_points.astype(np.int32)
    else:
         raise ValueError("polygon_points should be a list, tuple or numpy array ")
    # 创建一个与原图相同大小的全黑的掩码（mask）
    mask = np.zeros_like(image)

    # 将多边形区域填充为白色 (255)，即多边形内的区域为1【白色】，外部为0【黑色】
    cv2.fillPoly(mask, [polygon_points], (255, 255, 255))

    # 使用掩码提取多边形区域，掩码是白色的地方保留图像内容，黑色的地方则被遮掩
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image

#基于两个向量，计算两个向量的夹角
def vector_angle(vectorA, vectorB):
    '''
    vectorA,vectorB:ndarray, 两个向量
    返回：夹角角度
    '''
    # 计算向量A、B的内积
    dot_AB = np.dot(vectorA, vectorB)   #A[0]*b[0]+A[1]*b[1]
    # 计算向量A、B的模长
    mod_A = np.sqrt(np.dot(vectorA, vectorA))
    mod_B = np.sqrt(np.dot(vectorB, vectorB))
    # 计算向量A、B的夹角,得到弧度值
    cosine_angle=dot_AB/(mod_A*mod_B)
    theta_radians=np.arccos(cosine_angle)   #或者  math.degrees(math.acos(cosine_angle))
    # 将弧度转换为角度
    theta_degrees = theta_radians * 180 / np.pi
    return theta_degrees


#基于三个点A/B/C坐标，计算夹角BAC
def angle_BAC(A, B, C):
    '''
    A,B,C:ndarray, 三点坐标
    返回：夹角角度BAC
    '''
    # 向量 AB 和 BC
    ab_x = B[0] -A[0]
    ab_y = B[1] -A[1]
    ac_x = C[0] - A[0]
    ac_y =C[1] - A[1]

    # 计算向量的点积
    dot_product = ab_x * ac_x + ab_y * ac_y

    # 计算向量的模长
    ab_magnitude = math.sqrt(ab_x ** 2 + ab_y ** 2)
    ac_magnitude = math.sqrt(ac_x ** 2 + ac_y ** 2)
    # 计算余弦值
    cos_theta = dot_product / (ab_magnitude * ac_magnitude)
    # 计算夹角的弧度
    theta_radians = math.acos(cos_theta)
    # 将弧度转换为角度
    theta_degrees = math.degrees(theta_radians)

    return theta_degrees


if __name__ == '__main__':

    a=np.array([1,1])
    b=np.array([4,5])
    c=np.array([100,1])
    print(angle_BAC(a,b,c))

    A=b-a
    B=c-a
    print(vector_angle(A,B))
