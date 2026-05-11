import os.path
import random
import cv2
import numpy as np
import shutil
from PIL import Image
from tqdm import  tqdm
from skimage import io
import time

# 对图片进行统一化处理
def resize_image(img, new_width=640, new_height=640, keep_aspect_ratio=False):
    img0=img
    # img = Image.open(image_path)
    if new_width and new_height:
        if keep_aspect_ratio:
            img_width, img_height = img.size
            scale = min(new_width / img_width, new_height / img_height)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
        img0= img.resize((new_width, new_height))

    return img0

#计算两张img的相似度
def similar_judg(imgpath1,imgpath2,method:str="cosin"):  #默认余弦相似度
     #读取图
    image1 = Image.open(imgpath1)
    image2 = Image.open(imgpath2)
     # 尺寸统一
    image1 = resize_image(image1, )
    image2 = resize_image(image2, )

    if method=="cosin":    # 计算图片的余弦距离


        images = [image1, image2]
        vectors = []
        norms = []
        for image in images:
            vector = []
            for pixel_tuple in image.getdata():
                vector.append(np.average(pixel_tuple))
            vectors.append(vector)
            # linalg=linear（线性）+algebra（代数），norm则表示范数
            # 求图片的范数？？
            norms.append(np.linalg.norm(vector, 2))
        a, b = vectors
        a_norm, b_norm = norms
        # dot返回的是点积，对二维数组（矩阵）进行计算
        similar = np.dot(a / a_norm, b / b_norm)
        return similar

    if method=="mse":   #均方差
        # 尺寸统一
        image1 = resize_image(image1, )
        image2 = resize_image(image2, )

        image1 = np.array(image1)/255.0
        image2 = np.array(image2)/255.0
        # result = np.sum((image1 - image2) ** 2) / len(image2)
        result = np.sum((image1 - image2) ** 2) / np.sum(image1*image2)
        return 1-result     #均方差越小，相似值越大
    if method=="simple":           #简单计算对应像素的值相等的占比，占比越高越相似。
        image1 = np.array(image1)/255.0
        image2 = np.array(image2)/255.0
        return np.sum(image1==image2)/image2.size

'''-----------传入文件，删除dir1中的重复图片----------'''
def del_repeated_img(deldir1:str,dir2:str=None,similar:float=0.9,method:str="mse"):
    dir1lists=[i for i in os.listdir(deldir1) if os.path.isfile(os.path.join(deldir1,i))]
    dir=deldir1
    temps=[]
    count=0
    if dir2 is not None:
        temps = [i for i in os.listdir(dir2) if os.path.isfile(os.path.join(dir2,i))]
        dir=dir2

    # for list in dir1lists:
    pbar = tqdm(dir1lists)
    for list in pbar:

        flag = True  # 当比较同一个文件夹内的img时，判断改图的名字是否需要添加到temps中
        dir1path=os.path.join(deldir1,list)
        # temps0=tqdm(temps)
        for temp in temps:
            tempath=os.path.join(dir,temp)
            #判断相似度
            if similar_judg(dir1path,tempath,method=method)>=similar:
                os.remove(dir1path)
                flag=False
                count+=1
                break   #不再继续和dir2中的剩余img比较
            # temps0.set_description("    DIR2 processing：")
        if flag and dir2 is None :
            temps.append(list)
        pbar.set_description("deleting repeated img process：")
    print(f"完成删除重复图片{count}张")

#从一个文件夹中删除和指定图片相似的文件，大小相同
def del_repeatimgs(imgpath,deldir,thresh=100000,get_thresh=False,fileprefix='',filesufix=''):
    img0=cv2.imread(imgpath)/255
    assert not isinstance(img0,type(None)),f'文件路径有误或不是图像文件：{imgpath}'


    img0wh=(img0.shape[1],img0.shape[0])
    if os.path.isfile(deldir):
        delimgs=[deldir]
    else:
        # delimgs=[os.path.join(deldir,i) for i in os.listdir(deldir) if i.lower().endswith((filesufix+'.png',filesufix+'.jpg',filesufix+'.jpeg',))]
        delimgs=[os.path.join(deldir,i) for i in os.listdir(deldir) if i.endswith((filesufix+'.png',filesufix+'.jpg',filesufix+'.jpeg',filesufix+'.tif',filesufix+'.tiff'))]
        if fileprefix:
            delimgs=[i for i in delimgs if os.path.basename(i).startswith(fileprefix)]
    delimgs=tqdm(delimgs)
    count=0
    for i in delimgs:
        if os.path.basename(imgpath)==os.path.basename(i):
            continue
        img=cv2.imread(i)
        assert not isinstance(img,type(None)), f'文件路径有误或不是图像文件：{i}'
        if img.shape!=img0.shape:
            img=cv2.resize(img,img0wh)/255
        else:
            img=img/255
        if get_thresh:
            thresh=int(np.sum(np.abs(img-img0)))
            print('两张图片归一化后的thresh值为：',thresh)
            return thresh

        if np.sum(np.abs(img-img0))<thresh:
            os.remove(i)
            print(i)
            count+=1
        delimgs.set_description('delete process：')
    print(f'删除了 {count} 张相同的图像')


def main():
    # '''------------------删除文件夹中重复/相似度高的图片----------------------'''


    imgpath = r' E:\01project\02project_motorcycle\yolov5-7.0-motorcycle\result\N2-argudata202403\imgs\31104403002016010777_1085AA126AA7891ED9DF3D01_2024-03-14_11-36-03_016.jpg'
    imgpathB = r'E:\01project\02project_motorcycle\yolov5-7.0-motorcycle\result\N2-argudata202403\imgs\31104403002016010777_1085AA126AA7891ED9DF3D01_2024-03-15_20-53-08_016.jpg'
    thresh = del_repeatimgs(imgpath, imgpathB, get_thresh=True)
    # for i in ('2024-07-05','2024-07-10','2024-07-09','2024-07-08','2024-07-07','2024-07-06',):
    # for i in ('2024-07-18',):
    deldir = rf'E:\01project\02project_motorcycle\yolov5-7.0-motorcycle\result\N2-argudata202403\imgs'
    del_repeatimgs(imgpath,deldir,thresh=thresh+10000,fileprefix='31104403002016010777',filesufix='')



if __name__ == "__main__":
    main()
