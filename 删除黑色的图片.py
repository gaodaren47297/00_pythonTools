import os
import shutil

import cv2 as cv
from tqdm import tqdm

def del_darkimgs(pathdir,thresh=20,raito=0.9):
    delete_dir=pathdir+"/del_dark"
    os.makedirs(delete_dir,exist_ok=True)
    for i in tqdm(os.listdir(pathdir)):
        if not i.endswith(("jpg","bmp","png")):   #过滤非图文件
            continue

        filepath=os.path.join(pathdir,i)
        if os.path.isdir(filepath):   #文件夹跳过
            continue

        img=cv.imread(filepath)
        h,m,_=img.shape
        mask=img<thresh
        if (mask.sum()/(h*m))> raito:   #黑色的占比大于ratio
            delete_path=os.path.join(delete_dir,i)
            shutil.move(filepath,delete_path)

if __name__ == '__main__':
    path=fr"C:\Users\Administrator\Desktop\data\DroneVihecle\val\valimg"
    del_darkimgs(path)