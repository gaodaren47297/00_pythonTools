import os
from tqdm import tqdm
import cv2


def VisDrone_to_yolo(srcimg,srclabel,tarlabel,ignored=True,wheels=4):

    os.makedirs(tarlabel,exist_ok=True)

    imgs= os.listdir(srcimg)
    imgs=tqdm(imgs)
    for img in imgs:
        #img h w
        imgpath=os.path.join(srcimg,img)
        #不是文件，不进行后续操作
        if not os.path.isfile(imgpath):
            continue
        imgh,imgw,_=cv2.imread(imgpath).shape

        #读取源标签，并转换
        txt=img.rsplit(".",1)[0]+".txt"
        labelpath=os.path.join(srclabel,txt)
        newlines = []
        with open(labelpath,'r') as f:
            lines=f.readlines()
            for line in lines:
                line=line.strip().split(",")
                cls=line[5]
                #过滤掉忽略区域
                if cls in["0","11"] and ignored:
                    continue
                #过滤掉3轮或者2轮车
                if cls in ["3","7","8","10"] and wheels!=3:
                    continue

                #统一为车：car
                if cls in ["4","5","6","9"] :
                    ncls="0"
                # 把 行人pedestrian+人person 统一为： person
                if cls in ["1","2"]:
                    ncls="1"

                xl,yt,w,h=int(line[0]),int(line[1]),int(line[2]),int(line[3])
                xc=xl+w/2     #box左上的点转为中心点
                yc=yt+h/2
                newlines.append(f"{ncls} {xc/imgw} {yc/imgh} {w/imgw} {h/imgh}\n")

        #保存转化后的txt
        tarlabelpath = os.path.join(tarlabel, txt)
        with open(tarlabelpath,'w') as f:
            f.writelines(newlines)

def main():
    srcimg=rf"C:\Users\Administrator\Desktop\test"
    srclabel=rf"C:\Users\Administrator\Desktop\test\annotations"
    tarlabel=rf"C:\Users\Administrator\Desktop\test\label"

    srcimg=rf"E:\02dataset\droneData\VisDrone2019\VisDrone2019-DET-val\images"
    srclabel=rf"E:\02dataset\droneData\VisDrone2019\VisDrone2019-DET-val\annotations"
    tarlabel=rf"E:\02dataset\droneData\VisDrone2019\VisDrone2019-DET-val\labels"


    VisDrone_to_yolo(srcimg,srclabel,tarlabel)

if __name__ == '__main__':
    main()