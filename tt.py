
import os
from pathlib import Path

import cv2
from tqdm import tqdm
import shutil
import numpy as np
#在文件名前面添加当前目录的文件夹名作为前缀
def add_dirName_to_fileprefix(path):
    '''
    在文件名前面添加当前目录的文件夹名作为前缀
    --label
        --11.txt
        --22.txt
    函数运行后的结果：
    --label
        --label_11.txt
        --label_22.txt
    '''
    dir_name=os.path.basename(path)
    files=os.listdir(path)
    for file in tqdm(files):
        if os .path.isdir(fr'{path}/{file}'):
            add_dirName_to_fileprefix(fr'{path}/{file}')
            continue

        newfile=fr"{dir_name}_{file}"
        os.rename(fr'{path}/{file}',fr'{path}/{newfile}')


path =fr'F:\01project\CS-2472\1104\60fps_rgb'
# add_dirName_to_fileprefix(path)

#删除文件名中的指定字段
def remove_word_from_fileName(path,wordList):
    '''
    --tt
        --label_11.txt
        --label_22.txt
    去掉'label_'字段， 函数运行后的结果：
    --tt
        --11.txt
        --22.txt

    '''
    files=os.listdir(path)
    for file in tqdm(files):

        #如果是文件夹进行遍历
        if os .path.isdir(fr'{path}/{file}'):
            remove_word_from_fileName(fr'{path}/{file}',wordList)
            continue

        #是文件时，遍历wordList，替换掉所有指定的字段
        newfile=file
        for word in wordList:
            if word in file:
                newfile=newfile.replace(word,'')

        os.rename(fr'{path}/{file}',fr'{path}/{newfile}')

path =fr'F:\01project\CS-2472\1104\50fps_zlhw'
wordlist=['images_','labels_']
# remove_word_from_fileName(path,wordlist)

#把目录下的所有所有文件，移动到指定目录下【如果存在同名文件，有覆盖的风险】
def mv_file_to(input,savedir,):
    os.makedirs(savedir,exist_ok=True)
    for file in tqdm(os.listdir(input)):
        filePath=os.path.join(input,file)
        if os.path.isdir(filePath):
            mv_file_to(filePath,savedir)
            continue
        elif os.path.isfile(filePath):
           if os.path.exists(fr'{savedir}/{file}'):
               print(f'{savedir}目录中已存在文件{file},未移动文件:{input}/{file}')
               continue
           shutil.move(fr'{input}/{file}',fr'{savedir}/{file}')

input=r'F:\01project\CS-2472\1104\120fps_rgb'
savedir=r'F:\01project\CS-2472\1104\50fps_zlhw'
# mv_file_to(input,input)

#白平衡图像
def balance_img(rggb_img,saveDir=None):
    rggb_imgs=None
    if os.path.isfile(rggb_img):
        rggb_imgs=[rggb_img]
    elif os.path.isdir(rggb_img):
        rggb_imgs=[os.path.join(rggb_img,file) for file in os.listdir(rggb_img)]
    elif isinstance(rggb_img,np.ndarray):
        rggb_imgs=[rggb_img]

    if saveDir:
        os.makedirs(saveDir,exist_ok=True)

    cv2.namedWindow("image",cv2.WINDOW_NORMAL)
    filename=None
    for rggb_file in rggb_imgs:
        if os.path.isfile(rggb_file):
            rggb=cv2.imread(rggb_file)
            filename=os.path.basename(rggb_file)
        rggb[:,:,1] = rggb[:,:,1]*0.8
        rggb[:,:,0] = rggb[:,:,0]*0.9
        cv2.imshow("image", rggb)
        cv2.waitKey(0)

        if saveDir:
            if filename is None:
                filename='outimg.jpg'
            cv2.imwrite(os.path.join(saveDir,filename),rggb)

path=r'/home/gp/0workspace/01project/CSY2472/project_202510_shooting/16_ok/cam0_20251023-145409-641_033925/images'
saveDir=r'/home/gp/0workspace/01project/CSY2472/project_202510_shooting/16_ok/cam0_20251023-145409-641_033925/images_balance'
balance_img(path,saveDir)