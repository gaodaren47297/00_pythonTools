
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


path =fr'D:\DataSets\ship_fire'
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

path=r'/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/16_ok/cam0_20251023-145409-641_033925/images'
saveDir=r'/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/16_ok/cam0_20251023-145409-641_033925/images_balance'
# balance_img(path,saveDir)

#把遍历目录下的所有文件夹，移动到指定的位置
def mv_files_to(input,savedir,space=''):

    os.makedirs(savedir,exist_ok=True)

    files = os.listdir(input)
    filepaths = [os.path.join(input, file) for file in files]
    # count = 0
    filepaths = tqdm(filepaths)
    for file in filepaths:
        if os.path.isdir(file):
            space="\t"
            mv_files_to(file, savedir,space)
        else:
            filename=os.path.basename(file)
            basedir=os.path.basename(os.path.dirname(file))
            save_path = os.path.join(savedir,basedir+"_"+filename )

            #防止已存在的同名文件被覆盖
            # n=0
            # na,suffix=filename.split('.')
            # while os.path.exists(save_path):
            #     n+=1
            #     save_path = os.path.join(savedir,f'{na}_{n}.{suffix}')

            shutil.move(file, save_path)
            # count += 1
        filepaths.set_description(f"{space}正在进行文件移动：")

    # print(f"{space}完成移动的数据为：{count}")


path=rf'C:\Users\admin\Desktop\111images'
savedir=path
mv_files_to(path,savedir)

#对于连续帧的图像，每隔一定帧保存一张
def delete_frames(inpudir,save_path=None,interval=15,space=""):
    files = os.listdir(inpudir)
    filepaths=[os.path.join(inpudir,file) for file in files]
    count=0
    filepaths=tqdm(filepaths)

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)

    for file in filepaths:
        if os.path.isdir(file):
            delete_frames(file,interval,space=space+"\t",save_path=save_path)

        #每隔interval保存一张图
        else:
            if count%interval==0:
                count += 1
                continue
            count+=1
            if save_path is not None:
                filename=os.path.basename(file)
                basedir=os.path.basename(os.path.dirname(file))
                # save_path = os.path.join(save_path,basedir+"_"+filename )
                fille_save_path = os.path.join(save_path,filename )
                shutil.move(file, fille_save_path)
            else:
                os.remove(file)
    filepaths.set_description(desc=f"{space}删除进度：")

#删除连续帧的图像，每隔15帧保存一张，
# save_path为None则在原目录删除，save_path不为None则移动到指定目录
# delete_frames(path,save_path=savedir,interval=10,)