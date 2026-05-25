#删除连续帧的部分数据
import os
import shutil

from tqdm import tqdm

#把遍历目录下的所有文件夹，移动到指定的位置
def mv_file_to(input,savedir,space=''):

    os.makedirs(savedir,exist_ok=True)

    files = os.listdir(input)
    filepaths = [os.path.join(input, file) for file in files]
    # count = 0
    filepaths = tqdm(filepaths)
    for file in filepaths:
        if os.path.isdir(file):
            space="\t"
            mv_file_to(file, savedir,space)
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

def main():
    path=r'D:\2526RGB\dump_y2526_rgb\video8'
    # savedir=path.replace('video1','video1_noUse')
    savedir=path+"_noUse"
    #删除连续帧的图像，每隔15帧保存一张，
    # save_path为None则在原目录删除，save_path不为None则移动到指定目录
    delete_frames(path,save_path=savedir,interval=10,)

    # mv_file_to(path,savedir)

if __name__ == '__main__':
    main()
