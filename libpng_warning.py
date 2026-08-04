

import os
from tqdm import tqdm
import cv2


"警告，libpng warning: iCCP: known incorrect sRGB profile"
def libpng_warning(srcpath,save_dir,is_rm_src):
    file_path = [os.path.join(srcpath, i) for i in os.listdir(srcpath)] if os.path.isdir(srcpath) else [srcpath]
    save_path =[os.path.join(save_dir, i) for i in os.listdir(srcpath)] if os.path.isdir(srcpath) else [os.path.join(save_dir,os.path.split(srcpath)[1])]
    for i in tqdm(range(len(file_path))):
        # 读取图像
        image = cv2.imread(file_path[i])
        # 移除颜色配置文件
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将BGR颜色空间转换为RGB颜色空间
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # 再将RGB颜色空间转换回BGR颜色空间

        if is_rm_src:
            os.remove(file_path[i])
        # 保存图像
        cv2.imwrite(save_path[i], image)

#解决 corrupt JPEG restored and saved
def corrupt_JPEG(srcpath,savedir,is_rm_src):
    file_path = [os.path.join(srcpath, i) for i in os.listdir(srcpath) if i.endswith(('png','jpg','jpeg'))] if os.path.isdir(srcpath) else [srcpath]
    for i in tqdm(range(len(file_path))):
        # 读取图像
        image = cv2.imread(file_path[i])
        if is_rm_src:
            os.remove(file_path[i])
        # 保存图像
        name=file_path[i].split('.')[0]+'.jpg'
        savepath=os.path.join(savedir,name)
        cv2.imwrite(savepath, image)


if __name__=='__main__':
    srcpath = r"E:\02datasets\01motorcycle_pet\02pet_dog_cat\imgs\img_nolabel" #
    save_dir=srcpath
    is_rm_src=True

    # libpng_warning(srcpath, save_dir, is_rm_src)
    corrupt_JPEG(srcpath,save_dir,is_rm_src)
