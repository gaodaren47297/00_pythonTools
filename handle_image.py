import os
import os.path
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import shutil
from PIL import Image
from tqdm import  tqdm
from pathlib import Path
# from skimage import io
# import time
from xml.etree import ElementTree as ET

# 定义常量
IMAGE_DIR = "images"


def _win_long_path(path: str) -> str:
    """Windows 下为超长路径加上 \\\\?\\ 前缀，避免 MAX_PATH(260) 限制。"""
    path = os.path.abspath(path)
    if os.name != "nt":
        return path
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path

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

def similar_judg(image1,image2,method:str="mse"):  #默认余弦相似度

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
        result = np.sum((image1 - image2) ** 2) / np.sum(image1*image2)
        return 1-result     #均方差越小，相似值越大
    if method=="simple":           #简单计算对应像素的值相等的占比，占比越高越相似。
        return np.sum(image1==image2)/image2.size


'''---------图片后缀名统一为.jpg---------'''
def rename_suffix(dir_path: str, quality: int = 95):
    def copyfile(imgPath, tarPath):

        # image=cv2.imdecode(np.fromfile(imgPath, dtype=np.uint8), cv2.IMREAD_UNCHANGED)   #读取中文路径
        # # image=cv2.imread(imgPath)
        # # 移除颜色配置文件
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将BGR颜色空间转换为RGB颜色空间
        # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # 再将RGB颜色空间转换回BGR颜色空间
        # cv2.imencode(".jpg", image)[1].tofile(tarPath)   #写入中文路径
        # # cv2.imwrite(tarPath,image)
        with open(imgPath, "rb") as f,open(tarPath,'wb') as w:
            data=f.read()
            w.write(data)


    """把目录内图片后缀统一为 .jpg，并保存为真正的 JPEG。"""
    known_exts = {".jpeg", ".png", ".bmp", ".webp", ".gif", ".crdownload", ".xhscdn"}
    names = [
        name for name in os.listdir(dir_path)
        if os.path.isfile(os.path.join(dir_path, name))
    ]
    for name in tqdm(names, desc="统一图像后缀名"):
        src = os.path.join(dir_path, name)
        stem, ext = os.path.splitext(name)
        ext = ext.lower()
        if ext == ".jpg":
            continue
        # .JPG / .Jpeg 这类只改大小写，不重新编码
        if ext == ".jpeg" or name.lower().endswith(".jpg"):
            dst = os.path.join(dir_path, stem + ".jpg")
            if os.path.abspath(src) != os.path.abspath(dst):
                if os.path.exists(dst):
                    print(f"目标已存在，已跳过: {name}")
                    continue
                os.replace(src, dst)
            continue
        if ext in known_exts:
            out_stem = stem
        elif ext == "":
            out_stem = name
        elif name.count(".") > 1:
            out_stem = name[:name.find(".")]
        else:
            continue
        dst = os.path.join(dir_path, out_stem + ".jpg")
        if os.path.exists(dst):
            print(f"目标已存在，已跳过: {name}")
            continue
        data = np.fromfile(src, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if image is None and ext == ".gif":
            cap = cv2.VideoCapture(src)
            ok, image = cap.read()
            cap.release()
            if not ok:
                image = None
        if image is None:
            print(f"无法解码，已跳过: {name}")
            continue
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            print(f"编码失败，已跳过: {name}")
            continue
        buf.tofile(dst)
        os.remove(src)


'''-------将图片名统一为img00xxx.jpg 格式----------'''

def _copy_to_temp(img, src_imgDir, tar_imgdir, src_label_dir, tar_labeldir, label_suffix):
    """
    阶段1：并行拷贝到唯一临时文件，避免直接写最终名导致
    1) 失败占号产生断号  2) 同目录下目标名与其他任务源文件冲突
    返回 dict 或失败信息。
    """
    src_imgPath = os.path.join(src_imgDir, img)
    ext = img.split(".")[-1]
    new_ext = "jpg" if ext.lower() in ("png", "jpg", "jpeg") else ext
    token = uuid.uuid4().hex
    tmp_img = os.path.join(tar_imgdir, f".__rename_tmp_{token}.{new_ext}")
    src_open = _win_long_path(src_imgPath)
    tmp_open = _win_long_path(tmp_img)

    try:
        with open(src_open, "rb") as r, open(tmp_open, "wb") as w:
            w.write(r.read())
    except OSError as e:
        return {"ok": False, "img": img, "msg": fr"拷贝失败，跳过: {src_imgPath} -> {e}"}

    tmp_label = None
    src_labelPath = None
    if src_label_dir:
        src_labelname = img[:img.rfind(".")] + "." + label_suffix
        src_labelPath = os.path.join(src_label_dir, src_labelname)
        src_label_open = _win_long_path(src_labelPath)
        if os.path.exists(src_label_open):
            tmp_label = os.path.join(tar_labeldir, f".__rename_tmp_{token}.{label_suffix}")
            try:
                shutil.copyfile(src_label_open, _win_long_path(tmp_label))
            except OSError as e:
                try:
                    os.remove(tmp_open)
                except OSError:
                    pass
                return {"ok": False, "img": img, "msg": fr"处理标签失败: {src_labelPath} -> {e}"}
        else:
            # 图已拷贝成功，标签缺失只告警，仍参与连续编号
            pass

    return {
        "ok": True,
        "img": img,
        "src_imgPath": src_imgPath,
        "src_labelPath": src_labelPath,
        "tmp_img": tmp_img,
        "tmp_label": tmp_label,
        "new_ext": new_ext,
        "label_missing": bool(src_label_dir and tmp_label is None),
    }


def rename_file(src_imgDir: str,
                       src_label_dir:str=None,
                       tarDir: str=None,
                       startnum:int=0,
                       label_suffix:str="xml",
                       prefix:str="",
                       suffix:str="img",
                       length:int=6,
                       delete_src=False,
                       max_workers:int=None):
    #目标文件存储路径的处理：
    tar_imgdir=tarDir+"\\images" if tarDir else src_imgDir
    if not os.path.exists(tar_imgdir):
        os.makedirs(tar_imgdir,exist_ok=True)

    tar_labeldir = None
    if src_label_dir is not None:
        annotation="xmls"if label_suffix=="xml" else "labels"
        tar_labeldir=tarDir+fr"\\{annotation}" if tarDir else src_label_dir
        if not os.path.exists(tar_labeldir):
            os.makedirs(tar_labeldir, exist_ok=True)

    imgs = [
        x for x in os.listdir(src_imgDir)
        if x.lower().endswith(("png", "jpg", "jpeg", "mp4", "bmp"))
        and not x.startswith(".__rename_tmp_")
    ]
    random.shuffle(imgs)
    random.shuffle(imgs)

    if max_workers is None:
        max_workers = min(32, (os.cpu_count() or 4) * 2)

    # ----- 阶段1：并行拷到临时文件（不占最终序号）-----
    staged = [None] * len(imgs)
    fail_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                _copy_to_temp, img, src_imgDir, tar_imgdir,
                src_label_dir, tar_labeldir, label_suffix,
            ): idx
            for idx, img in enumerate(imgs)
        }
        with tqdm(total=len(future_map), desc="copy to temp：") as pbar:
            for future in as_completed(future_map):
                idx = future_map[future]
                result = future.result()
                staged[idx] = result
                if not result["ok"]:
                    fail_count += 1
                    tqdm.write(result["msg"])
                elif result.get("label_missing"):
                    tqdm.write(fr'标签不存在，跳过标签: {result["img"]}')
                pbar.update(1)

    # ----- 阶段2：按原列表顺序，仅对成功项分配连续序号并落最终名 -----
    num = startnum
    ok_count = 0
    with tqdm(total=sum(1 for r in staged if r and r["ok"]), desc="rename final：") as pbar:
        for result in staged:
            if not result or not result["ok"]:
                continue
            newimg = f"{prefix}{str(num).zfill(length)}{suffix}.{result['new_ext']}"
            tar_imgpath = os.path.join(tar_imgdir, newimg)
            tmp_img_open = _win_long_path(result["tmp_img"])
            tar_img_open = _win_long_path(tar_imgpath)
            try:
                # 同名则临时文件直接顶替；否则原子替换到最终名
                if os.path.abspath(result["tmp_img"]) != os.path.abspath(tar_imgpath):
                    os.replace(tmp_img_open, tar_img_open)
                if result["tmp_label"] and tar_labeldir:
                    tar_labelPath = os.path.join(
                        tar_labeldir, newimg[:newimg.rfind(".")] + "." + label_suffix
                    )
                    os.replace(_win_long_path(result["tmp_label"]), _win_long_path(tar_labelPath))
                if delete_src:
                    src_open = _win_long_path(result["src_imgPath"])
                    # 源与最终目标不是同一文件时才删源
                    if os.path.abspath(result["src_imgPath"]) != os.path.abspath(tar_imgpath):
                        try:
                            if os.path.exists(src_open):
                                os.remove(src_open)
                        except OSError as e:
                            tqdm.write(fr'删除源图失败: {result["src_imgPath"]} -> {e}')
                    if result["src_labelPath"]:
                        src_label_open = _win_long_path(result["src_labelPath"])
                        try:
                            if os.path.exists(src_label_open):
                                os.remove(src_label_open)
                        except OSError as e:
                            tqdm.write(fr'删除源标签失败: {result["src_labelPath"]} -> {e}')
            except OSError as e:
                fail_count += 1
                tqdm.write(fr'最终命名失败: {result["img"]} -> {e}')
                # 尽量清理临时文件
                for p in (result.get("tmp_img"), result.get("tmp_label")):
                    if p:
                        try:
                            os.remove(_win_long_path(p))
                        except OSError:
                            pass
                pbar.update(1)
                continue

            num += 1
            ok_count += 1
            pbar.update(1)

    print(f"重命名完成：成功 {ok_count} 张，失败 {fail_count} 张，"
          f"序号 {startnum} ~ {num - 1 if ok_count else '无'}，workers={max_workers}")

'''-----------传入文件，删除dir1中的重复图片----------'''
def del_repeated_img(deldir1:str,dir2:str=None,similar:float=0.9,method:str="simple"):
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
        # 读取图
        image1 = Image.open(dir1path)
        # 尺寸统一
        image1 = resize_image(image1, )
        image1 = np.array(image1) / 255.0
        for temp in temps:
            tempath=os.path.join(dir,temp)
            # 读取图
            image2 = Image.open(tempath)
            # 尺寸统一
            image2 = resize_image(image2, )
            image2 = np.array(image2) / 255.0
            #判断相似度
            if similar_judg(image1,image2,method=method)>=similar:
                os.remove(dir1path)
                flag=False
                count+=1
                break   #不再继续和dir2中的剩余img比较
            # temps0.set_description("    DIR2 processing：")
        if flag and dir2 is None :
            temps.append(list)
        pbar.set_description("deleting repeated img process：")
    print(f"完成删除重复图片{count}张")


def _safe_move_file(src: str, dst_dir: str, keep_name: str = None):
    """
    安全移动：先 copy2 校验大小，成功后再删源。
    支持 Windows 超长路径；失败时不删除源文件。
    返回 (ok, message, dest_path_or_None)
    """
    if keep_name is None:
        keep_name = os.path.basename(src)
    os.makedirs(_win_long_path(dst_dir), exist_ok=True)
    dst = os.path.join(dst_dir, keep_name)
    src_l = _win_long_path(src)
    dst_l = _win_long_path(dst)

    if not os.path.exists(src_l):
        return False, fr"源文件不存在，跳过: {src}", None
    try:
        shutil.copy2(src_l, dst_l)
        if not os.path.exists(dst_l) or os.path.getsize(dst_l) != os.path.getsize(src_l):
            if os.path.exists(dst_l):
                try:
                    os.remove(dst_l)
                except OSError:
                    pass
            return False, fr"拷贝校验失败，已保留源文件: {src}", None
        os.remove(src_l)
        return True, "ok", dst
    except OSError as e:
        # 目标路径仍失败时，尝试用短文件名落盘，避免被迫删除
        stem, ext = os.path.splitext(keep_name)
        short_name = f"longname_{uuid.uuid4().hex[:16]}{ext}"
        dst_short = os.path.join(dst_dir, short_name)
        dst_short_l = _win_long_path(dst_short)
        try:
            shutil.copy2(src_l, dst_short_l)
            if os.path.exists(dst_short_l) and os.path.getsize(dst_short_l) == os.path.getsize(src_l):
                os.remove(src_l)
                map_log = os.path.join(dst_dir, "_longname_map.txt")
                with open(_win_long_path(map_log), "a", encoding="utf-8") as f:
                    f.write(f"{short_name}\t{keep_name}\n")
                return True, fr"路径过长，已用短名保存: {short_name} <= {keep_name}", dst_short
        except OSError:
            pass
        # 清理可能的不完整目标
        for p in (dst_l, dst_short_l):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
        return False, fr"移动失败，已保留源文件: {src} -> {e}", None


def _safe_remove_file(path: str):
    """仅在文件存在时删除；失败不抛到外层。返回 (ok, msg)"""
    path_l = _win_long_path(path)
    if not os.path.exists(path_l):
        return False, fr"待删文件不存在，跳过: {path}"
    try:
        os.remove(path_l)
        return True, "ok"
    except OSError as e:
        return False, fr"删除失败，已跳过: {path} -> {e}"


#根据annotation列表删除没有annotation的图片(默认针对xml文件)
def delimg_by_label(imgdir,labeldir,suffix:str='xml',is_delete=False):
    """
    删除/隔离没有对应标签的图片。
    is_delete=False（默认）: 移动到 img_nolabel，绝不直接删。
    is_delete=True: 才真正删除；单文件失败会跳过，不影响其余文件。
    """
    skip_names = {"img_nolabel", "label_noimg"}
    mvpath = os.path.join(imgdir, "img_nolabel")
    if not is_delete:
        os.makedirs(_win_long_path(mvpath), exist_ok=True)

    imglists = [
        i for i in os.listdir(imgdir)
        if os.path.isfile(os.path.join(imgdir, i))
        and i not in skip_names
        and not i.startswith(".__rename_tmp_")
    ]
    count, fail = 0, 0
    for img in tqdm(imglists, desc="delimg_by_label"):
        imgpath = os.path.join(imgdir, img)
        labelpath = os.path.join(labeldir, img.rsplit(".", 1)[0] + "." + suffix)
        if os.path.exists(_win_long_path(labelpath)):
            continue
        if is_delete:
            ok, msg = _safe_remove_file(imgpath)
        else:
            ok, msg, _ = _safe_move_file(imgpath, mvpath, img)
        if ok:
            count += 1
            if msg != "ok":
                tqdm.write(msg)
        else:
            fail += 1
            tqdm.write(msg)
    print(f"完成{count}张无标签图片的{'删除' if is_delete else '移动'}，失败/跳过 {fail} 张")

#根据img列表删除没有img的annotations文件(默认针对xml文件)
def delabel_by_img(imgdir,labeldir,suffix:str='xml',is_delete=False):
    """
    删除/隔离没有对应图片的标签。
    is_delete=False（默认）: 移动到 label_noimg；移动失败保留源文件，不误删。
    """
    skip_names = {"classes.txt", "img_nolabel", "label_noimg"}
    mvdir = os.path.join(labeldir, "label_noimg")
    if not is_delete:
        os.makedirs(_win_long_path(mvdir), exist_ok=True)

    img_stems = {
        x.rsplit(".", 1)[0]
        for x in os.listdir(imgdir)
        if x.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"))
        and os.path.isfile(os.path.join(imgdir, x))
    }
    labellist = [
        x for x in os.listdir(labeldir)
        if x.endswith(suffix)
        and x not in skip_names
        and os.path.isfile(os.path.join(labeldir, x))
        and x.rsplit(".", 1)[0] not in img_stems
    ]

    count, fail = 0, 0
    for label in tqdm(labellist, desc="delabel_by_img"):
        del_labelpath = os.path.join(labeldir, label)
        if is_delete:
            ok, msg = _safe_remove_file(del_labelpath)
        else:
            ok, msg, _ = _safe_move_file(del_labelpath, mvdir, label)
        if ok:
            count += 1
            if msg != "ok":
                tqdm.write(msg)
        else:
            fail += 1
            tqdm.write(msg)
    print(f"完成{count}个无图片标签的{'删除' if is_delete else '移动'}，失败/跳过 {fail} 个")

#把n张图拼成一张图大图，背景用（114,114,114）填充
def merge_images(folder_dir, output_dir,num_peroutimg:int=4,prefix:str="merge"):
    # 获取文件夹中所有图片文件
    image_files = [f for f in os.listdir(folder_dir) if f.endswith(('.png','.jpg','.jpeg','.bmp'))]
    random.shuffle(image_files)

    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    # 确保文件数量是4的倍数
    num_images = len(image_files)
    num_groups = int(num_images // num_peroutimg)
    range_num_groups=tqdm(range(num_groups))
    for i in range_num_groups:
        # 创建一个空白的大图
        output_image = Image.new('RGB', (640, 640),(114,114,114))
        # 每组4张图
        images_in_group = image_files[i * num_peroutimg: (i + 1) * num_peroutimg]

        # 在大图中拼接每组的4张图
        for j, image_file in enumerate(images_in_group):
            image_path = os.path.join(folder_dir, image_file)
            img = Image.open(image_path)
            numclum = int(num_peroutimg ** 0.5)   #每行每列的img数量
            #对图进行缩放,等比例缩放为（640/numclum，640/numclum)范围
            rate=min(640/img.size[0]/numclum,640/img.size[1]/numclum)
            new_w=round(img.size[0]*rate)
            new_h=round(img.size[1]*rate)
            img=img.resize((new_w,new_h))

            # 将小图粘贴到大图中
            output_image.paste(img, (j %numclum* int(640/numclum), j//numclum *int(640/numclum)))

        # 保存拼接后的大图
        output_path=os.path.join(output_dir,f"{prefix}{num_peroutimg}{str(i).zfill(5)}.jpg")
        output_image.save(output_path)
        range_num_groups.set_description("merge processing：")

#标签统一化:更改标签的名字
def Uniform_label(labeldir,srcname,replaced):
    filelists=[ x for x in os.listdir(labeldir) if x.endswith((".txt",".xml"))]
    for file_name in filelists:
        file_path = os.path.join(labeldir, file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            str = f.read()
        with open(file_path, 'w+', encoding='utf-8') as f:
            str = str.replace(srcname, replaced)
            f.write(str)

def select_imgby_label(imgdir,labeldir,tarimg_dir,is_delete=None):
    labelist=[f for f in os.listdir(labeldir) if f.endswith(('xml','txt'))]
    # tarimg不存在时创建
    if not os.path.exists(tarimg_dir):
        os.makedirs(tarimg_dir)
    tqdm(labelist)
    count=0
    for label in tqdm(labelist):
        #设置源img path为NOne，当图片路径存在时赋值给imgsrc_path。（不确定img的后缀）
        imgsrc_path=None
        for i in ['jpg','png','jpeg']:
            if os.path.exists(f"{os.path.join(imgdir, label.rsplit('.',1)[0])}.{i}"):
                imgsrc_path=f"{os.path.join(imgdir,label.rsplit('.',1)[0])}.{i}"
        if imgsrc_path and os.path.isfile(imgsrc_path):
            img=os.path.split(imgsrc_path)[1].rsplit('.',1)[0]+'.jpg'  #统一为jpg
            imgtar_path=os.path.join(tarimg_dir,img)
            # shutil.copyfile(imgsrc_path,)
            with open(imgsrc_path,'rb') as r,open(imgtar_path,'wb') as w:
                data=r.read()
                w.write(data)
                #delete the source img
            if is_delete:
                os.remove(imgsrc_path)
            count+=1
    print(f'完成{count}张图的选取')

def select_labelby_img(imgdir,labeldir,tarlabel_dir,suffix="xml",is_delete=None):
    imglist= os.listdir(imgdir)
    count=0
    if not os.path.exists(tarlabel_dir):
        os.makedirs(tarlabel_dir)

    for img in tqdm(imglist):
        name=img.rsplit(".",maxsplit=1)[0]+"."+suffix
        srclabel=os.path.join(labeldir,name)
        if os.path.exists(srclabel):
            tarlabel=os.path.join(tarlabel_dir,name)
            shutil.copyfile(srclabel,tarlabel)
            if is_delete:
                os.remove(srclabel)
            count+=1
    print(f'完成{count}个标签的选取')


#根据img1中的图名，从img2中选出对应名字的图片到img1（覆盖img1中原有图片）
def select_imgfromimg2(img1dir,img2dir,is_delete=False):
    imgs=[i for i in os.listdir(img1dir) if os.path.isfile(os.path.join(img1dir,i)) and i.lower().endswith(('png','jpg','jpeg','bmp'))]
    count=0
    for img in tqdm(imgs):
        if os.path.exists(os.path.join(img2dir,img)):
            with open(os.path.join(img2dir,img),'rb') as r:
                data=r.read()
            with open(os.path.join(img1dir,img),'wb') as w:
                w.write(data)
                count+=1
            if is_delete:
                os.remove(os.path.join(img2dir,img))
    print('选择的数量有：',count)

#替换文件名中的某个字段
def repalce_word(dir ,find_word,replaced_word,is_delete=False):
    files=[i for i in os.listdir(dir) if os.path.isfile(os.path.join(dir,i)) and find_word in i]
    files=tqdm(files)
    for file in files:
        newname=file.replace(find_word,replaced_word)
        with open(os.path.join(dir, file), 'rb') as r:
            data = r.read()
        with open(os.path.join(dir, newname), 'wb') as w:
            w.write(data)
        if is_delete:
            os.remove(os.path.join(dir, file))





# 把在B中已存在的img，从A中删除
def delimgA_byimgB(Adir,Bdir):
    '''
    把在B中已存在的img，从A中删除
    '''
    Bimgs=[i  for i in os.listdir(Bdir) if i.lower().endswith(('jpg','png','jpeg','bmp'))]
    count=0
    Bimgs=tqdm(Bimgs)
    for img in Bimgs:
        Apath=os.path.join(Adir,img)

        if os.path.exists(Apath):
            os.remove(Apath)
            count+=1
        Bimgs.set_description('正在从A中删除已在B存在的同名文件：')
    print(fr'{os.path.basename(Adir)}文件夹中删除数量为：',count)


#挑选出包含指定类别(至少一个)的图片和标签
def select_imgTxt_by_cls(imgdir, labeldir,tardir, cls:list,suffix='.txt',del_src=False):
    imgs = [os.path.join(imgdir,f)  for f in os.listdir(imgdir) if os.path.isfile(os.path.join(imgdir,f))
            and f.endswith(('.jpg','.png','.jpeg','.JPG','.PNG','.JPEG','.bmp','.BMP','.tif','.TIF','.tiff','.TIFF'))]   #过滤文件夹+非图片文件

    cls=[ str(c) for c in cls]    #将cls列表中的元素转换为字符串
    count = 0    #统计符合条件的图片数量
    #创建目标文件夹
    tarimgdir=os.path.join(tardir,'images')
    tarlabeldir=os.path.join(tardir,'labels')
    os.makedirs(tarimgdir,exist_ok=True)
    os.makedirs(tarlabeldir,exist_ok=True)
    imgs = tqdm(imgs)    #显示进度条
    for imgpath in imgs:
        img_name = os.path.basename(imgpath)  #获取图片名
        name=os.path.splitext(img_name)[0]    #获取图片名（不含后缀）
        if suffix in ('.txt', '.TXT','txt', 'TXT') :
            txt_path = os.path.join(labeldir, name+'.txt')
            with open(txt_path,) as rstream:      #打开txt文件
                lines = rstream.readlines()
                for line in lines:
                    txtcls = line.strip().split()[0]    #获取txt文件中类别
                    if txtcls in cls:
                        tar_img = os.path.join(tarimgdir,img_name)
                        tar_label = os.path.join(tarlabeldir,name+'.txt')
                        shutil.copy(imgpath,tar_img)    #复制图片
                        shutil.copy(txt_path,tar_label)    #复制标签
                        count += 1
                        if del_src:
                            os.remove(imgpath)    #删除原图片
                            os.remove(txt_path)    #删除原标签
                        break
        elif suffix in ('.xml', '.XML','xml', 'XML') :

            xml_path = os.path.join(labeldir, name+'.xml')
            XML_tree = ET.parse(xml_path)
            root = XML_tree.getroot()
            for obj in root.iter('object'):
                txtcls = obj.find('name').text    #获取xml文件中类别
                if txtcls in cls:
                    tar_img = os.path.join(tarimgdir,img_name)
                    tar_label = os.path.join(tarlabeldir,name+'.xml')
                    os.copy(imgpath,tar_img)    #复制图片
                    os.copy(xml_path,tar_label)    #复制标签
                    count += 1
                    if del_src:
                        os.remove(imgpath)    #删除原图片
                        os.remove(xml_path)    #删除原标签
                    break

    print(f'共找到{count}张符合条件的图片和标签')


# 把xml中某个obj的cls 替换成指定的cls
def replace_cls_in_xml(srcdir, srccls: str=None, tarcls: str=None, tardir=None, is_delete=False):
    xmlpaths = [os.path.join(srcdir, xml) for xml in os.listdir(srcdir) if xml.lower().endswith('xml')]
    for xmlpath in xmlpaths:
        tree = ET.parse(xmlpath, parser=ET.XMLParser(encoding='utf-8'))
        root = tree.getroot()
        for obj in root.iter('object'):
            # 发现srccls时，替换为tarcls
            if obj.find('name').text =='Cargo_Ship\tw':
                obj.find('name').text = 'Cargo_Ship'
            elif obj.find('name').text =='Other_ship':
                obj.find('name').text = 'Other_Ship'
            elif obj.find('name').text == fr'Warship':
                obj.find('name').text = 'JunJian'
            elif obj.find('name').text == 'Passenger_ship':
                obj.find('name').text = 'Passenger_Ship'
            elif obj.find('name').text == 'Buoy':
                obj.find('name').text = 'buoy'
            elif obj.find('name').text in ('Person',):
                obj.find('name').text = 'person'
            # elif obj.find('name').text == 'sailboat':
            #     # print(fr'vessel：',os.path.basename(xmlpath))
            #     obj.find('name').text = 'Other_ship'
            # elif obj.find('name').text == 'otherShip':
            #     # print(fr'vessel：',os.path.basename(xmlpath))
            #     obj.find('name').text = 'Other_ship'
            # elif obj.find('name').text == 'offshore-ship':
            #     # print(fr'vessel：',os.path.basename(xmlpath))
            #     obj.find('name').text = 'Other_ship'

        tardir = srcdir
        if tardir is not None:
            tarpath = os.path.join(tardir, os.path.basename(xmlpath))
        tree.write(tarpath)
        if is_delete:
            os.remove(xmlpath)



def delete_images_contain_keywords(dir_path: str,key_words:str):
    """删除目录中文件名含「复件」的图片"""
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
    count = 0
    for name in os.listdir(dir_path):
        if key_words not in name:
            continue
        if not name.lower().endswith(img_exts):
            continue
        path = os.path.join(dir_path, name)
        if not os.path.isfile(path):
            continue
        os.remove(path)
        count += 1
        print(f'已删除: {path}')
    print(f'共删除 {count} 张含「{key_words}」的图片')

def select_fromA_byB(Adir, Bdir, Cdir=None):
    """
    根据 A 中的图片名，从 B 中挑选同名文件。
    - Cdir 有值：复制到 C
    - Cdir 为 None：用 B 覆盖 A 中同名文件
    """
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
    Aimgs = [
        f for f in os.listdir(Bdir)
        if os.path.isfile(os.path.join(Bdir, f)) and f.lower().endswith(img_exts)
    ]
    tardir = Cdir if Cdir is not None else Bdir
    if Cdir is not None:
        os.makedirs(Cdir, exist_ok=True)

    count = 0
    for name in tqdm(Aimgs):
        Apath = os.path.join(Adir, name)
        if not os.path.isfile(Apath):
            continue
        shutil.copy2(Apath, os.path.join(tardir, name))
        count += 1
    print(f'共挑选 {count} 个同名文件')

#一次更换一种类别
def replace_cls_in_yolo(srcdir, srccls=1, tarcls=0, tardir=None):
    """
    把 YOLO txt 中类别 srccls 改成 tarcls。
    tardir 为 None 时原地覆盖；指定则写到 tardir。
    """
    srccls, tarcls = str(srccls), str(tarcls)
    if tardir is not None:
        os.makedirs(tardir, exist_ok=True)

    txts = [
        f for f in os.listdir(srcdir)
        if f.lower().endswith('.txt') and os.path.isfile(os.path.join(srcdir, f))
        and f != 'classes.txt'
    ]
    file_count, box_count = 0, 0
    for name in tqdm(txts):
        srcpath = os.path.join(srcdir, name)
        with open(srcpath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        new_lines, changed = [], False
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                new_lines.append(line)
                continue
            if parts[0] == srccls:
                parts[0] = tarcls
                changed = True
                box_count += 1
            new_lines.append(' '.join(parts) + '\n')

        if not changed:
            continue
        outpath = os.path.join(tardir if tardir else srcdir, name)
        with open(outpath, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        file_count += 1
    print(f'共修改 {file_count} 个文件，{box_count} 个 box：{srccls} -> {tarcls}')

#一次多个类别：使用字典
def replace_cls_in_yolo_map(srcdir, cls_map: dict, tardir=None):
    """cls_map 例如 {1: 0, 2: 0}，把 1 和 2 都改成 0。"""
    cls_map = {str(k): str(v) for k, v in cls_map.items()}
    if tardir is not None:
        os.makedirs(tardir, exist_ok=True)

    txts = [
        f for f in os.listdir(srcdir)
        if f.lower().endswith('.txt') and os.path.isfile(os.path.join(srcdir, f))
        and f != 'classes.txt'
    ]
    file_count, box_count = 0, 0
    for name in tqdm(txts):
        srcpath = os.path.join(srcdir, name)
        with open(srcpath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        new_lines, changed = [], False
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                new_lines.append(line)
                continue
            if parts[0] in cls_map:
                parts[0] = cls_map[parts[0]]
                changed = True
                box_count += 1
            new_lines.append(' '.join(parts) + '\n')

        if not changed:
            continue
        outpath = os.path.join(tardir if tardir else srcdir, name)
        with open(outpath, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        file_count += 1
    print(f'共修改 {file_count} 个文件，{box_count} 个 box')

#递归目录：检查yolo标签是否越界超过目标类型数量
def check_cls_out_of_range(label_dir, num_classes: int):
    """
    递归遍历 label_dir 中所有 YOLO txt 标签，找出类别越界（< 0 或 >= num_classes）的文件并打印。
    :param label_dir:    标签文件根目录
    :param num_classes:  合法类别总数，如 4 表示合法类别为 0~3
    """
    txts = [
        os.path.join(root, f)
        for root, dirs, files in os.walk(label_dir)
        for f in files
        if f.lower().endswith('.txt') and f != 'classes.txt'
    ]
    bad_files = []
    for path in tqdm(txts):
        with open(path, 'r', encoding='utf-8') as fp:
            lines = fp.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
            except ValueError:
                bad_files.append((path, f'无法解析的类别值: {parts[0]}'))
                break
            if cls < 0 or cls >= num_classes:
                bad_files.append((path, f'越界类别: {cls}'))
                break

    print(f'\n共检查 {len(txts)} 个文件，发现 {len(bad_files)} 个问题文件：')
    for p, reason in bad_files:
        print(f'  [{reason}]  {p}')

#统计YOLO标签中有几个类别
def get_cls_ids_from_yolo(label_dir):
    """统计 YOLO 标签中出现过的类别 id 数量"""
    ids = set()
    for txt in Path(label_dir).rglob("*.txt"):
        if "class" in txt.name.lower():  # 跳过 classes.txt 之类
            continue
        for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            # if line.split()[0]==1 or line.split()[0]=='1':
            #     print(txt)

            ids.add(int(line.split()[0]))
            
    ids = sorted(ids)
    print(f"类别数量为：{len(ids)}， 分别是：{ids}")
    if ids:
        print(f"\nid 范围：{ids[0]} ~ {ids[-1]}")
        # 若期望连续 0..N-1，可检查空洞
        missing = [i for i in range(ids[0], ids[-1] + 1) if i not in ids]
        if missing:
            print(f"中间缺失的 id：{missing}")
    return ids

# 根据图像，生成空的YOLO标签
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def create_empty_yolo_labels(img_dir, label_dir=None, overwrite=False):
    """
    根据图片创建同名空 YOLO 标签 .txt（无目标/负样本）。
    label_dir 为 None 时：若路径含 images，则替换为 labels；否则写到图片同目录。
    """
    img_dir = Path(img_dir)
    if label_dir is None:
        s = str(img_dir)
        label_dir = Path(s.replace("images", "labels")) if "images" in s else img_dir
    else:
        label_dir = Path(label_dir)
    label_dir.mkdir(parents=True, exist_ok=True)

    count, skip = 0, 0
    for img in img_dir.iterdir():
        if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
            continue
        txt = label_dir / f"{img.stem}.txt"
        if txt.exists() and not overwrite:
            skip += 1
            continue
        txt.write_text("")  # 空文件
        count += 1
    print(f"已创建 {count} 个空标签，跳过已存在 {skip} 个 -> {label_dir}")


def main():
    ''' ------------------修改图片的后缀名为.jpg---------------------- '''
    src_imgdir = rf"C:\Users\admin\Desktop\tempData\ship_data_need_handle\Boatv1-boat\images"
    # rename_suffix(src_imgdir)

    '''-------统一文件名：img000XX.jpg-----------'''
    

    img_dir=fr'C:\Users\admin\Desktop\tempData\ship_data_need_handle\Boatv1-boat\images'
    xml_dir = img_dir.replace('images','xmls')
    # xml_dir=None
    # rename_file(img_dir,src_label_dir=xml_dir,tarDir=None,startnum=0,label_suffix="xml",length=5,prefix='boatv1-',suffix="",delete_src=True,max_workers=8)
    # time.sleep(4)
 
    #========根据标签或img，选择或者删除无对应的标签或图=====================
    img_dir = rf"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/balloon20261130_pingShan/images/"
    xml_dir =rf"C:\Users\admin\Desktop\tempData\balloon20261127\labels"
    # xml_dir =img_dir.replace('images',"xmls" )   # if 'xmls' in img_dir else "labels"
    xml_dir =img_dir.replace('images',"labels" )   # if 'xmls' in img_dir else "labels"
    
    tardir=img_dir.replace('images','labels')
    # select_imgby_label(img_dir,xml_dir,tardir,is_delete=False)
    # select_labelby_img(img_dir,xml_dir,tardir,suffix="txt",is_delete=True)
    delabel_by_img(img_dir,xml_dir,suffix="xml" if 'xmls' in xml_dir else 'txt',is_delete=False)
    # delimg_by_label(img_dir,xml_dir,suffix="xml" if 'xmls' in xml_dir else 'txt',is_delete=False)

    '''****************根据B文件夹已有的图，删除A文件夹中的图片************'''
    A=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/simulate_trainData/train_background960/'
    B=rf'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/ultralytics-8.4.57-yolo26/runs/predict/D1_v8n_960_SL_300e_SGD_spd_simulate_trainData_960_conf0.3/'

    # delimgA_byimgB(A,B)

    # 把A 中重名的图像，复制一份到B中
    A=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/simulate_trainData/val_background960/'
    B=rf'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/ultralytics-8.4.57-yolo26/runs/predict/D1_v8n_960_SL_300e_SGD_spd_simulate_trainData_960_conf0.3/'
    # select_fromA_byB(A,B)


    dir=r'C:\Users\EDY\Desktop\diandongche\0000\bicycle'
    # repalce_word(dir,'山地自行车','bicycle',is_delete=True)

    '''****************合并图片：每n张图merge为一张图************'''
    folder_path = r"F:\2526\0120\JunJian\train\images"
    output_path = fr"{folder_path}\four"
    # merge_images(folder_path, output_path,num_peroutimg=64,prefix="merge")
    # 删除文件名中包含关键字的图片文件
    dir=fr'/home/gaoping/桌面/2472_target/20260810person'
    key_word=fr'复件'
    # delete_images_contain_keywords(dir,key_word)

    img_path = rf'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/00000/dataset_RGBship20260607/iShip-1V2/val/labels/'
    txt_path = img_path.replace("images","labels",)
    tar = r'/home/gaoping/桌面/temp/'
    cls = ['1',"2","3"]
    # select_imgTxt_by_cls(img_path, txt_path, tar, cls, suffix='.txt', del_src=False)

    #统计YOLO中有多少个类别
    yolo_label=fr'/home/gaoping/桌面/temp_data/fire_batch8910/labels'
    # get_cls_ids_from_yolo(yolo_label)

    #修改yolo标签中的类别
    # {原类别id：目标类别id，原类别id：目标类别id}
    class_map={1:0,2:1}
    # class_map={1:0,2:0,3:0}
    # replace_cls_in_yolo_map(yolo_label,class_map)
    # get_cls_ids_from_yolo(yolo_label)

    #检查yolo标签
    dir=fr'/home/gaoping/桌面/2681火烟/fire/devkit-yanwu-fire/labels/'
    num_classes=1
    # check_cls_out_of_range(dir,num_classes)

    #负样本场景下，创建空的YOLO标签
    img_dir=fr"/home/gaoping/下载/negative_sample/images/"
    # create_empty_yolo_labels(img_dir)

if __name__=='__main__':
    main()


