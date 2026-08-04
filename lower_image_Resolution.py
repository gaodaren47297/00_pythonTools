import os
import numpy as np
import cv2
import xml.etree.ElementTree as ET


#降低图像分辨率，减小存储空间占用

#解决CV无法读取中文路径的问题
def cv_imread(file_path, flags=cv2.IMREAD_COLOR):
    """
    读取中文路径的图像文件
    :param file_path: 图片文件路径（可包含中文）
    :param flags: 读取图像的模式，默认为彩色模式 cv2.IMREAD_COLOR
    :return: 读取到的图像数据（NumPy 数组），如果读取失败则返回 None
    """
    try:
        # 以二进制方式读取文件，np.uint8 表示每个字节为一个无符号整数（0-255）
        file_bytes = np.fromfile(file_path, dtype=np.uint8)
        # 将字节数据解码成图像
        img = cv2.imdecode(file_bytes, flags)
        return img
    except Exception as e:
        print(f"读取图像 {file_path} 时发生错误: {e}")
        return None

def cv_imwrite(save_path, img, params=None):
    """
    保存图像到中文路径
    :param save_path: 要保存的路径（可包含中文）
    :param img: 要保存的图像数据（NumPy 数组）
    :param params: 编码参数，例如 [cv2.IMWRITE_JPEG_QUALITY, 95] 表示JPEG质量为95
    :return: bool, 是否保存成功
    """
    if params is None:
        params = []
    try:
        # 从文件扩展名确定编码格式
        ext = save_path.split('.')[-1]
        # 将图像编码为指定格式的字节流
        # cv2.imencode 返回一个元组 (retval, buf)，其中 buf 是编码后的字节数组
        success, encoded_data = cv2.imencode(f'.{ext}', img, params)
        if success:
            # 将编码后的字节数据写入文件
            encoded_data.tofile(save_path)
            return True
        else:
            print("图像编码失败。")
            return False
    except Exception as e:
        print(f"保存图像到 {save_path} 时发生错误: {e}")
        return False
def lower_resolution(imgdir,imgsave,labeldir=None,labelsave=None,save_cls=None,minbox_edge=3,minshape=None,maxshape=None,is_copy_small=False,is_delete=False,prefix=''):
    imgpaths=[]  #存储img的路径
    labelpaths=[]
    COUNT=0
    copy_count=0

    os.makedirs(imgsave,exist_ok=True)
    if labeldir != None and labeldir !='' and labeldir != ' ':
        os.makedirs(labelsave,exist_ok=True)

    if os.path.isfile(imgdir) and imgdir.lower().endswith(('jpg', 'png', 'jpeg')):
        imgpaths = [imgdir]
    elif os.path.isdir(imgdir):
        imgpaths=[os.path.join(imgdir,p) for p in os.listdir(imgdir) if p.lower().endswith(('jpg','png','jpeg'))]
    else:
        print('输入的图路径有误！')
    #获得对应标签，如果传标签，补充img同等数量的None
    if labeldir is not None and labeldir != '' and labeldir !=' ':
        for p in imgpaths:
            name=os.path.basename(p).rsplit('.',1)[0]
            if os.path.exists(os.path.join(labeldir,name+'.txt')):
                labelpaths.append(os.path.join(labeldir,name+'.txt'))
            elif os.path.exists(os.path.join(labeldir,name+'.xml')):
                labelpaths.append(os.path.join(labeldir, name + '.xml'))
            else:
                imgpaths.remove(p)    #图片找不到对应标签时删除列表中的图。

    else:
        labelpaths=[None]*len(imgpaths)

    from tqdm import tqdm
    imgpaths=tqdm(imgpaths)
    scale=0

    for imgpath,labelpath in zip(imgpaths,labelpaths):
        # img = cv2.imread(imgpath)
        img = cv_imread(imgpath)
        try:
            # img=cv2.imread(imgpath)
            img=cv_imread(imgpath)
        except:
            print('corrupt img', imgpath)
        if img is None:
            print(F'图片{imgpath}读取失败！')
            continue
        # print('imgshape:',img.shape[:2])
        imgname=os.path.basename(imgpath)
        h,w=img.shape[:2]

        is_scaled=0

        #***********大图缩小，小图放大，统一到相同尺寸
        imgsavepath = os.path.join(imgsave, prefix + imgname)

        if minshape is not None:
            scale = minshape / min(h, w)
        elif maxshape is not None:
            scale = maxshape / max(h, w)
        else:
            raise Exception('选择一个目标边长：短边或者长边')

        nh, nw = int(h * scale), int(w * scale)
        nimg = cv2.resize(img, (nw, nh))
        # cv2.imwrite(imgsavepath, nimg)
        cv_imwrite(imgsavepath, nimg)
        COUNT += 1
        is_scaled += 1

        # ************只对大图做缩小操作***********
        # if h > maxshape or w > maxshape:
        #     scale = maxshape / max(h, w)
        #     nh, nw = int(h * scale), int(w * scale)
        #     nimg = cv2.resize(img, (nw, nh))
        #     cv2.imwrite(imgsavepath, nimg)
        #     COUNT += 1
        #     is_scaled+=1
        # elif h <= maxshape and w <= maxshape and is_copy_small:  # hw都小于shape，直接复制或者不做处理
        #     scale = 1
        #     cv2.imwrite(imgsavepath, img)
        #     copy_count += 1
        # else:
        #     continue
        # if is_delete:
        #     os.remove(imgpath)


        #处理标签************
        box_num_perfile=0   #每个标签文件的有效尺寸box数量
        if labelpath is None:
            print('标签文件不存在：',os.path.basename(imgpath))
            continue
        elif labelpath.endswith('xml'):

            labelsavepath = os.path.join(labelsave, prefix + os.path.basename(labelpath))
            tree=ET.parse(labelpath)
            root=tree.getroot()
            root.find('filename').text='small'+imgname
            # root.find('path').text=imgsave
            for wh in root.iter('size'):  #
                wh.find('width').text = str(nw)
                wh.find('height').text = str(nh)
            for object in root.findall('object'):

                if save_cls!=None and object.find('name').text not in save_cls:   #box的类别不属于保存的类时，忽略
                    root.remove( object)
                    continue
                else:
                    box=object.find('bndbox')
                    newxmin=int(float(box.find('xmin').text)*scale)
                    newymin=int(float(box.find('ymin').text)*scale)
                    newxmax=int(float(box.find('xmax').text)*scale)
                    newymax=int(float(box.find('ymax').text)*scale)

                    # 忽略短边像素小于3以下的box
                    if newxmax-newxmin < minbox_edge or newymax-newymin < minbox_edge:
                        root.remove(object)
                        continue

                    box.find('xmin').text=str(newxmin)
                    box.find('ymin').text=str(newymin)
                    box.find('xmax').text=str(newxmax)
                    box.find('ymax').text=str(newymax)
                    box_num_perfile+=1

            ##保存xml标签
            if box_num_perfile>0:
                tree.write(labelsavepath)
            else:
                print()
                if is_scaled>=1:
                    print('标签文件缩放后不存在满足需求的box：', os.path.basename(imgpath))
                    os.remove(imgsavepath)   #删除未保存标签的对应的图
                    COUNT-=1

        elif labelpath.endswith('txt'):
            labelsavepath = os.path.join(labelsave, prefix + os.path.basename(labelpath))
            with open(labelpath, 'r') as rstring:
                boxes = rstring.readlines()
                nboxes=[]  #存储修改后的box
                if len(boxes)>0:
                    for box in boxes:
                        box=box.strip().split(' ')
                        if box[0] not in save_cls or int(box[0]) not in save_cls:
                            boxes.remove(box)
                            continue

                        xmin=(float(box[1])-float(box[3])*0.5)*w*scale
                        ymin=(float(box[2])-float(box[4])*0.5)*h*scale
                        xmax=(float(box[1])+float(box[3])*0.5)*w*scale
                        ymax=(float(box[2])+float(box[4])*0.5)*h*scale

                        # 忽略短边像素小于3以下的box
                        if newxmax - newxmin < minbox_edge or newymax - newymin < minbox_edge:
                            boxes.remove(box)
                            continue

                        box_num_perfile+=1
                        nboxes.append(box[0]+' '+str((xmin+xmax)*0.5/nw)+' '+str((ymin+ymax)*0.5/nh)+' '+str((xmax-xmin)/nw)+' '
                                      +str((ymax-ymin)/nh)+'\n')
                #保存TXT标签
                if box_num_perfile>0:
                    with open(labelsavepath,'w') as wstring:
                        wstring.writelines(nboxes)
                else:
                    if is_scaled>=1:
                        os.remove(imgsavepath)
                        COUNT-=1

        #删除源图
        if is_delete:
            os.remove(labelpath)
    print(F'完成了{COUNT}张图分辨率的缩小')
    print(F'完成了{copy_count}张图的直接复制')

def main():
    '''
    大图缩小，小图放大，统一为同一个尺寸。
    只对大图做缩小操作：更改注释部分

    分辨率由用户指定：
      edge_mode="long"  -> 按长边缩放到 target_size
      edge_mode="short" -> 按短边缩放到 target_size
    '''
    imgs_path = fr"/home/gp/0workspace/01project/CSY2472/project_person_target_balloon/ultralytics-8.4.57-yolo26/runs/detect/T0_person20260720_ok_640_conf0.4/"
    xmls_path = None
    imgsave = fr"/home/gp/0workspace/01project/CSY2472/project_person_target_balloon/ultralytics-8.4.57-yolo26/runs/detect/T0_person20260720_ok_640_conf0.4_lower_resolution"
    xmlsave = None

    # ===== 用户指定分辨率 =====
    edge_mode = "long"   # "long"=按长边；"short"=按短边
    target_size = 640    # 目标边长（像素）
    save_cls = ['person', 'vehicle', 'car']   # 只保留指定的类别；None 表示不过滤类别
    minbox_edge = 3                 # 保留的 box 最短边尺寸

    # ========================

    edge_mode = str(edge_mode).strip().lower()
    if edge_mode not in ("long", "short"):
        raise ValueError('edge_mode 只能是 "long" 或 "short"')
    if not isinstance(target_size, (int, float)) or target_size <= 0:
        raise ValueError('target_size 必须是大于 0 的数字')

    minshape = int(target_size) if edge_mode == "short" else None
    maxshape = int(target_size) if edge_mode == "long" else None

  
    lower_resolution(
        imgs_path, imgsave, xmls_path, xmlsave,
        save_cls=save_cls, minbox_edge=minbox_edge,
        minshape=minshape, maxshape=maxshape,
        is_copy_small=True, is_delete=False
    )


if __name__=='__main__':
    main()