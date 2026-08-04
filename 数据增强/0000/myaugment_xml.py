import cv2
import math
import numpy as np
import os
import xml.etree.ElementTree as ET
import random
import xml.dom.minidom as DOC
from skimage import exposure
from tqdm import  tqdm

# 从xml文件中提取bounding box信息, 格式为[[x_min, y_min, x_max, y_max, name]]

def parse_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objs = root.findall('object')
    coords = list()
    for ix, obj in enumerate(objs):
        name = obj.find('name').text
        box = obj.find('bndbox')
        x_min = int(box[0].text)
        y_min = int(box[1].text)
        x_max = int(box[2].text)
        y_max = int(box[3].text)
        coords.append([x_min, y_min, x_max, y_max, name])
    return coords


# 将bounding box信息写入xml文件中, bouding box格式为[[x_min, y_min, x_max, y_max, name]]
def generate_xml(img_name, coords, img_size, out_root_path,name):
    '''
    输入：
        img_name：图片名称，如a.jpg
        coords:坐标list，格式为[[x_min, y_min, x_max, y_max, name]]，name为概况的标注
        img_size：图像的大小,格式为[h,w,c]
        out_root_path: xml文件输出的根路径
    '''
    doc = DOC.Document()  # 创建DOM文档对象

    annotation = doc.createElement('annotation')
    doc.appendChild(annotation)

    title = doc.createElement('folder')
    title_text = doc.createTextNode('VOC2007')
    title.appendChild(title_text)
    annotation.appendChild(title)

    title = doc.createElement('filename')
    title_text = doc.createTextNode(img_name)
    title.appendChild(title_text)
    annotation.appendChild(title)

    source = doc.createElement('source')
    annotation.appendChild(source)

    title = doc.createElement('database')
    title_text = doc.createTextNode('The VOC2007 Database')
    title.appendChild(title_text)
    source.appendChild(title)

    title = doc.createElement('annotation')
    title_text = doc.createTextNode('PASCAL VOC2007')
    title.appendChild(title_text)
    source.appendChild(title)

    size = doc.createElement('size')
    annotation.appendChild(size)

    title = doc.createElement('width')
    title_text = doc.createTextNode(str(img_size[1]))
    title.appendChild(title_text)
    size.appendChild(title)

    title = doc.createElement('height')
    title_text = doc.createTextNode(str(img_size[0]))
    title.appendChild(title_text)
    size.appendChild(title)

    title = doc.createElement('depth')
    title_text = doc.createTextNode(str(img_size[2]))
    title.appendChild(title_text)
    size.appendChild(title)

    for coord in coords:
        object = doc.createElement('object')
        annotation.appendChild(object)

        title = doc.createElement('name')
        title_text = doc.createTextNode(coord[4])
        title.appendChild(title_text)
        object.appendChild(title)

        pose = doc.createElement('pose')
        pose.appendChild(doc.createTextNode('Unspecified'))
        object.appendChild(pose)
        truncated = doc.createElement('truncated')
        truncated.appendChild(doc.createTextNode('1'))
        object.appendChild(truncated)
        difficult = doc.createElement('difficult')
        difficult.appendChild(doc.createTextNode('0'))
        object.appendChild(difficult)

        bndbox = doc.createElement('bndbox')
        object.appendChild(bndbox)
        title = doc.createElement('xmin')
        title_text = doc.createTextNode(str(int(float(coord[0]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)
        title = doc.createElement('ymin')
        title_text = doc.createTextNode(str(int(float(coord[1]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)
        title = doc.createElement('xmax')
        title_text = doc.createTextNode(str(int(float(coord[2]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)
        title = doc.createElement('ymax')
        title_text = doc.createTextNode(str(int(float(coord[3]))))
        title.appendChild(title_text)
        bndbox.appendChild(title)

    # 将DOM对象doc写入文件
    f = open(os.path.join(out_root_path, name + img_name[:-4] + '.xml'), 'w')
    f.write(doc.toprettyxml(indent=''))
    f.close()

# img的旋转操作
def rotate_image( src, angle, scale=1.):
    w = src.shape[1]
    h = src.shape[0]
    # convet angle into rad
    rangle = np.deg2rad(angle)  # angle in radians
    # calculate new image width and height
    nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)) * scale
    nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale
    # ask OpenCV for the rotation matrix
    rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
    # calculate the move from the old center to the new center combined
    # with the rotation
    rot_move = np.dot(rot_mat, np.array([(nw - w) * 0.5, (nh - h) * 0.5, 0]))
    # the move only affects the translation, so update the translation
    # part of the transform
    rot_mat[0, 2] += rot_move[0]
    rot_mat[1, 2] += rot_move[1]
    # map
    return cv2.warpAffine(
        src, rot_mat, (int(math.ceil(nw)), int(math.ceil(nh))),
        flags=cv2.INTER_LANCZOS4)

# xml的旋转操作
def rotate_xml( src, xmin, ymin, xmax, ymax, angle, scale=1.):
    w = src.shape[1]
    h = src.shape[0]
    rangle = np.deg2rad(angle)  # angle in radians
    nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)) * scale
    nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale
    # 放射变换
    rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
    # calculate the move from the old center to the new center combined
    # with the rotation
    rot_move = np.dot(rot_mat, np.array([(nw - w) * 0.5, (nh - h) * 0.5, 0]))
    # the move only affects the translation, so update the translation
    # part of the transform
    rot_mat[0, 2] += rot_move[0]
    rot_mat[1, 2] += rot_move[1]
    # rot_mat: the final rot matrix
    # get the four center of edges in the initial martix，and convert the coord
    point1 = np.dot(rot_mat, np.array([(xmin + xmax) / 2, ymin, 1]))
    point2 = np.dot(rot_mat, np.array([xmax, (ymin + ymax) / 2, 1]))
    point3 = np.dot(rot_mat, np.array([(xmin + xmax) / 2, ymax, 1]))
    point4 = np.dot(rot_mat, np.array([xmin, (ymin + ymax) / 2, 1]))
    # concat np.array
    concat = np.vstack((point1, point2, point3, point4))
    # change type
    concat = concat.astype(np.int32)
    # print(concat)
    rx, ry, rw, rh = cv2.boundingRect(concat)
    return rx, ry, rw, rh

#旋转
def rotate( imgpath, xmlpath, img_savedir, xml_savedir, angle_list):

    # for angle in random.choices(angle_list, k=1):
    for angle in angle_list:

        img = cv2.imread(imgpath)
        rotated_img = rotate_image(img, angle)

        # 写入图像
        namelist = os.path.basename(imgpath).split('.')
        savename = namelist[0] + "_" + str(angle) + '.'+namelist[1]
        save_imgpath=os.path.join(img_savedir,savename)
        cv2.imwrite(save_imgpath, rotated_img)

        if  xmlpath is None or not os.path.exists(xmlpath):
            continue

        #处理标签
        tree = ET.parse(xmlpath)
        try:
            tree.find('filename').text = savename  # change file name to rot degree name
            tree.find('folder').text = os.path.basename(os.path.dirname(save_imgpath))  # change file name to rot degree name
            tree.find('path').text = save_imgpath
        except:
            pass

        root = tree.getroot()
        for box in root.iter('bndbox'):
            xmin = float(box.find('xmin').text)
            ymin = float(box.find('ymin').text)
            xmax = float(box.find('xmax').text)
            ymax = float(box.find('ymax').text)
            x, y, w, h = rotate_xml(img, xmin, ymin, xmax, ymax, angle)
            # change the coord
            box.find('xmin').text = str(x)
            box.find('ymin').text = str(y)
            box.find('xmax').text = str(x + w)
            box.find('ymax').text = str(y + h)
            box.set('updated', 'yes')

        # if angle in [90, 270], need to swap width and height
        if angle in [90, 270]:
            d = tree.find('size')
            width = int(d.find('width').text)
            height = int(d.find('height').text)
            # swap width and height
            d.find('width').text = str(height)
            d.find('height').text = str(width)


        # write into new xml
        xml_savepath = os.path.join(xml_savedir, namelist[0] + "_" + str(angle) + '.xml')
        tree.write(xml_savepath)

#翻转，第二个参数为1表示水平翻转，0表示垂直翻转，-1表示同时水平和垂直翻转
def flipimg(imgpath,xmlpath,tarimgdir,tarxmldir, type=1):
    filename=os.path.basename(imgpath)
    img=cv2.imread(imgpath)
    flipped_image = cv2.flip(img, type) #

    savepath=os.path.join(tarimgdir,filename.split('.')[0]+'_fliped.'+filename.split('.')[1])
    cv2.imwrite(savepath,flipped_image)
    if xmlpath is None:
        return
    tarxmlpath=os.path.join(tarxmldir,filename.split('.')[0]+'_fliped.xml')
    os.copy(xmlpath,tarxmlpath)






if __name__ == '__main__':
    # 路径修改为自己的
    srcimgDir = r'C:\Users\EDY\Desktop\img'
    srcxmlDir = r'C:\Users\EDY\Desktop\xml'

    tarimgDir = r'C:\Users\EDY\Desktop\tar'  # rm到新文件img路径

    imgpaths=[os.path.join(srcimgDir,p) for p in os.listdir(srcimgDir) if p.endswith(('jpg','png','jpeg'))]
    if srcxmlDir  in ['None',None]:
        xmlpaths = [None for _ in range(len(imgpaths))]
    elif len(imgpaths)==len(os.listdir(srcimgDir)):
        xmlpaths=[os.path.join(srcxmlDir,p.split('.')[0]+'.xml') for p in os.listdir(srcimgDir)]

    newtqdm=tqdm(zip(imgpaths,xmlpaths))
    for img,xml in newtqdm:

        type=random.choices([0,1,-1])
        # print("start rorate!!!")
        angle_list = [  90,270,180,  ]
        # angle_list = [-30,]
        # rotate(img, xml, tarimgDir, tarimgDir, angle_list)

        if random.random() <0.5:
            flipimg(img, xml, tarimgDir, tarimgDir,)
        newtqdm.set_description('rotate processing')
