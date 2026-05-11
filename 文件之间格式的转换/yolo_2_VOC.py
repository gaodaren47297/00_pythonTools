import argparse
import os
import sys
import shutil

import cv2
from lxml import etree, objectify

# 将标签信息写入xml
from tqdm import tqdm

images_nums = 0
category_nums = 0
bbox_nums = 0


def save_anno_to_xml(filename, size, objs, save_path):
    E = objectify.ElementMaker(annotate=False)   #bojs:[[cls,[xyxy]],...]  ,size  img shape ,
    anno_tree = E.annotation(
        E.folder("DATA"),
        E.filename(filename),
        E.source(
            E.database("The VOC Database"),
            E.annotation("PASCAL VOC"),
            E.image("flickr")
        ),
        E.size(
            E.width(size[1]),
            E.height(size[0]),
            E.depth(size[2])
        ),
        E.segmented(0)
    )
    for obj in objs:
        E2 = objectify.ElementMaker(annotate=False)
        anno_tree2 = E2.object(
            E.name(obj[0]),
            E.pose("Unspecified"),
            E.truncated(0),
            E.difficult(0),
            E.bndbox(
                E.xmin(obj[1][0]),
                E.ymin(obj[1][1]),
                E.xmax(obj[1][2]),
                E.ymax(obj[1][3])
            )
        )
        anno_tree.append(anno_tree2)
    anno_path = os.path.join(save_path, filename.rsplit(".",1)[0] + ".xml")
    etree.ElementTree(anno_tree).write(anno_path, pretty_print=True)


def xywhn2xyxy(bbox, size):
    # bbox = list(map(float, bbox))
    # size = list(map(float, size))
    xmin = int((bbox[0] - bbox[2] / 2.) * size[1])
    ymin = int((bbox[1] - bbox[3] / 2.) * size[0])
    xmax = int((bbox[0] + bbox[2] / 2.) * size[1])+1
    ymax = int((bbox[1] + bbox[3] / 2.) * size[0])+1
    #边界判断
    xmin = min(max(0,xmin),size[1])
    ymin = min(max(0,ymin),size[0])
    xmax = min(max(0,xmax),size[1])
    ymax = min(max(0,ymax),size[0])

    box = [xmin, ymin, xmax, ymax]
    return box


def parseXmlFilse(image_path, anno_path, save_path,classes):
    global images_nums, category_nums, bbox_nums
    assert os.path.exists(image_path), "ERROR {} dose not exists".format(image_path)
    assert os.path.exists(anno_path), "ERROR {} dose not exists".format(anno_path)
    newsave_path=save_path
    num=1
    while os.path.exists(newsave_path) and len(os.listdir(newsave_path)) != 0:   #不覆盖已有的文件夹
        newsave_path=save_path+f"_{num}"
        num+=1
    # if os.path.exists(save_path):
    #     shutil.rmtree(save_path)   #递归删除目录
    os.makedirs(newsave_path,exist_ok=True)
    #
    category_set = []
    if len(classes)==0:
        with open(anno_path + '/classes.txt', 'r') as f:
            for i in f.readlines():
                category_set.append(i.strip())
    else:
        category_set=classes
    category_nums = len(category_set)
    category_id = dict((k, v) for k, v in enumerate(classes))

    images = [os.path.join(image_path, i) for i in os.listdir(image_path) if i.lower().endswith(("jpg","png","jpeg","bmp"))  and os.path.isfile(os.path.join(image_path, i)) ]
    files = [os.path.join(anno_path, i) for i in os.listdir(anno_path) if i.lower().endswith('txt') and os.path.isfile(os.path.join(anno_path, i)) ]
    images_index = dict((os.path.splitext(v.split(os.sep)[-1])[0], k) for k, v in enumerate(images))
    images_nums = len(images)
    files=tqdm(files)
    for file in files:
        if os.path.splitext(file)[-1] != '.txt' or 'classes' in file.split(os.sep)[-1]:
            continue
        if file.split(os.sep)[-1][:-4] in images_index:
            index = images_index[file.split(os.sep)[-1][:-4]]
            img = cv2.imread(images[index])
            if img is None:
                print('没有读取到该文件：',images[index])
            shape = img.shape
            filename = images[index].rsplit(os.sep)[-1]  #img name
        else:
            continue
        objects = []
        with open(file, 'r') as fid:
            for i in fid.readlines():
                i = i.strip().split()
                category = int(i[0])
                category_name = category_id[category]
                bbox = xywhn2xyxy((float(i[1]), float(i[2]), float(i[3]), float(i[4])), shape)
                obj = [category_name, bbox]
                objects.append(obj)
        bbox_nums += len(objects)
        save_anno_to_xml(filename, shape, objects, newsave_path)
        files.set_description('正在进行txt转xml格式：')

def main():
    """
       脚本说明：
           本脚本用于将yolo格式的标注文件.txt转换为voc格式的标注文件.xml
       参数说明：
           anno_path:标注文件txt存储路径
           save_path:xml文件输出的文件夹
           image_path:图片路径
           classes： 索引对应的类别
       """
    src_imgdir=rf"C:\Users\13777\Desktop\2472RGB\person_LLVIP_INRIAPerson_ok0408\val\images"
    src_labeldir=src_imgdir.replace("images","labels",)
    tar_dir=src_imgdir.replace("images","xmls",)


    classes =["gai"] # 类别名称       classes = ['vehicle','people']    #  'vehicle','people'
    classes = ['bullet', 'bullet_1','bullet_2','target']
    classes = ['fire', 'smoke',]
    classes = ['lighthouse', ]
    classes = ['Other_Ship', 'Passenger_Ship','Other_Ship','Cargo_Ship','offshore_platforms','buoy','Other_Ship','Fishing_Ship','floater']
    classes= ['person', 'drone','balloon','target']
    #
    # classes = ['bulk carrier','canoe', 'container ship', 'fishing boat', 'liner', 'sailboat', 'warship', ]
    # classes = ['Boat', 'Buoy', 'Person', 'Vessel', 'Warship',  ]
    # classes = ['Boat', 'Unidentified', 'Vessel', 'Warship', 'bulk-ship', 'container-ship' ,"tanker-ship"]
    # classes = ['large-passenger', ]
    # classes = ['0', 'CARGO-ALL', 'buoy', 'container', 'cruise', 'cruise ship' ,"fish-boat","obstacle","Warship"]
    # classes = ['Passenger_ship', 'bulk-ship', 'container-ship', 'military-ship', 'motor-ship', 'offshore-ship' ,"sailing-ship","tanker-ship","unidentified"]
    # classes = ['Unidentified', 'bulk-ship', 'container-ship', 'motor-ship', 'small motor-ship',"tanker-ship"]
    # classes = ['bulk carrier', 'canoe', 'container ship', 'fishing boat', 'liner',"sailboat","warship"]

    parser = argparse.ArgumentParser()
    parser.add_argument('--imagesdir', default=src_imgdir,
                        help='the dir to img')
    parser.add_argument('--txtdir', type=str, default=src_labeldir,
                        help='yolo txt path')
    # parser.add_argument('--classes', type=list, default=["head", ],
    parser.add_argument('--classes', type=list, default=classes,
                        help="the class of each classindex present")
    parser.add_argument('--savedir', type=str, default=tar_dir,
                        help='xml save path')  # ./data/convert/voc

    opt = parser.parse_args()

    parseXmlFilse(opt.imagesdir, opt.txtdir, opt.savedir, opt.classes)
    print("image nums: {}".format(images_nums))
    print("category nums: {}".format(category_nums))
    print("bbox nums: {}".format(bbox_nums))


if __name__ == '__main__':
   main()
