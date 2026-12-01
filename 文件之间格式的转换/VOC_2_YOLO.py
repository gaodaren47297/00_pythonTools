import json
import shutil
import xml.etree.ElementTree as ET
import os
import random
import numpy as np
from tqdm import  tqdm


# import matplotlib as mpl
# mpl.use("TkAgg")

# 读取json文件，把value转为list
def jsonTolist(path: str):
    classes = []
    with open(path, 'r', encoding='utf-8') as r:
        data = json.load(r)  # 加载json文件，得到字典格式的文件
        for i in data.items():
            classes += i[1]
    return classes


# 根据xml文件，统计标签的类别名称
def get_clsname_by_xml(xmlpath, savePath='./Dataclasses.txt'):
    xml_lists = [x for x in os.listdir(xmlpath) if x.endswith('.xml')]
    classes = []
    temp = ''
    for xml in xml_lists:
        xmlfilepath = os.path.join(xmlpath, xml)
        # 解析xml文件
        # print(xmlfilepath)
        try:
            tree = ET.parse(xmlfilepath, parser=ET.XMLParser(encoding='utf-8'))  # 将编码格式指定为utf-8
        except FileNotFoundError as e:
            print( xmlfilepath,e,)
        # tree = ET.parse(in_file)
        root = tree.getroot()

        # 遍历所有object
        for obj in root.iter('object'):
            # difficult = obj.find('difficult').text
            cls = obj.find('name').text

            if cls =='floater':
                print(xmlfilepath)
            if cls not in classes:
                classes.append(cls)

            if cls=="*":
                print(xmlfilepath)
    with open(savePath, 'w') as w:
        classes = [i + '\n' for i in classes]
        w.writelines(classes)
        print(f'类别数量为：{len(classes)}。\n分别是：{[i.strip() for i in classes]}\n相关信息已存储至{savePath}')


# 清除文件夹下的隐藏文件
def clear_hidden_files(path):
    dir_list = os.listdir(path)
    for i in dir_list:
        abspath = os.path.join(os.path.abspath(path), i)
        if os.path.isfile(abspath):
            if i.startswith("._"):
                os.remove(abspath)
        else:
            clear_hidden_files(abspath)


# 转换坐标
def convert(size, box):
    # dw = 1. / size[0]
    # dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = x / size[0]
    w = w / size[0]
    y = y / size[1]
    h = h / size[1]

    #边界判断
    x=min(max(0, x),1)  #[0,1]
    y=min(max(0, y),1)
    w = min(max(w, -w),1)  #[0,1]
    h = min(max(h, -h),1)
    return (x, y, w, h)


# 解析xml文件,写入txt的标签
def convert_annotation(xmlPath, textPath, classes,tarimg,is_emptyFile=False):
    if os.path.exists(textPath):
        os.remove(textPath)
    # if 'desktop.xml'== os.path.basename(xmlPath):
    #     print(textPath)
    #     pass

    tree = ET.parse(xmlPath, parser=ET.XMLParser(encoding='utf-8'))  # 将编码格式指定为utf-8
    # tree = ET.parse(in_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    # 如果xml中没有标注任何box对象标签，则建一个对应的空txt文件
    if root.find('object') is None:
        with open(textPath, mode='a') as outfile:
            outfile.write('')


    # 解析每个box信息，追加写入到标签
    for obj in root.iter('object'):
        difficult = False
        if obj.find('difficult') is not None:
            difficult = obj.find('difficult').text

        #difficult=1，不再解析
        if  int(difficult) == 1:
            continue

        cls = obj.find('name').text
        #针对droneVitecel数据:把所有不同车类别统一为car
        if cls in ['car', 'feright_car', 'truck', 'bus', 'van','truvk', '*', 'feright']:
            cls='car'

        #如果xml的类别不在指定的类别,不解析
        # if cls not in classes :
        #     continue

        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('ymin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymax').text))
        #xyxy to xywh ,归一化
        bb = convert((w, h), b)

        with open(textPath, mode='a') as outfile:
            outfile.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')  # 注意是追加写入
    # 如果xml中不存在目标cls的obj，is_emptyFile=True 创建对应的空txt
    if not os.path.exists(textPath) and is_emptyFile==True :
        with open(textPath, mode='a') as outfile:
            outfile.write('')

    elif not os.path.exists(textPath) and is_emptyFile==False:    # 如果xml中不存在目标cls的obj，删除前面写入的img
        os.remove(tarimg)
        return False

# 划分训练集+验证集：解析xml标签，转成txt，并进行train、val数据集划分，当xml中未标注obj标签时 创建对应的空txt文件；xml中的obj不包含指定cls任意一个时，根据is_emptyFile是否创建空文件
def splite_convrt_xml(srcimgDir,srclableDir,tarDir,classes, train_rate=0.8,test_rate=None,dirsuffix=None,is_emptyFile=False):
    #建立文件存放的文件夹
    test_rate=None if test_rate==0.0 else test_rate
    yolodatas_dir = os.path.join(tarDir, "transeData")
    if not os.path.isdir(yolodatas_dir):
        os.mkdir(yolodatas_dir)
    clear_hidden_files(yolodatas_dir)

    images_dir = os.path.join(yolodatas_dir, "images/")  # 建img文件夹
    if not os.path.isdir(images_dir):
        os.mkdir(images_dir)
    clear_hidden_files(images_dir)    #清除隐藏文件
    images_train_dir = os.path.join(images_dir, f"train2017{dirsuffix}/")  # 建img的train、val
    if not os.path.isdir(images_train_dir):
        os.mkdir(images_train_dir)
    clear_hidden_files(images_train_dir)
    images_val_dir = os.path.join(images_dir, f"val2017{dirsuffix}/")
    if not os.path.isdir(images_val_dir):
        os.mkdir(images_val_dir)
    clear_hidden_files(images_val_dir)


    labels_dir = os.path.join(yolodatas_dir, "labels/")  # 建标签label文件夹
    if not os.path.isdir(labels_dir):
        os.mkdir(labels_dir)
    clear_hidden_files(labels_dir)
    labels_train_dir = os.path.join(labels_dir, f"train2017{dirsuffix}/")  # 建label的train、val
    if not os.path.isdir(labels_train_dir):
        os.mkdir(labels_train_dir)
    clear_hidden_files(labels_train_dir)
    labels_val_dir = os.path.join(labels_dir, f"val2017{dirsuffix}/")
    if not os.path.isdir(labels_val_dir):
        os.mkdir(labels_val_dir)
    clear_hidden_files(labels_val_dir)    #清除隐藏文件

    if test_rate is not None:
        images_test_dir = os.path.join(images_dir, f"test2017{dirsuffix}/")
        if not os.path.isdir(images_test_dir):
            os.mkdir(images_test_dir)
        clear_hidden_files(images_test_dir)
        labels_test_dir = os.path.join(labels_dir, f"test2017{dirsuffix}/")
        if not os.path.isdir(labels_test_dir):
            os.mkdir(labels_test_dir)
        clear_hidden_files(labels_val_dir)  # 清除隐藏文件

        img_testtxt = os.path.join(yolodatas_dir, "test.txt")   # 在一个txt文件中写入测试集的imgpath路径信息
        if os.path.exists(img_testtxt):
            os.remove(img_testtxt)
        with open(img_testtxt, 'w') as w:
            w.write('')

    img_traintxt = os.path.join(yolodatas_dir, "train.txt")        # 在一个txt文件中写入img的path路径信息

    clsfile=''
    for i in classes:
        clsfile+=i+"\n"

    if os.path.exists(img_traintxt):
        os.remove(img_traintxt)
    with open(img_traintxt, 'w') as w:
        w.write('')

    img_valtxt = os.path.join(yolodatas_dir, "val.txt")
    if os.path.exists(img_valtxt):
        os.remove(img_valtxt)
    with open(img_valtxt, 'w') as w:
        w.write('')


    # 传进来的path不是直接的label或img的，
    srcLabels = os.listdir(srclableDir)  #list of srclabels
    for i in srcLabels:
        path = os.path.join(srclableDir, i)
        if os.path.isdir(path) and np.any(True for x in ["label",'labels',"xml"] if x in i.lower()):
            srclableDir = path
        elif os.path.isdir(path) and np.any(True for x in ["image",'img'] if x in i.lower()):
            srcimgDir = path

    # 读取img的列表随机打乱，并根据rate划分train、val
    imglists =[i for i in os.listdir(srcimgDir) if i.lower().endswith(('png','jpg','jpeg'))]
    random.shuffle(imglists)
    random.shuffle(imglists)
    trainimglists0 = imglists[:int(len(imglists) * train_rate)]
    test_rt=0 if test_rate is None else test_rate
    valimglists0 = imglists[int(len(imglists) * train_rate):int(len(imglists) * (1-test_rt))]
    testimglists0 = imglists[int(len(imglists) * (1-test_rt)):]

    valnum = 0      #计数train、val,test的数量
    trainlnum = 0
    testnum=0
    # get trainDataset
    with open(img_traintxt, 'a') as a:
        with open(os.path.join(labels_train_dir,'classes.txt'),'w') as cw:
            cw.write(clsfile)
        trainimglists=tqdm(trainimglists0)
        for imgname in trainimglists:
            # 把属于train的img复制到对应文件，并把img的相对路径写入到traintext
            train_srcimg = os.path.join(srcimgDir, imgname)
            train_tarimg = os.path.join(images_train_dir, imgname)
            shutil.copyfile(train_srcimg, train_tarimg)
            a.write("./images/train2017/" + imgname + '\n')

            # 解析img对应的xml文件，并把txt标签存储到指定位置
            name = os.path.splitext(imgname)[0]
            train_srclabel = os.path.join(srclableDir, name + '.xml')
            train_tarlabel = os.path.join(labels_train_dir, name + ".txt")
            res=convert_annotation(train_srclabel, train_tarlabel, classes,train_tarimg,is_emptyFile=is_emptyFile)  # convert label from xml to txt，xml有obj且不包含指定的类，返回false
            if res!=False:
                trainlnum += 1
            trainimglists.set_description('训练数据集处理进度：')


    # get valDataset：流程同上
    with open(img_valtxt, 'a') as a:
        with open(os.path.join(labels_val_dir,'classes.txt'),'w') as cw:
            cw.write(clsfile)

        valimglists = tqdm(valimglists0)
        for valimg in valimglists:
            # 把属于val的img复制到对应文件，并把img的相对路径写入到valtext
            val_srcimg = os.path.join(srcimgDir, valimg)
            valtarimg = os.path.join(images_val_dir, valimg)
            shutil.copyfile(val_srcimg, valtarimg)
            a.write("./images/val2017/" + valimg + '\n')

            # vallabel
            vnameWithoutExtention = os.path.splitext(valimg)[0]
            val_srclabel = os.path.join(srclableDir, vnameWithoutExtention + '.xml')
            val_tarlabel = os.path.join(labels_val_dir, vnameWithoutExtention + ".txt")
            res=convert_annotation(val_srclabel, val_tarlabel, classes,valtarimg,is_emptyFile=is_emptyFile)  # convert label from xml to txt
            if res!=False:
                valnum += 1
            valimglists.set_description('验证数据集处理进度：')

    # get testDataset：流程同上
    if len(testimglists0)>0:
        with open(img_testtxt, 'a') as a:
            with open(os.path.join(labels_test_dir, 'classes.txt'), 'w') as cw:
                cw.write(clsfile)

            testimglists=tqdm(testimglists0)
            for imgname in testimglists:
                # 把属于test的img复制到对应文件，并把img的相对路径写入到traintext
                test_srcimg = os.path.join(srcimgDir, imgname)
                test_tarimg = os.path.join(images_test_dir, imgname)
                shutil.copyfile(test_srcimg, test_tarimg)
                a.write("./images/test2017/" + imgname + '\n')

                # 解析img对应的xml文件，并把txt标签存储到指定位置
                name = os.path.splitext(imgname)[0]
                test_srclabel = os.path.join(srclableDir, name + '.xml')
                test_tarlabel = os.path.join(labels_test_dir, name + ".txt")
                res=convert_annotation(test_srclabel, test_tarlabel, classes,test_tarimg,is_emptyFile=is_emptyFile)  # convert label from xml to txt
                if res!=False:
                    testnum += 1
                testimglists.set_description('测试数据集处理进度：')

    if test_rate:
        print(
            f'数据划分完毕:\n\t\t训练集有{trainlnum},占比约{round(trainlnum / (trainlnum + valnum+testnum), 4) * 100}%;'
            f'\n\t\t验证集有{valnum},占比约{round(valnum / (trainlnum + valnum+testnum) * 100, 2)}%;'
            f'\n\t\t测试集有{testnum},占比约{round(testnum / (trainlnum + valnum+testnum) * 100, 2)}%')
        return

    print(
        f'数据划分完毕:\n\t\t训练集有{trainlnum},占比约{round(trainlnum / (trainlnum + valnum+0.000001), 4) * 100}%;\n\t\t验证集有{valnum},占比约{round(valnum / (trainlnum + valnum+0.000001)*100, 2) }%')


# 根据xml，将包含指定类别的img、xml单独copy一份到指定路径
def selectData_byXml(imgsrc, xmlsrc, tarDir, selectedCls: list):
    tarimgDir=os.path.join(tarDir,'img')
    if os.path.exists(tarimgDir):
        os.rmdir(tarimgDir)
    os.mkdir(tarimgDir)

    tarlabelDir=os.path.join(tarDir,'label')
    if os.path.exists(tarlabelDir):
        os.rmdir(tarlabelDir)
    os.mkdir(tarlabelDir)

    list_imgsrc = os.listdir(imgsrc)
    for imgname in list_imgsrc:
        xmlname = os.path.splitext(imgname)[0] + '.xml'
        xmlsrcPath = os.path.join(xmlsrc, xmlname)
        tree = ET.parse(xmlsrcPath, parser=ET.XMLParser(encoding='utf-8'))  # 将编码格式指定为utf-8
        # tree = ET.parse(in_file)
        root = tree.getroot()
        for obj in root.iter('object'):
            difficult = False
            if obj.find('difficult') is not None:
                difficult = obj.find('difficult').text
            cls = obj.find('name').text
            if cls not in selectedCls or int(difficult) == 1:
                continue
            elif cls in selectedCls:
                imgsrcPath = os.path.join(imgsrc, imgname)
                imgtarPath = os.path.join(tarimgDir, imgname)
                xmltarPath = os.path.join(tarlabelDir, xmlname)
                shutil.copyfile(imgsrcPath, imgtarPath)
                shutil.copyfile(xmlsrcPath, xmltarPath)
                break


# 根据txt，将包含指定类别的img、xml单独copy一份到指定路径
def selectData_byTxt(srcimgDir, srctxtDir, tarDir, selectedCls: list, allCls: list):
    tarimgDir=os.path.join(tarDir,'img')
    if os.path.exists(tarimgDir):
        os.rmdir(tarimgDir)
    os.mkdir(tarimgDir)

    tarlabelDir=os.path.join(tarDir,'label')
    if os.path.exists(tarlabelDir):
        os.rmdir(tarlabelDir)
    os.mkdir(tarlabelDir)

    # 获取被选类别在总类别中所对应的索引序号，str格式
    selected_Idex = [str(allCls.index(i)) for i in selectedCls]
    # 根据源图片文件夹获得文件列表
    imgfiles = os.listdir(srcimgDir)

    for imgfile in imgfiles:
        srctxtPath = os.path.join(srctxtDir, os.path.splitext(imgfile)[0] + ".txt")
        with open(srctxtPath) as r:
            lines = r.readlines()
            count = 0
            for line in lines:
                if line.split()[0] in selected_Idex:
                    count += 1
            if len(lines) - count <= 2 and count > 0:  # 如果该txt中的类别数量-符合所选类别数量<=2 且count>0 ,就做挑选
                srcimg= os.path.join(srcimgDir, imgfile)
                tarimgPath = os.path.join(tarimgDir, imgfile)
                tartxtPath = os.path.join(tarlabelDir, os.path.splitext(imgfile)[0] + ".txt")
                shutil.copyfile(srctxtPath, tartxtPath)
                shutil.copyfile(srcimg, tarimgPath)


# 遍历所有txt标签文件，统计每个类别的gt数量
def get_gtNum_from_txt(txtpath, classes, savePath=None):
    txt_lists=[]
    if isinstance(txtpath,list):
        for tpath in txtpath:
            txt_lists += [os.path.join(tpath, x) for x in os.listdir(tpath) if x.endswith('.txt') and "class" not in x]
    else:
        txt_lists = [os.path.join(txtpath, x) for x in os.listdir(txtpath) if x.endswith('.txt') and "class" not in x]

    cls_index = [i for i in range(len(classes))]  # 类别对应的索引
    count = [0 for _ in range(len(classes))]  # 每个类别的数量统计
    for txt in txt_lists:  # 遍历所有txt文件
        with open(txt) as r:
            readlines = r.readlines()
            for line in readlines:  # 遍历txt文件的每行，并统计次数
                if int(line.split(' ')[0].strip()) in cls_index:
                    count[int(line.split(' ')[0])] += 1
    des = ''
    for i in range(len(classes)):
        des += classes[i] + ":" + str(count[i]) + "\n"

    print(f'每个类型的数量为:\n{des}')
    if savePath:
        with open(savePath, 'w') as w:
            w.write(des)

# 遍历所有xml标签文件，统计每个类别的gt数量
def get_gtNum_fromXml(xmlDir, classes: list, savePath=None):
    xmlfiles = [i for i in os.listdir(xmlDir) if i.endswith('.xml')]  # 清除非.xml结尾的文件
    clscount = np.zeros(len(classes),dtype=np.int32)
    for xmlfile in xmlfiles:
        tree = ET.parse(os.path.join(xmlDir, xmlfile), ET.XMLParser(encoding='utf-8'))
        root = tree.getroot()
        num=0
        for obj in root.iter('object'):
            # if obj.findtext("name") in("bullet","bullet_1","bullet_2"):
                # print(xmlfile)
                # shutil.copyfile(os.path.join(xmlDir, xmlfile),
                #                 fr"/home/gaoping/0workspace/01project/CSY2472/project_202510_shooting/ultralytics-8.3.229/runs/detect_withlabel/RGB_train/8_tem_A1_SL_500e/{xmlfile}")


            clscount[classes.index(obj.findtext("name"))] += 1


    # 输出并保存本地
    des = ''
    for i in range(len(classes)):
        des += classes[i] + ":" + str(clscount[i]) + "\n"
    print(f'每个类型的数量为:\n{des}')
    if savePath:
        with open(savePath, 'w') as w:
            w.write(des)


#划分训练集、验证集：把数据集img、txt/xml按照指定比例划分。（不会解析xml，转为txt的格式）
def split_img_label(srcimgDir, srctxtDir, tarDir,rate=0.8):
    trainImgDir=tarDir+"//train//img"
    if os.path.exists(trainImgDir):
        os.rmdir(trainImgDir)
    os.mkdir(trainImgDir)
    trainLabelDir = tarDir + "//train//label"
    if os.path.exists(trainLabelDir):
        os.rmdir(trainLabelDir)
    os.mkdir(trainLabelDir)
    valImgDir = tarDir + "//val//img"
    if os.path.exists(valImgDir):
        os.rmdir(valImgDir)
    os.mkdir(valImgDir)
    valLabelDir = tarDir + "//val//label"
    if os.path.exists(valLabelDir):
        os.rmdir(valLabelDir)
    os.mkdir(valLabelDir)

    imgs=os.listdir(srcimgDir)
    random.shuffle(imgs);random.shuffle(imgs)
    train=0
    val=0
    for img in imgs:
        srcimgPath=os.path.join(srcimgDir,img)
        txtname=os.path.splitext(img)[0]+".txt"
        srclaelPath=os.path.join(srctxtDir,txtname)
        if random.random()<rate:
            tarimgpath=os.path.join(trainImgDir,img)
            tarlabelpath=os.path.join(trainLabelDir,txtname)
            train+=1
        else:
            tarimgpath = os.path.join(valImgDir, img)
            tarlabelpath = os.path.join(valLabelDir, txtname)
            val += 1
        shutil.copyfile(srcimgPath, tarimgpath)
        shutil.copyfile(srclaelPath, tarlabelpath)

    print("train:",round(train/(train+val),3))
    print("val:",round(val/(train+val),3))


# 对比两个文件夹中的文件名，打印出不一样的文件名，忽略后缀名。
def findDiffrience(dir1,dir2):
    lists1=[ os.path.splitext(i)[0]   for i in  os.listdir(dir1)]
    lists2=[ os.path.splitext(i)[0]   for i in  os.listdir(dir2)]

    for i in lists1:
        if i not in lists2:
            print(f"{dir2}中缺少文件=> {i}")
    for i in lists2:
        if i not in lists1:
            print(f"{dir1}中缺少文件=> {i}")

#把xml中某个obj的cls 替换成指定的cls
def replace_cls_xml(srcdir,tardir,srccls:str,tarcls:str,is_delete=False):
    xmlpaths=[os.path.join(srcdir,xml) for xml in os.listdir(srcdir) if xml.lower().endswith('xml')]
    for xmlpath in xmlpaths:
        tree = ET.parse(xmlpath, parser=ET.XMLParser(encoding='utf-8'))
        root=tree.getroot()
        for obj in root.iter('object'):
            #发现srccls时，替换为tarcls
            if obj.find('name').text==srccls:
                obj.find('name').text=tarcls
        tarpath=os.path.join(tardir,os.path.basename(xmlpath))
        tree.write(tarpath)
        if is_delete:
            os.remove(xmlpath)



def main():
    # 训练集、验证集划分，xml转txt

    # classes = ["head",]
    classes = ['fire', 'smoke','person','car']  #  'vehicle','people'
    classes= ['Cargo_Ship', 'Other_Ship','Passenger_Ship','JunJian','buoy','lighthouse']   #2526-IR-ship数据集的类别名称

    src_imgdir=rf"D:\2526IR\datasets_IRshhip\LWIR_meting_Antwerp_ok\val\xmls"
    src_labeldir=rf"/home/gaoping/桌面/temp_data/ship_data_need_handle/123.v1i.voc/xmls/"
    # tar_dir=rf"/home/gaoping/桌面/GP/zzy_yhf/ZZY/data/nanshan/train/xmls"



    # get_clsname_by_xml(src_labeldir,)     #通过xml标签统计类别名称

    # from handle_image import replace_cls_in_xml
    # replace_cls_in_xml(src_labeldir,)    #
    get_clsname_by_xml(src_labeldir)

    # splite_convrt_xml(src_imgdir, src_labeldir, tar_dir, classes,
    #                   train_rate=0,test_rate=0,dirsuffix='_gaiv2merged',is_emptyFile=False)  #val=1-train-test,    is_emptyFile obj不在指定的类时是否创建txt对应的空标签

    # get_gtNum_fromXml(src_labeldir,classes)

    txtpath=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/dataset_RGBship20260607/RGBship_parts20260424/val/labels/'
    # get_gtNum_from_txt(txtpath,classes)


if __name__ == "__main__":
    main()
