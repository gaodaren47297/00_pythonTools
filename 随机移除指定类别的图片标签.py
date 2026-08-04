"""
1、对于yolo数据集：指定的删除标签数量或者3次循环遍历整个文件夹进行删除操作，哪个条件优先满足，则停止删除操作。
2、对于xml数据集，指定的删除标签数量相当或者3次循环遍历整个文件夹进行删除操作，哪个条件优先满足，则停止删除操作。
"""
import random
import matplotlib.pyplot as plt
import os
import shutil
import xml.etree.ElementTree as ET

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams['font.family'] = 'SimHei'  # 正常显示中文
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号


# 通过遍历text标签文件，统计所有标签中每个类别的数量
def get_clsnum_from_txt(txtpath, classes, savePath='./Dataclasses.txt'):
    txt_lists = [x for x in os.listdir(txtpath) if x.endswith('.txt')]
    cls_index = [i for i in range(len(classes))]  # 类别对应的索引
    count = [0 for _ in range(len(classes))]  # 每个类别的数量统计
    for txt in txt_lists:  # 遍历所有txt文件
        filepath = os.path.join(txtpath, txt)
        with open(filepath) as r:
            readlines = r.readlines()
            for line in readlines:  # 遍历txt文件的每行，并统计次数
                if int(line.split(' ')[0]) in cls_index:
                    count[int(line.split(' ')[0])] += 1
    des = ''
    for i in range(len(classes)):
        des += classes[i] + ":" + str(count[i]) + "\n"

    print(f'每个类型的数量为:\n{des}')
    with open(savePath, 'w') as w:
        w.write(des)


def get_clsnum_fromXml(xmlDir, classes: list, savePath='./Dataclasses.txt'):
    xmlfiles = [i for i in os.listdir(xmlDir) if i.endswith('.xml')]  # 清除非.xml结尾的文件
    clscount = [0 for _ in range(len(classes))]

    for xmlfile in xmlfiles:
        tree = ET.parse(os.path.join(xmlDir, xmlfile), ET.XMLParser(encoding='utf-8'))
        root = tree.getroot()
        for obj in root.iter('object'):
            clscount[classes.index(obj.findtext("name"))] += 1
    # 输出并保存本地
    des = ''
    for i in range(len(classes)):
        des += classes[i] + ":" + str(clscount[i]) + "\n"
    print(f'每个类型的数量为:\n{des}')
    with open(savePath, 'w') as w:
        w.write(des)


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


# 判断是否path是否存在，不存在则创建文件夹，并删除隐藏文件
def make_dir(path):
    if not os.path.isdir(path):
        os.mkdir(path)
    clear_hidden_files(path)


# 随机移除数据集中的txt标签和img到指定的文件夹，循环3次或达到指定删除文件数，停止循环删除
def random_dropTxt(srcimgDir, srclabelDir, tarimgDir, tarlabelDir, dropcls: list, allcls: list, dropNum: int):
    '''
    源img、label，目标路径img、label，移除的类，移除的数量
    '''

    dropcls_index = [str(allcls.index(i)) for i in dropcls]  # 把要移除的类转为其在所有类中的index,str类型
    # 确保目的文件路径存在
    make_dir(tarimgDir)
    make_dir(tarlabelDir)

    # 获取srclabel文件夹下的文件列表，并过滤掉非txt文件
    txt_files = [file for file in os.listdir(srclabelDir) if file.endswith(".txt")]
    # 计数
    mvNum = 0  # 移除
    deleteNum = 0  # 删除

    recycle = 0
    flag = True
    while flag:
        recycle += 1
        # 遍历每个txt文件
        for txt_file in txt_files:
            if mvNum + deleteNum >= dropNum or recycle > 3:
                flag = False  # 当移除的数据达到给定的阈值，中止循环删除
                break
            # 构建txt文件的路径
            src_txtpath = os.path.join(srclabelDir, txt_file)

            # 按照0.5随机选择文件，
            choice = random.random()
            if choice > 0.5:
                with open(src_txtpath) as r:
                    lines = r.readlines()  # 每个元素结尾都带有"\n"
                    # 针对只有一个标签且符合移除类别，移除txt文件、img；
                if len(lines) == 1 and lines[0].split()[0] in dropcls_index:
                    # 构建img源路径。确保png、jpg的图片都能识别
                    srcimg_jpg = os.path.join(srcimgDir, txt_file[:-4] + '.jpg')
                    srcimg_png = os.path.join(srcimgDir, txt_file[:-4] + '.png')
                    srcimg_path = srcimg_jpg if os.path.exists(srcimg_jpg) else srcimg_png
                    if os.path.exists(srcimg_path):
                        # img、label的目标路径,并把img、label移动到目标路径
                        tarimg_ph = os.path.join(tarimgDir, os.path.split(srcimg_path)[1])
                        tarlabel_ph = os.path.join(tarlabelDir, txt_file)
                        shutil.move(src_txtpath, tarlabel_ph)
                        shutil.move(srcimg_path, tarimg_ph)
                        # if os.path.exists(src_txtpath):
                        #     os.remove(src_txtpath)
                        txt_files.remove(txt_file)  # 当被移除时，从txt_files列表中删除该文件，以防二次大循环时报错找不到
                        mvNum += 1
                # 一个txt中有多个gt时，遍历如果首次找到符合移除的类别，就将其从lines中删除，并重写覆盖源文件。
                elif len(lines) > 1:
                    for line in lines:
                        if line.split()[0] in dropcls_index:
                            lines.remove(line)
                            deleteNum += 1
                            with open(src_txtpath, "w") as w:
                                w.writelines(lines)

    print('删除执行完毕，被删除的总label有：', deleteNum + mvNum, ";其中mvNum为：", mvNum, "，其中deleteNum为：", deleteNum)


# 随机移除数据集中的标签和img到指定的文件夹
def random_dropXml(srcimgDir, srclabelDir, tarimgDir, tarlabelDir, dropcls: list,
                   dropnum: int):
    # 遍历xml文件
    xmlfiles = [i for i in os.listdir(srclabelDir) if i.endswith('.xml')]  # 清除非.xml结尾的文件
    moveNum = 0
    movetotal = 0
    filenum = 0
    flag = True
    recycle = 0
    while flag:
        recycle += 1
        for xmlfile in xmlfiles:
            if moveNum > dropnum or recycle > 3:  # 当移除的数据达到给定的阈值，中止循环删除
                flag = False
                break
            choice = random.random()
            if choice > 0.4:
                srclabel_path = os.path.join(srclabelDir, xmlfile)
                tree = ET.parse(srclabel_path, parser=ET.XMLParser(encoding='utf-8'))  # 将编码格式指定为utf-8
                root = tree.getroot()
                objnum = 0  # 统计一个xml文件中obj个数
                dropobjNum = 0
                for obj in root.iter('object'):
                    objnum += 1
                    if obj.findtext("name") in dropcls:
                        dropobjNum += 1
                # 如果该xml文件中最多只包含了1个obj不属于移除类别,或者都属于移除类别的，对xml和img移除
                if objnum - dropobjNum <= 1 and dropobjNum > 0:
                    # 构建img源路径。确保png、jpg的图片都能识别
                    srcimg_jpg = os.path.join(srcimgDir, xmlfile[:-4] + '.jpg')
                    srcimg_png = os.path.join(srcimgDir, xmlfile[:-4] + '.png')
                    srcimg_path = srcimg_jpg if os.path.exists(srcimg_jpg) else srcimg_png
                    if os.path.exists(srcimg_path):
                        # img、label的目标路径,并把img、label移动到目标路径
                        tarimg_path = os.path.join(tarimgDir, os.path.split(srcimg_path)[1])
                        tarlabel_path = os.path.join(tarlabelDir, xmlfile)
                        shutil.move(srcimg_path, tarimg_path)
                        shutil.move(srclabel_path, tarlabel_path)
                        moveNum += dropobjNum
                        movetotal += objnum
                        filenum += 1
                        xmlfiles.remove(xmlfile)

    print('移除文件数量为：', filenum, ";包含的label总数量为：", movetotal, "其中属于移除类别的label数量为：", moveNum)

def main():
    # 示例用法
    srcimgDir = 'path/to/source/images'
    srclabelDir = 'path/to/source/labels'
    tarimgDir = 'path/to/target/images'
    tarlabelDir = 'path/to/target/labels'
    dropcls = ['class_to_drop1', 'class_to_drop2']  # 要移除的类别列表
    allcls = ['class1', 'class2', 'class_to_drop1', 'class_to_drop2']  # 所有类别列表
    dropNum = 100  # 要移除的标签数量

    # random_dropTxt(srcimgDir, srclabelDir, tarimgDir, tarlabelDir, dropcls, allcls, dropNum)
    # random_dropXml(srcimgDir, srclabelDir, tarimgDir, tarlabelDir, dropcls, dropNum)

    xmlsDir="path/to/xmls"
    classes=["Cargo_ship","Passenger_ship","Other_ship","Warship"]
    get_clsnum_fromXml()

if __name__ == "__main__":
    main()
