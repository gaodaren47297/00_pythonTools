from xml.etree.ElementTree import ElementTree, Element, parse



import os

import shutil


# 格式化
from tqdm import tqdm
from 文件之间格式的转换.VOC2yolo import get_clsname_by_xml

def __indent(elem, level=0):
    i = "\n" + level * "\t"
    if len(elem):

        if not elem.text or not elem.text.strip():
            elem.text = i + "\t"

        if not elem.tail or not elem.tail.strip():
            elem.tail = i

        for elem in elem:

            __indent(elem, level + 1)

            if not elem.tail or not elem.tail.strip():
                elem.tail = i

    else:

        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i

#把B中的obj加入到A
def merge_single(xmlA,xmlB,tarpath):
    # print('fusing', xmlA)
    tree_A = parse(xmlA)
    root_A= tree_A.getroot()  # annotation


    tree_B = parse(xmlB)

    root_B = tree_B.getroot()  # annotation

    objects_B = (root_B.findall('object'))
    for i in range(len(objects_B)):
        root_A.append(objects_B[i])    #把B中的obj 加到A
        __indent(root_A)
    #写入xml
    tree_A.write(tarpath)

#将相同文件名的两个A/Bxml文件中的obj对象合并到一个文件，保存为新的xml
def merge_xmlAB(Adir,Bdir,tardir,is_delete=False):
    Axmls=[xml for xml in os.listdir(Adir) if xml.lower().endswith('xml')]
    Bxmls=[xml for xml in os.listdir(Bdir) if xml.lower().endswith('xml')]
    # xlmfiles=Axmls+Bxmls
    count=0
    # #去重
    # xlmfiles=list(set(xlmfiles))
    #取交集
    xmlfiles=set(Axmls) & set(Bxmls)

    xlmfiles=tqdm(xmlfiles)
    for xml in xlmfiles:
        A=os.path.join(Adir,xml)
        B=os.path.join(Bdir,xml)
        # if os.path.exists(A) and  os.path.exists(B):  #共有的xml进行合并
        tarpath = os.path.join(tardir, xml)
        merge_single(A, B, tarpath)
        count+=1
        if is_delete:
            os.remove(A)
            os.remove(B)

        xlmfiles.set_description('xml文件的obj合并进度：')
    print('完成合并了{} 个xml文件，并对源文件做了【 {} 】操作'.format(count, '删除' if is_delete else '保留'))

#将xml标签中的obj的clsname换为另外clname
def replace_clsname_inXML(xmldir,tardir,srccls,tarcls,is_delete):
    xmlfiles=[i for i in os.listdir(xmldir) if i.lower().endswith('xml')]
    xmlfiles=tqdm(xmlfiles)
    for xml in xmlfiles:
        xmlpath=os.path.join(xmldir,xml)
        savepath=os.path.join(tardir,xml)
        tree=parse(xmlpath)
        root=tree.getroot()
        for obj in root.findall('object'):
            if obj.find('name').text==srccls:
                obj.find('name').text=tarcls
        tree.write(savepath)
        if is_delete:
            os.remove(xmlpath)
        xmlfiles.set_description('正在替换xml中的指定obj名：')

#在B中存在的xml/txt文件，替换到A中的同名xml/txt文件
def replece_xmlfile(A,B):
    Bxmls=[x for x in os.listdir(B) if x.lower().endswith(('xml','txt'))]
    Bxmls=tqdm(Bxmls)
    count=0
    for b in Bxmls:
        apath=os.path.join(A,b)
        if os.path.exists(apath):
            bpath=os.path.join(B,b)
            os.remove(apath)
            shutil.copyfile(bpath,apath)
            count += 1

        Bxmls.set_description('正在将B中的文件替换到A中：')

    print(r'完成的替换文件数量为：',count)

def main():
    A=R'E:\02datasets\perMonthData\headE2_202307src\xmls'
    B=R'E:\02datasets\perMonthData\headE2_202304src\Q'

    # get_clsname_by_xml(A)

    # 在B中存在的xml/txt文件，替换到A中的同名xml/txt文件
    # replece_xmlfile(A, B)

    A=r'C:\Users\Administrator\Desktop\jiaren\xmls\val'
    B=r'E:\01project\02project_motorcycle\yolov5_master_motorcycle\inference-demo\result\5K1_05\xmls-mot'
    tar=r'E:\02datasets\person\fall-nofall\xmls'
    # merge_xmlAB(A,B,tar,is_delete=False)

    # replace_clsname_inXML(A,A,'person','dummy',is_delete=False)
    get_clsname_by_xml(A)
if __name__ == '__main__':
    main()

