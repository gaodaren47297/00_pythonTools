import os
import random
from shutil import copyfile
import xml.dom.minidom as minidom
import json

class VOC2COCO(object):
    def __init__(self, xml_list, image_list, labels, ratio = 0.85, random_seed = 666):
        assert len(xml_list) == len(image_list), "xml not equal image"
        
        random.seed(random_seed)
        
        self.id = 0
        self.image_id = 0
        self.labels = labels
        
        index_list = []
        for xml_name in xml_list:
            index_list.append(xml_name.split('.')[0])
        random.shuffle(index_list)
        
        self.train_index, self.val_index = index_list[ : int(len(index_list) * ratio)], index_list[int(len(index_list) * ratio) : ]
        
        self.categories = []
        for index, label in enumerate(labels.keys(), 1):
            self.categories.append(
                {
                    'supercategory': label,
                    'id': index,
                    'name': label
                }
            )
        
    def _divide(self):
        ''' 将训练集与测试集分开 '''
        if not os.path.exists('./train/'):
            os.mkdir('./train')
        if not os.path.exists('./val'):
            os.mkdir('./val')
            
        for train in self.train_index:
            copyfile('./JPEGImages/{}.jpg'.format(train), './train/{}.jpg'.format(train))
            print(train)
        for valid in self.val_index:
            copyfile('./JPEGImages/{}.jpg'.format(valid), './val/{}.jpg'.format(valid))
            
    def _main(self, index_list):
        print(len(index_list))
        json_file = {
            'images' : [],
            'annotations' : [],
            'categories' : self.categories
        }
        for index in index_list:
            try:
                xml_file = minidom.parse('./Annotations/{}.xml'.format(index)) ##
                xml = xml_parser(xml_file)
            
                image = {
                    'file_name' : '{}.jpg'.format(index),
                    'height' : xml['size']['height'],
                    'width' : xml['size']['width'],
                    'id' : self.image_id
                }
                json_file['images'].append(image)

                for obj in xml['object']:
                    annotation = {
                        'id' : self.id,
                        'image_id' : self.image_id,
                        'category_id' : self.labels[obj['name']],
                        'area' : obj['bndbox']['w'] * obj['bndbox']['h'],
                        'bbox' : [obj['bndbox']['xmin'], obj['bndbox']['ymin'], 
                                obj['bndbox']['w'], obj['bndbox']['h']],
                        'iscrowd' : 0
                    }
                    json_file['annotations'].append(annotation)

                    self.id += 1

                self.image_id += 1
            except:
                print("读取{}文件失败！".format(index))
                pass
            
        return json_file
    
    def main(self):
        #self._divide()
        train_json_file = self._main(self.train_index)
        with open('./train.json', 'w') as f:
            json.dump(train_json_file, f, indent=2)
            
        print("----------------train已生成----------------")
        val_json_file = self._main(self.val_index)
        with open('./val.json', 'w') as f:
            json.dump(val_json_file, f, indent=2)
        print("----------------val已生成----------------")
    

def xml_parser(xml_file):
    root = xml_file.documentElement

    size = root.getElementsByTagName('size')[0]
    width = size.getElementsByTagName('width')[0].firstChild.data
    height = size.getElementsByTagName('height')[0].firstChild.data
    depth = size.getElementsByTagName('depth')[0].firstChild.data

    objects = root.getElementsByTagName('object')
    ret_objects = []
    for obj in objects:
        name = obj.getElementsByTagName('name')[0].firstChild.data
        bndbox = obj.getElementsByTagName('bndbox')[0]
        xmin = bndbox.getElementsByTagName('xmin')[0].firstChild.data
        ymin = bndbox.getElementsByTagName('ymin')[0].firstChild.data
        xmax = bndbox.getElementsByTagName('xmax')[0].firstChild.data
        ymax = bndbox.getElementsByTagName('ymax')[0].firstChild.data
        obj = {
            'name' : name,
            'bndbox' : {
                'xmin' : int(xmin.split('.')[0]),
                'ymin' : int(ymin.split('.')[0]),
                'w' : int(xmax.split('.')[0]) - int(xmin.split('.')[0]),
                'h' : int(ymax.split('.')[0]) - int(ymin.split('.')[0])
            }
        }
        ret_objects.append(obj)

    annotation = {
        'size' : {
            'width' : width,
            'height' : height,
            'depth' : depth
        },
        'object' : ret_objects
    }

    return annotation

xml_path = 'Annotations/'
jpg_path = 'JPEGImages/'
xml_list = os.listdir(xml_path)
jpg_list = os.listdir(jpg_path)

labels = {
    'person' : 1,
}

coco = VOC2COCO(xml_list, jpg_list, labels, ratio = 1.0, random_seed = 666)

coco.main()
