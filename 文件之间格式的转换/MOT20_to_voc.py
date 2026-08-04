import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from collections import defaultdict

def parse_det_txt(det_path):
    """
    解析 MOT20 的 det.txt 文件
    
    参数:
        det_path: det.txt 文件路径
        
    返回:
        frames_dict: 以帧号为 key 的字典，value 为该帧的所有检测框信息
    """
    frames_dict = defaultdict(list)
    
    with open(det_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # 解析每一行数据
            parts = list(map(int, line.split(',')))
            
            frame_id = parts[0]           # 帧号
            x_min = parts[2]              # 左上角横坐标
            y_min = parts[3]              # 左上角纵坐标
            width = parts[4]              # 宽度
            height = parts[5]             # 高度
            
            # 存储检测框信息
            bbox = {
                'x_min': x_min,
                'y_min': y_min,
                'width': width,
                'height': height,
                'x_max': x_min + width,
                'y_max': y_min + height
            }
            
            frames_dict[frame_id].append(bbox)
    
    return frames_dict


def create_voc_annotation(frame_id, bboxes, img_width, img_height, output_dir):
    """
    创建单个帧的 VOC 格式 XML 文件
    
    参数:
        frame_id: 帧号
        bboxes: 该帧的所有检测框列表
        img_width: 图像宽度
        img_height: 图像高度
        output_dir: XML 文件输出目录
    """
    # 创建根元素
    root = ET.Element("annotation")
    
    # 添加文件夹元素（可选）
    folder = ET.SubElement(root, "folder")
    folder.text = "MOT20"
    
    # 添加文件名元素
    filename = ET.SubElement(root, "filename")
    filename.text = f"{frame_id:06d}.jpg"  # MOT20 通常使用 6 位数字命名
    
    # 添加来源元素（可选）
    source = ET.SubElement(root, "source")
    database = ET.SubElement(source, "database")
    database.text = "MOT20"
    
    # 添加尺寸信息
    size = ET.SubElement(root, "size")
    width = ET.SubElement(size, "width")
    width.text = str(img_width)
    height = ET.SubElement(size, "height")
    height.text = str(img_height)
    depth = ET.SubElement(size, "depth")
    depth.text = "3"  # RGB 三通道
    
    # 添加分割信息（可选）
    segmented = ET.SubElement(root, "segmented")
    segmented.text = "0"
    
    # 为每个检测框创建 object 元素
    for idx, bbox in enumerate(bboxes):
        obj = ET.SubElement(root, "object")
        
        name = ET.SubElement(obj, "name")
        name.text = "person"  # MOT20 数据集都是行人
        
        pose = ET.SubElement(obj, "pose")
        pose.text = "Unspecified"
        
        truncated = ET.SubElement(obj, "truncated")
        truncated.text = "0"
        
        difficult = ET.SubElement(obj, "difficult")
        difficult.text = "0"
        
        # 添加边界框坐标
        bndbox = ET.SubElement(obj, "bndbox")
        
        xmin = ET.SubElement(bndbox, "xmin")
        xmin.text = str(bbox['x_min'])
        
        ymin = ET.SubElement(bndbox, "ymin")
        ymin.text = str(bbox['y_min'])
        
        xmax = ET.SubElement(bndbox, "xmax")
        xmax.text = str(bbox['x_max'])
        
        ymax = ET.SubElement(bndbox, "ymax")
        ymax.text = str(bbox['y_max'])
    
    # 格式化 XML 并保存
    xml_str = ET.tostring(root, encoding='utf-8')
    pretty_xml = minidom.parseString(xml_str).toprettyxml(indent="    ", encoding='utf-8')
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存 XML 文件
    output_path = os.path.join(output_dir, f"{frame_id:06d}.xml")
    with open(output_path, 'wb') as f:
        f.write(pretty_xml)
    
    print(f"已生成：{output_path}")


def convert_mot20_to_voc(det_path, img1_dir, output_dir, img_width=1920, img_height=1080):
    """
    将 MOT20 的 det.txt 转换为 VOC 格式
    
    参数:
        det_path: det.txt 文件路径
        img1_dir: 图像目录（用于获取实际图像尺寸，可选）
        output_dir: VOC XML 输出目录
        img_width: 图像宽度（默认值，如果无法从图像获取）
        img_height: 图像高度（默认值，如果无法从图像获取）
    """
    print("开始解析 det.txt...")
    frames_dict = parse_det_txt(det_path)
    
    print(f"共解析 {len(frames_dict)} 帧数据")
    
    # 尝试从第一张图像获取实际尺寸
    try:
        from PIL import Image
        img_files = sorted([f for f in os.listdir(img1_dir) if f.endswith(('.jpg', '.png'))])
        if img_files:
            first_img_path = os.path.join(img1_dir, img_files[0])
            with Image.open(first_img_path) as img:
                img_width, img_height = img.size
                print(f"图像尺寸：{img_width} x {img_height}")
    except ImportError:
        print("未安装 PIL 库，使用默认图像尺寸")
    except Exception as e:
        print(f"无法读取图像尺寸：{e}，使用默认尺寸")
    
    print("开始转换...")
    # 按帧号排序并逐个生成 VOC 文件
    for frame_id in sorted(frames_dict.keys()):
        bboxes = frames_dict[frame_id]
        create_voc_annotation(frame_id, bboxes, img_width, img_height, output_dir)
    
    print(f"\n转换完成！共生成 {len(frames_dict)} 个 VOC 格式 XML 文件")
    print(f"输出目录：{output_dir}")


if __name__ == "__main__":
    # 配置路径
    base_dir = r"D:\0402\MOT\train\MOT20-05"
    det_path = os.path.join(base_dir, "det", "det.txt")
    img1_dir = os.path.join(base_dir, "img1")
    output_dir = os.path.join(base_dir, "Annotations")
    
    # 执行转换
    convert_mot20_to_voc(det_path, img1_dir, output_dir)
