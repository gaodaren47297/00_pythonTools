import os
import shutil
from pathlib import Path
import argparse


def move_images_with_interval(source_folder, target_folder, interval=3):
    """
    从源文件夹中每隔interval张图片保留一张，其余移动到目标文件夹
    
    Args:
        source_folder (str): 源文件夹路径
        target_folder (str): 目标文件夹路径
        interval (int): 间隔数，默认为3（即每隔3张保留1张）
    """

    # 验证源文件夹是否存在
    if not os.path.isdir(source_folder):
        print(f"错误: 源文件夹 '{source_folder}' 不存在")
        return

    # 如果目标文件夹不存在，则创建
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)
        print(f"创建目标文件夹: {target_folder}")






    # 支持的图像格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif', '.webp'}
    
    # 创建目标文件夹
    os.makedirs(target_folder, exist_ok=True)
    
    # 获取源文件夹中所有图像文件
    image_files = []
    for file in os.listdir(source_folder):
        file_ext = os.path.splitext(file)[1].lower()
        if file_ext in image_extensions:
            image_files.append(file)
    
    # 按名称排序以确保一致性
    image_files.sort()
    
    print(f"在 {source_folder} 中找到 {len(image_files)} 张图像")
    
    if not image_files:
        print("源文件夹中没有找到图像文件")
        return
    
    # 计算需要保留和移动的图片
    moved_count = 0
    kept_count = 0
    
    for index, image_file in enumerate(image_files):
        source_path = os.path.join(source_folder, image_file)
        
        # 判断当前图片是否应该被保留
        # 使用索引除以间隔的整数部分来判断
        if index % interval == 0:  # 保留第1张，第4张，第7张...
            print(f"保留: {image_file}")
            kept_count += 1
        else:
            # 移动到目标文件夹
            target_path = os.path.join(target_folder, image_file)
            try:
                shutil.move(source_path, target_path)
                print(f"移动: {image_file} -> {target_folder}")
                moved_count += 1
            except Exception as e:
                print(f"移动文件失败 {image_file}: {e}")
    
    print(f"\n处理完成!")
    print(f"保留图片数量: {kept_count}")
    print(f"移动图片数量: {moved_count}")


def main():
    parser = argparse.ArgumentParser(description='每隔指定数量的图片保留一张，其余移动到目标文件夹')
    parser.add_argument('--source_folder',default=fr'F:\2526\dataset\buoy\buoy_colors\images', help='源文件夹路径',required=False)
    parser.add_argument('--target_folder',default=fr'F:\2526\dataset\buoy\buoy_colors\temp_images', help='目标文件夹路径',required=False)
    parser.add_argument('--interval', type=int, default=3, 
                       help='间隔数，默认为3（即每隔3张保留1张，相当于保留1/3的图片）',required=False)
    
    args = parser.parse_args()
    

    
    # 执行移动操作
    move_images_with_interval(args.source_folder, args.target_folder, args.interval)


if __name__ == "__main__":
    main()
