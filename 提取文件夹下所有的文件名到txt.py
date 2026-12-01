import os

def get_image_relative_paths_to_txt(target_dir='images', output_txt='images_list.txt'):
    """
    提取指定目录下所有图片，并将相对路径写入到txt文件中
    :param target_dir: 目标文件夹相对路径（如 'images'）
    :param output_txt: 输出的 txt 文件名（如 'images_list.txt'）
    """
    # 常见的图片后缀，用于过滤非图片文件
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
    
    if not os.path.exists(target_dir):
        print(f"错误: 当前路径下找不到目录 '{target_dir}'")
        return

    # 提取文件名
    names = os.listdir(target_dir)
    
    count = 0
    # 直接使用 'w' 模式打开文件，会自动覆盖旧文件，无需在外部再 os.remove
    with open(output_txt, 'w', encoding='utf-8') as f:
        for name in names:
            # 判断是否为图片文件（转小写后对比后缀）
            if name.lower().endswith(valid_exts):
                # 获取图片和 txt 的绝对路径，以计算相对路径
                img_abs_path = os.path.abspath(os.path.join(target_dir, name))
                txt_abs_path = os.path.abspath(output_txt)
                
                # 计算图片相对于 txt 文件所在目录的相对路径
                txt_dir = os.path.dirname(txt_abs_path)
                relative_path = os.path.relpath(img_abs_path, txt_dir)
                
                # 为了防止在 Windows 下出现反斜杠(\)，可以统一替换为正斜杠(/)
                relative_path = relative_path.replace('\\', '/')
                
                f.write(relative_path + '\n')
                count += 1
                
    print(f"成功！共提取了 {count} 张图片的相对路径到 '{output_txt}'。")

if __name__ == '__main__':
    # 提取当前路径下 images/ 目录里的图片，并保存到指定名字的 txt 中
    get_image_relative_paths_to_txt(
        target_dir='/home/gaoping/0workspace/RKNN/rknn_model_zoo/datasets/2681_balloon/images/', 
        output_txt='/home/gaoping/0workspace/RKNN/rknn_model_zoo/datasets/2681_balloon/balloon_images_list.txt' # 你可以在这里指定你想要的 txt 文件名
    )