import os
import shutil
import argparse
from pathlib import Path


class ImageRenamer:
    """图片和标签批量重命名工具"""

    def __init__(self, prefix='', suffix=''):
        """
        初始化工具

        Args:
            prefix: 文件名前缀
            suffix: 文件名后缀
        """
        self.prefix = prefix
        self.suffix = suffix

    def get_new_filename(self, filename):
        """
        生成新文件名

        Args:
            filename: 原始文件名

        Returns:
            新文件名
        """
        name, ext = os.path.splitext(filename)
        return f"{self.prefix}{name}{self.suffix}{ext}"

    def find_label_file(self, img_path, label_dir=None):
        """
        查找与图片对应的标签文件

        Args:
            img_path: 图片路径
            label_dir: 标签文件夹路径（如果为 None，则在与图片相同的目录下查找）

        Returns:
            标签文件路径列表，如果没有找到则返回空列表
        """
        img_name = Path(img_path).stem
        search_dir = label_dir if label_dir else Path(img_path).parent

        label_files = []

        # 查找 txt 格式的标签
        txt_label = os.path.join(search_dir, f"{img_name}.txt")
        if os.path.exists(txt_label):
            label_files.append(txt_label)

        # 查找 xml 格式的标签
        xml_label = os.path.join(search_dir, f"{img_name}.xml")
        if os.path.exists(xml_label):
            label_files.append(xml_label)

        return label_files

    def rename_image_and_labels(self, img_path, output_dir=None, label_dir=None):
        """
        重命名图片及其对应的标签文件

        Args:
            img_path: 图片路径
            output_dir: 输出目录（如果为 None，则直接在原位置重命名）
            label_dir: 标签文件夹路径

        Returns:
            tuple: (是否成功，新图片路径，新标签路径列表)
        """
        try:
            img_name = os.path.basename(img_path)
            new_img_name = self.get_new_filename(img_name)

            # 确定输出路径
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                new_img_path = os.path.join(output_dir, new_img_name)
            else:
                # 在原位置重命名
                img_dir = os.path.dirname(img_path)
                new_img_path = os.path.join(img_dir, new_img_name)

            # 复制/重命名图片
            if output_dir:
                shutil.copy2(img_path, new_img_path)
            else:
                # 在原位置重命名
                if os.path.exists(new_img_path) and img_path != new_img_path:
                    os.remove(new_img_path)  # 如果新文件名已存在，先删除
                shutil.copy2(img_path, new_img_path)
                os.remove(img_path)  # 删除原文件
                print(f"✓ {img_name} -> {new_img_name} (原位置重命名)")


            # 查找并处理标签文件
            label_files = self.find_label_file(img_path, label_dir)
            new_label_paths = []

            for label_file in label_files:
                label_name = os.path.basename(label_file)
                new_label_name = self.get_new_filename(label_name)

                if output_dir:
                    # 如果是输出到新目录，标签也放到对应的输出目录
                    label_output_dir = output_dir
                    # 如果指定了独立的标签目录，创建对应的子目录
                    if label_dir and os.path.abspath(label_dir) != os.path.dirname(img_path):
                        rel_label_dir = os.path.relpath(label_dir, os.path.dirname(img_path))
                        label_output_dir = os.path.join(output_dir, rel_label_dir)

                    os.makedirs(label_output_dir, exist_ok=True)
                    new_label_path = os.path.join(label_output_dir, new_label_name)
                else:
                    new_label_path = os.path.join(os.path.dirname(label_file), new_label_name)

                # 复制/重命名标签文件
                if output_dir:
                    shutil.copy2(label_file, new_label_path)
                else:
                    # 在原位置重命名
                    if os.path.exists(new_label_path) and label_file != new_label_path:
                        os.remove(new_label_path)  # 如果新文件名已存在，先删除
                    shutil.copy2(label_file, new_label_path)
                    os.remove(label_file)  # 删除原文件
                    print(f"✓ {label_name} -> {new_label_name} (原位置重命名)")

                new_label_paths.append(new_label_path)

            # print(f"✓ {img_name} -> {new_img_name}")
            # if label_files:
            #     for lbl in label_files:
            #         print(f"  标签：{os.path.basename(lbl)} -> {self.get_new_filename(os.path.basename(lbl))}")

            return True, new_img_path, new_label_paths

        except Exception as e:
            print(f"✗ 处理 {img_path} 时出错：{e}")
            return False, None, []

    def batch_rename(self, image_dir, output_dir=None, label_dir=None, recursive=False):
        """
        批量重命名文件夹中的所有图片

        Args:
            image_dir: 图片文件夹路径
            output_dir: 输出目录
            label_dir: 标签文件夹路径
            recursive: 是否递归处理子文件夹
        """
        print(f"\n开始处理目录：{image_dir}")
        print(f"前缀：'{self.prefix}', 后缀：'{self.suffix}'")
        if output_dir:
            print(f"输出目录：{output_dir}")
        if label_dir:
            print(f"标签目录：{label_dir}")
        print("-" * 60)

        # 支持多种图片格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}

        success_count = 0
        fail_count = 0

        if recursive:
            # 递归遍历所有子文件夹
            for root, dirs, files in os.walk(image_dir):
                for file in files:
                    if os.path.splitext(file)[1].lower() in image_extensions:
                        img_path = os.path.join(root, file)
                        success, new_img_path, new_label_paths = self.rename_image_and_labels(img_path, output_dir, label_dir)
                        if success:
                            success_count += 1
                        else:
                            fail_count += 1
        else:
            # 仅处理当前文件夹
            for file in os.listdir(image_dir):
                file_path = os.path.join(image_dir, file)
                if os.path.isfile(file_path) and os.path.splitext(file)[1].lower() in image_extensions:
                    img_path = os.path.join(image_dir, file)
                    success, new_img_path, new_label_paths = self.rename_image_and_labels(img_path, output_dir, label_dir)
                    if success:
                        success_count += 1
                    else:
                        fail_count += 1

        print("-" * 60)
        print(f"处理完成！")
        print(f"成功：{success_count} 个")
        print(f"失败：{fail_count} 个")

        return success_count, fail_count


def main():
    image_dir=fr'/home/gp/0workspace/01project/CSY2681(2526二期)/project_fire_smoke/datasets/FASDD_CV/val/images/'
    label_dir=image_dir.replace('images','labels')
    prefix='FASDD_CV_'
    suffix=''

    parser = argparse.ArgumentParser(description='批量重命名图片和标签文件')
    parser.add_argument('--image_dir', type=str, default=image_dir,
                        help='图片文件夹路径')
    parser.add_argument('--prefix', type=str, default=prefix,
                        help='文件名前缀')
    parser.add_argument('--suffix', type=str, default=suffix,
                        help='文件名后缀')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录（默认在原位置重命名）')
    parser.add_argument('--label_dir', type=str, default=label_dir,
                        help='标签文件夹路径（默认与图片在同一目录）')
    parser.add_argument('--recursive', action='store_true',
                        help='是否递归处理子文件夹')

    opt = parser.parse_args()

    # 创建重命名工具
    renamer = ImageRenamer(prefix=opt.prefix, suffix=opt.suffix)

    # 执行批量重命名
    renamer.batch_rename(
        image_dir=opt.image_dir,
        output_dir=opt.output_dir,
        label_dir=opt.label_dir,
        recursive=opt.recursive
    )


if __name__ == '__main__':
    """
    使用示例:

    1. 基本用法 - 添加前缀和后缀:
       python rename_images.py --image_dir ./images --prefix "train_" --suffix "_v1"
       python Add_prefix_sufix_fileName.py --image_dir D:\00Workspace\fire\待标注\DataSets\3 --prefix "building_" 

    2. 输出到指定目录:
       python rename_images.py --image_dir ./images --prefix "dataset_" --output_dir ./renamed_images

    3. 处理图片和独立的标签文件夹:
       python rename_images.py --image_dir ./images --label_dir ./labels --prefix "sample_"
      python Add_prefix_sufix_fileName.py. --image_dir D:\2526RGB\20260521RGB\dump_rgb_20260521_192050\2\images --label_dir D:\2526RGB\20260521RGB\dump_rgb_20260521_192050\2\labels --suffix "_2026052102"

    4. 递归处理所有子文件夹:
       python rename_images.py --image_dir ./dataset --prefix "" --suffix "_new" --recursive

    5. 只添加前缀:
       python rename_images.py --image_dir ./photos --prefix "2024_"

    6. 只添加后缀:
       python rename_images.py --image_dir ./photos --suffix "_processed"
    """
    main()
