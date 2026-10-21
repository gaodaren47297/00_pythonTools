import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from tqdm import tqdm


def copy_images_by_split_txt(images_dir, split_txt, save_dir, label_src_dir=None, label_dst_dir=None):
    """按划分 txt 中的文件名，从 images 文件夹复制图片到目标文件夹。

    txt 每行可以是文件名、相对路径或绝对路径，只取最后的文件名去匹配。
    label_src_dir 不为空时，同时复制同名的 .txt / .xml 标签。
    """
    os.makedirs(save_dir, exist_ok=True)
    if label_dst_dir:
        os.makedirs(label_dst_dir, exist_ok=True)

    name_map = {}
    for name in os.listdir(images_dir):
        path = os.path.join(images_dir, name)
        if os.path.isfile(path):
            name_map[name.lower()] = path

    copied, missing = 0, []
    with open(split_txt, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in tqdm(lines):
        filename = os.path.basename(line.split()[0].replace("\\", "/"))
        src = name_map.get(filename.lower())
        if src is None:
            missing.append(filename)
            continue

        shutil.copy2(src, os.path.join(save_dir, os.path.basename(src)))
        copied += 1

        if label_src_dir and label_dst_dir:
            stem = os.path.splitext(os.path.basename(src))[0]
            for ext in (".txt", ".xml"):
                label = os.path.join(label_src_dir, stem + ext)
                if os.path.exists(label):
                    shutil.copy2(label, os.path.join(label_dst_dir, stem + ext))

    print(f"已复制 {copied} 张到 {save_dir}")
    if missing:
        print(f"未找到 {len(missing)} 张，例如: {missing[:10]}")


if __name__ == "__main__":
    images_dir = r"D:\00Workspace\fire\FASDD_CV\images"
    train_txt = r"D:\00Workspace\fire\FASDD_CV\val.txt"
    train_dir = r"D:\data\val"

    # 不需要标签时保持 None
    label_src_dir = None
    label_dst_dir = None

    copy_images_by_split_txt(images_dir, train_txt, train_dir, label_src_dir, label_dst_dir)

    # 验证集同样处理：
    # copy_images_by_split_txt(images_dir, r"D:\data\val.txt", r"D:\data\val")
