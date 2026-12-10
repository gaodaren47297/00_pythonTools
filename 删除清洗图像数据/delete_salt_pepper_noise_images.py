"""
检测并移动带椒盐噪声（salt-and-pepper）的图片到子目录。

典型表现：整图密布孤立的纯黑/纯白像素点，类似截图中的“雪花/麻点”噪声。

检测原理：
1. 转灰度后做中值滤波，抑制孤立噪点
2. 找“原图与滤波图差异很大”的像素
3. 其中灰度接近纯黑或纯白的像素，视为椒盐噪点
4. 噪点占比 >= 阈值时，移到 _deleted_salt_pepper_noise/

建议用法：
- 先把 dry_run=True，观察每张图的 ratio
- 根据正常图 / 噪声图的 ratio 差距，再调 noise_ratio_threshold
- 确认无误后改为 dry_run=False 正式移动
"""

import os
import shutil
from pathlib import Path

import cv2
import numpy as np


DELETED_DIR_NAME = "_deleted_salt_pepper_noise"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def unique_dest_path(trash_dir, file_path):
    """生成目标路径；若重名则追加序号。"""
    trash_dir = Path(trash_dir)
    file_path = Path(file_path)
    dest = trash_dir / file_path.name
    if not dest.exists():
        return dest
    stem, suffix = file_path.stem, file_path.suffix
    i = 1
    while True:
        dest = trash_dir / f"{stem}_{i}{suffix}"
        if not dest.exists():
            return dest
        i += 1


def read_image(image_path):
    """兼容含中文路径的读取。"""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def salt_pepper_noise_ratio(
    image_path,
    median_ksize=3,
    diff_threshold=30,
    salt_min=245,
    pepper_max=10,
    max_side=640,
):
    """
    计算图像中椒盐噪点占比，返回 0~1；读图失败返回 None。

    参数说明（调大 / 调小的影响）：
    ------------------------------------------------------------
    median_ksize : int，中值滤波核大小，必须为奇数（3/5/7...）
        - 调大：滤波更强，更容易把孤立噪点抹平，差异图更明显，
                检出更敏感；但过大也可能抹掉细纹理，造成误报。
        - 调小：更保守，只对很孤立的噪点敏感；轻度噪声可能漏检。
        - 建议：重度麻点噪声用 3；噪声很密时可试 5。

    diff_threshold : int，原图与中值滤波图的灰度差阈值
        - 调大：只有差异非常大的像素才算“尖峰”，更严格，漏检增多、误报减少。
        - 调小：更多像素会被当成候选噪点，更敏感，误报增多、漏检减少。
        - 建议范围：20~40，默认 30。

    salt_min : int，判定“盐”（白噪点）的灰度下界，接近 255
        - 调大：只认更接近纯白的点，更严格。
        - 调小：浅灰高亮点也可能被当成白噪点，更宽松。
        - 建议：240~250。

    pepper_max : int，判定“椒”（黑噪点）的灰度上界，接近 0
        - 调大：更深一点的暗灰也会被当成黑噪点，更宽松。
        - 调小：只认更接近纯黑的点，更严格。
        - 建议：5~15。

    max_side : int，长边缩放到该值以内再检测（加速）
        - 调大：保留更多细节，略慢，对极细噪点更准。
        - 调小：更快，但过小可能削弱噪点统计稳定性。
        - 建议：512~1024，默认 640。
    """
    img = read_image(image_path)
    if img is None:
        print(f"无法读取: {image_path}")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 缩小加速；密布椒盐噪声在缩小后仍通常可检出
    h, w = gray.shape
    if max_side is not None and max(h, w) > max_side:
        scale = max_side / max(h, w)
        gray = cv2.resize(
            gray,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    if median_ksize < 3:
        median_ksize = 3
    if median_ksize % 2 == 0:
        median_ksize += 1

    filtered = cv2.medianBlur(gray, median_ksize)
    diff = cv2.absdiff(gray, filtered)

    # 与邻域差异大，且本身接近纯白或纯黑
    spike_mask = diff >= diff_threshold
    salt_mask = gray >= salt_min
    pepper_mask = gray <= pepper_max
    noise_mask = spike_mask & (salt_mask | pepper_mask)

    return float(np.count_nonzero(noise_mask)) / float(noise_mask.size)


def is_salt_pepper_noisy(image_path, noise_ratio_threshold=0.02, **kwargs):
    """
    判断是否为椒盐噪声图。

    noise_ratio_threshold : float，噪点占比阈值（0~1）
        - 调大：更严格，只有噪声很重才命中；漏检增多、误报减少。
          例如从 0.02 调到 0.05。
        - 调小：更敏感，轻微麻点也可能命中；误报增多、漏检减少。
          例如从 0.02 调到 0.01。
        - 截图这类重度噪声，ratio 通常明显高于干净图。
        - 建议：先 dry_run 看分布，再定阈值；常见起点 0.02~0.05。

    返回: (是否噪声图, 噪点占比或 None)
    """
    ratio = salt_pepper_noise_ratio(image_path, **kwargs)
    if ratio is None:
        return False, None
    return ratio >= noise_ratio_threshold, ratio


def collect_image_files(folder_path):
    """收集目录下图片（不递归），跳过删除目录。"""
    folder_path = Path(folder_path)
    image_files = []
    for name in os.listdir(folder_path):
        if name == DELETED_DIR_NAME:
            continue
        path = folder_path / name
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(path)
    return image_files


def process_folder(
    folder_path,
    noise_ratio_threshold=0.02,
    median_ksize=3,
    diff_threshold=30,
    salt_min=245,
    pepper_max=10,
    max_side=640,
    dry_run=False,
):
    """
    扫描文件夹，将判定为椒盐噪声的图片移到 folder/_deleted_salt_pepper_noise。

    dry_run : bool
        - True：只打印判定结果，不移动文件，便于调参。
        - False：正式移动命中图片。
    """
    folder_path = Path(folder_path)
    if not folder_path.exists():
        print(f"文件夹不存在: {folder_path}")
        return

    trash_dir = folder_path / DELETED_DIR_NAME
    image_files = collect_image_files(folder_path)

    print(f"噪点占比阈值 noise_ratio_threshold: >= {noise_ratio_threshold}")
    print(f"中值核 median_ksize={median_ksize}, 差异阈值 diff_threshold={diff_threshold}")
    print(f"白噪点 salt_min>={salt_min}, 黑噪点 pepper_max<={pepper_max}, max_side={max_side}")
    print(f"符合条件将移至: {trash_dir}")
    print(f"共 {len(image_files)} 张图片，dry_run={dry_run}")

    moved = 0
    for i, image_path in enumerate(image_files, 1):
        noisy, ratio = is_salt_pepper_noisy(
            image_path,
            noise_ratio_threshold=noise_ratio_threshold,
            median_ksize=median_ksize,
            diff_threshold=diff_threshold,
            salt_min=salt_min,
            pepper_max=pepper_max,
            max_side=max_side,
        )
        if ratio is None:
            continue

        status = "噪声(待移动)" if noisy else "正常"
        print(f"[{i}/{len(image_files)}] {image_path.name}: ratio={ratio:.4f} -> {status}")

        if not noisy:
            continue

        if dry_run:
            moved += 1
            continue

        try:
            trash_dir.mkdir(exist_ok=True)
            dest = unique_dest_path(trash_dir, image_path)
            shutil.move(str(image_path), str(dest))
            moved += 1
            print(f"  已移动 -> {dest}")
        except Exception as e:
            print(f"  移动失败: {e}")

    action = "预计移动" if dry_run else "已移动"
    print(f"\n完成：{action} {moved} 张到 {trash_dir}")


'''
python 删除清洗图像数据/delete_salt_pepper_noise_images.py
'''


def main():
    folder_path = r"/home/gaoping/桌面/temp_data/balloon20261204/20261208/balloonandkite_xuds-fa4dfaf2/images/"

    # ---- 关键参数（调大/调小影响见上方函数注释）----
    # 噪点占比阈值：越大越严格。建议先 dry_run 看 ratio，再定值。
    noise_ratio_threshold = 0.00051
    # 中值滤波核：3 或 5。越大越敏感，也可能误伤细纹理。
    median_ksize = 3
    # 原图与滤波图差异阈值：越大越严格。
    diff_threshold = 30
    # 先预览再正式移动： True =只打印， False =真正移动
    dry_run =False

    if folder_path:
        process_folder(
            folder_path,
            noise_ratio_threshold=noise_ratio_threshold,
            median_ksize=median_ksize,
            diff_threshold=diff_threshold,
            salt_min=240,   #白噪声的灰度阈值
            pepper_max=15,  #黑噪声的灰度阈值
            max_side=640,
            dry_run=dry_run,
        )
    else:
        print("未输入有效路径")


if __name__ == "__main__":
    main()
