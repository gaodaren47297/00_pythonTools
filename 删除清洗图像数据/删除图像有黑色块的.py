import os
import cv2
import numpy as np
from tqdm import tqdm


def imread_unicode(path):
    """支持中文路径"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def _to_gray(img):
    if img is None:
        return None
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _calc_max_area(img_area, max_area, max_area_ratio):
    """综合绝对像素上限与相对比例上限，取更严格者"""
    limits = []
    if max_area is not None:
        limits.append(max_area)
    if max_area_ratio is not None:
        limits.append(int(img_area * max_area_ratio))
    return min(limits) if limits else img_area


def _find_solid_black_rectangles(
    gray,
    min_side=10,
    min_area=100,
    max_area=5000,
    max_area_ratio=0.25,
    max_side_ratio=0.4,
    min_rectangularity=0.92,
    min_aspect=0.2,
    max_aspect=5.0,
):
    """
    在灰度图中查找实心纯黑(像素值=0)矩形区域。
    返回匹配的矩形列表 [(x, y, w, h, area), ...]
    """
    h, w = gray.shape
    img_area = h * w
    area_upper = _calc_max_area(img_area, max_area, max_area_ratio)
    max_side = int(min(h, w) * max_side_ratio)

    # 仅像素值严格等于 0
    mask = (gray == 0).astype(np.uint8)
    # 去掉孤立单点噪点，不做闭运算（避免把不相邻的黑区粘在一起）
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []

    for i in range(1, n):
        x, y, bw, bh, cc_area = stats[i]
        if bw < min_side or bh < min_side:
            continue
        if bw > max_side or bh > max_side:
            continue

        rect_area = bw * bh
        if rect_area < min_area or rect_area > area_upper:
            continue

        aspect = bw / bh if bh else 0
        if aspect < min_aspect or aspect > max_aspect:
            continue

        fill = cc_area / rect_area if rect_area else 0
        if fill < min_rectangularity:
            continue

        roi = gray[y : y + bh, x : x + bw]
        # 外接矩形内必须全部为纯黑 0（实心矩形黑框）
        if not np.all(roi == 0):
            continue

        boxes.append((x, y, bw, bh, rect_area))

    return boxes


def has_black_box(
    img,
    min_side=10,
    min_area=100,
    max_area=5000,
    max_area_ratio=0.25,
    max_side_ratio=0.4,
    min_rectangularity=0.92,
    min_aspect=0.2,
    max_aspect=5.0,
    check_quadrants=True,
):
    """
    判断图像是否包含一个或多个实心纯黑(像素值=0)矩形黑框。

    参数说明:
        min_side: 黑框最短边长度（像素）
        min_area: 黑框最小面积（像素，宽*高）
        max_area: 黑框最大面积（像素），与 max_area_ratio 取更严格者；None 表示不限制绝对值
        max_area_ratio: 黑框最大面积占整图比例，与 max_area 取更严格者；None 表示不限制比例
        max_side_ratio: 黑框最长边占整图短边比例上限
        min_rectangularity: 连通域面积/外接矩形面积，越接近1越像实心矩形
        check_quadrants: 对 2x2 拼图按象限分别检测（黑框在子图中更大）
    """
    gray = _to_gray(img)
    if gray is None:
        return False

    h, w = gray.shape

    if _find_solid_black_rectangles(
        gray, min_side, min_area, max_area, max_area_ratio, max_side_ratio,
        min_rectangularity, min_aspect, max_aspect,
    ):
        return True

    if check_quadrants and h >= 64 and w >= 64:
        mh, mw = h // 2, w // 2
        for y0, y1 in [(0, mh), (mh, h)]:
            for x0, x1 in [(0, mw), (mw, w)]:
                sub = gray[y0:y1, x0:x1]
                if _find_solid_black_rectangles(
                    sub, min_side, min_area, max_area, max_area_ratio, 0.9,
                    min_rectangularity, min_aspect, max_aspect,
                ):
                    return True

    return False


def debug_one_image(
    path,
    min_side=10,
    min_area=100,
    max_area=5000,
    max_area_ratio=0.25,
    max_side_ratio=0.4,
    min_rectangularity=0.92,
):
    """调参辅助：查看单张图检测到的纯黑矩形"""
    gray = _to_gray(imread_unicode(path))
    if gray is None:
        print("无法读取:", path)
        return

    print("size:", gray.shape)
    print("pure black pixels (==0):", np.sum(gray == 0), f"({100 * np.mean(gray == 0):.4f}%)")

    area_upper = _calc_max_area(gray.size, max_area, max_area_ratio)
    print(f"area range: [{min_area}, {area_upper}] pixels")

    boxes = _find_solid_black_rectangles(
        gray, min_side, min_area, max_area, max_area_ratio, max_side_ratio, min_rectangularity,
    )
    print(f"matched boxes (full image): {len(boxes)}")
    for b in boxes:
        print(f"  x={b[0]}, y={b[1]}, w={b[2]}, h={b[3]}, area={b[4]}")

    if gray.shape[0] >= 64 and gray.shape[1] >= 64:
        h, w = gray.shape
        mh, mw = h // 2, w // 2
        for qi, (y0, y1, x0, x1) in enumerate(
            [(0, mh, 0, mw), (0, mh, mw, w), (mh, h, 0, mw), (mh, h, mw, w)]
        ):
            sub_boxes = _find_solid_black_rectangles(
                gray[y0:y1, x0:x1], min_side, min_area, max_area, max_area_ratio,
            )
            if sub_boxes:
                print(f"  quadrant {qi}: {sub_boxes}")

    print("should delete:", has_black_box(
        imread_unicode(path), min_side=min_side, min_area=min_area, max_area=max_area,
    ))


def delete_images_with_black_boxes(
    folder,
    exts=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
    dry_run=True,
    recursive=False,
    min_side=10,
    min_area=100,
    max_area=5000,
    max_area_ratio=0.25,
    max_side_ratio=0.4,
    min_rectangularity=0.92,
    check_quadrants=True,
):
    if recursive:
        paths = []
        for root, _, files in os.walk(folder):
            for f in files:
                if f.lower().endswith(exts):
                    paths.append(os.path.join(root, f))
    else:
        paths = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(exts) and os.path.isfile(os.path.join(folder, f))
        ]

    deleted = []
    for path in tqdm(paths, desc="scan"):
        img = imread_unicode(path)
        if has_black_box(
            img,
            min_side=min_side,
            min_area=min_area,
            max_area=max_area,
            max_area_ratio=max_area_ratio,
            max_side_ratio=max_side_ratio,
            min_rectangularity=min_rectangularity,
            check_quadrants=check_quadrants,
        ):
            deleted.append(path)
            if dry_run:
                print(f"[would delete] {path}")
            else:
                os.remove(path)
                print(f"[deleted] {path}")

    print(f"共 {'将删除' if dry_run else '已删除'} {len(deleted)} 张")
    return deleted


if __name__ == "__main__":
    folder = r"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/Balloon/train/images/"
    # folder = r"C:\Users\13777\Desktop\123"
    # debug_one_image(r"C:\Users\13777\Desktop\123\某张图.jpg", min_side=10, min_area=100)
    delete_images_with_black_boxes(
        folder,
        dry_run=True,
        min_side=6,       # 黑框最短边（像素），漏检可降到 8
        min_area=64,      # 黑框最小面积（像素），漏检可降到 64
        max_area=4000,     # 黑框最大面积（像素），误删时可降低
        max_area_ratio=0.25,  # 黑框最大面积占整图比例，与 max_area 取更严格者
        min_rectangularity=0.92,
    )
    # delete_images_with_black_boxes(folder, dry_run=False)
