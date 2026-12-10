"""
按指定长边分辨率下的目标短边下限，对原图四周裁剪，并同步更新 YOLO 标签。

背景：
  与「自定义分辨率下统计短边box的分布.py」相同的分辨率定义：
    scale = target_long_edge / max(W, H)
    short_side = min(box_w_px, box_h_px) * scale
  当某图在该分辨率下「最小目标」短边 < min_short_side 时，通过对原图四周裁剪缩小
  图像尺寸，提高缩放倍率，使裁剪后最小目标短边尽量 >= min_short_side。

多目标规则（重要）：
  一张图中若有多个目标，裁剪量始终以「短边最小的那个目标」为唯一标准：
  只要最小目标达标，其余更大目标自然也达标。

裁剪策略：
  1. 优先左右 / 上下等比例向中心裁剪
  2. 若某一侧裁剪范围会碰到目标，则减少该侧裁剪，在对侧多裁
  3. 若两侧都会碰到目标，则优先裁「留白更大」（目标距边缘更远）的一侧
  4. 完全落在裁剪窗外的目标从标签中删除；压线框做裁剪，过小则丢弃

输出：
  output_dir/images/  与  output_dir/labels/
  （若标签在子目录中，会尽量保持相对路径结构）
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_TXT = {"classes.txt", "notes.txt", "readme.txt"}


def find_image_for_label(txt_path: Path, image_dir: Path, label_dir: Path) -> Path | None:
    """按标签相对路径 / 同名规则查找对应图片。"""
    rel = txt_path.relative_to(label_dir)
    for ext in IMG_EXTS:
        cand = image_dir / rel.with_suffix(ext)
        if cand.is_file():
            return cand

    # 回退：标签同目录同名图
    for ext in IMG_EXTS:
        cand = txt_path.with_suffix(ext)
        if cand.is_file():
            return cand

    # 回退：仅文件名匹配 image_dir 根下
    for ext in IMG_EXTS:
        cand = image_dir / f"{txt_path.stem}{ext}"
        if cand.is_file():
            return cand
    return None


def load_yolo_boxes(txt_path: Path):
    """读取 YOLO 标签，返回 [(cls_str, cx, cy, w, h), ...]。"""
    boxes = []
    if not txt_path.is_file():
        return boxes
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = parts[0]
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((cls, cx, cy, w, h))
        except ValueError:
            continue
    return boxes


def yolo_to_xyxy(boxes, width: int, height: int):
    """归一化 YOLO -> 绝对像素 [cls, x1, y1, x2, y2]。"""
    out = []
    for cls, cx, cy, w, h in boxes:
        bw, bh = w * width, h * height
        x1 = cx * width - bw / 2.0
        y1 = cy * height - bh / 2.0
        x2 = x1 + bw
        y2 = y1 + bh
        out.append([cls, x1, y1, x2, y2])
    return out


def xyxy_to_yolo(boxes_xyxy, width: int, height: int, min_norm: float = 1e-6):
    """绝对像素 xyxy -> 归一化 YOLO；过小框丢弃。"""
    out = []
    if width <= 0 or height <= 0:
        return out
    for cls, x1, y1, x2, y2 in boxes_xyxy:
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        nw = bw / width
        nh = bh / height
        if nw < min_norm or nh < min_norm:
            continue
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        nw = min(max(nw, 0.0), 1.0)
        nh = min(max(nh, 0.0), 1.0)
        out.append((cls, cx, cy, nw, nh))
    return out


def box_short_px(box_xyxy) -> float:
    """原图像素坐标系下的 box 短边。"""
    _, x1, y1, x2, y2 = box_xyxy
    return min(x2 - x1, y2 - y1)


def scaled_short_side(box_xyxy, scale: float) -> float:
    return box_short_px(box_xyxy) * scale


def find_smallest_box(boxes_xyxy):
    """
    在一张图的多个目标中，找出短边最小的那个框。
    返回 (box_xyxy, short_px)；无有效框时返回 (None, None)。
    """
    best = None
    best_short = None
    for b in boxes_xyxy:
        short = box_short_px(b)
        if short <= 0:
            continue
        if best_short is None or short < best_short:
            best = b
            best_short = short
    return best, best_short


def compute_needed_long_edge(
    boxes_xyxy,
    width: int,
    height: int,
    target_long_edge: float,
    min_short_side: float,
):
    """
    以「图中短边最小的目标」为唯一标准，计算裁剪后允许的最大长边。

    - 多目标时不分别对每个框求约束再合并，而是先找到最小目标，再只按它算裁剪量
    - 若最小目标在指定长边分辨率下短边已 >= min_short_side，返回 None（无需裁剪）

    推导（针对最小目标）：
      box_short * (target_long_edge / new_long) >= min_short_side
      => new_long <= box_short * target_long_edge / min_short_side

    返回: (l_need 或 None, 最小目标缩放后短边 或 None, 最小目标原图短边 或 None)
    """
    long_edge = max(width, height)
    if long_edge <= 0:
        return None, None, None

    smallest, short_px = find_smallest_box(boxes_xyxy)
    if smallest is None or short_px is None:
        return None, None, None

    scale = target_long_edge / long_edge
    short_scaled = short_px * scale
    if short_scaled >= min_short_side:
        return None, short_scaled, short_px

    # 只按最小目标决定需要收到多小的长边
    l_need = short_px * target_long_edge / min_short_side
    l_need = max(1.0, min(float(l_need), float(long_edge)))
    if long_edge - l_need < 1.0:
        return None, short_scaled, short_px
    return l_need, short_scaled, short_px


def distribute_crop_1d(need, length, box_mins, box_maxs):
    """
    将 need 像素分配到低侧 / 高侧。

    - 优先均分
    - 某侧会裁到目标时，该侧少裁、对侧多裁
    - 两侧都会碰到目标时，优先裁留白更大的一侧
    """
    need = int(round(need))
    need = max(0, min(need, max(0, length - 1)))
    if need <= 0:
        return 0, 0

    if box_mins and box_maxs:
        margin_low = max(0.0, float(min(box_mins)))
        margin_high = max(0.0, float(length - max(box_maxs)))
    else:
        margin_low = float(length)
        margin_high = float(length)

    def clamp_pair(low, high):
        low = max(0, int(low))
        high = max(0, int(high))
        total = low + high
        if total > length - 1:
            overflow = total - (length - 1)
            if low >= high:
                low = max(0, low - overflow)
            else:
                high = max(0, high - overflow)
        # 尽量凑满 need（在不把图裁没的前提下）
        total = low + high
        if total < need and total < length - 1:
            extra = min(need - total, length - 1 - total)
            # 额外量优先补给留白更大的一侧
            if margin_low >= margin_high:
                low += extra
            else:
                high += extra
        return int(low), int(high)

    # 理想均分
    low = need // 2
    high = need - low

    free = margin_low + margin_high
    if need <= free + 1e-6:
        # 可在留白内完成：尽量均分，且不超过各自留白
        low = min(low, int(margin_low))
        high = need - low
        if high > margin_high:
            high = int(margin_high)
            low = need - high
            low = min(low, int(margin_low))
        return clamp_pair(low, high)

    # 必须切入目标：优先留白更大的一侧
    if margin_low >= margin_high:
        pref_is_low = True
        pref_margin, other_margin = margin_low, margin_high
    else:
        pref_is_low = False
        pref_margin, other_margin = margin_high, margin_low

    take_pref_free = min(need, int(pref_margin))
    remain = need - take_pref_free
    take_other_free = min(remain, int(other_margin))
    remain -= take_other_free
    take_pref = take_pref_free + remain  # 剩余继续深入优先侧
    take_other = take_other_free

    if pref_is_low:
        low, high = take_pref, take_other
    else:
        low, high = take_other, take_pref
    return clamp_pair(low, high)


def plan_crop(width: int, height: int, boxes_xyxy, l_need: float):
    """
    根据目标长边上限 l_need，计算裁剪窗口 (x1, y1, x2, y2)。
    使得 max(new_w, new_h) <= l_need（在可分配裁剪量内尽量达到）。
    """
    crop_w = max(0.0, width - l_need) if width > l_need else 0.0
    crop_h = max(0.0, height - l_need) if height > l_need else 0.0

    xs1 = [b[1] for b in boxes_xyxy]
    xs2 = [b[3] for b in boxes_xyxy]
    ys1 = [b[2] for b in boxes_xyxy]
    ys2 = [b[4] for b in boxes_xyxy]

    left, right = distribute_crop_1d(crop_w, width, xs1, xs2)
    top, bottom = distribute_crop_1d(crop_h, height, ys1, ys2)

    x1, y1 = left, top
    x2, y2 = width - right, height - bottom
    if x2 <= x1 or y2 <= y1:
        return 0, 0, width, height
    return x1, y1, x2, y2


def apply_crop_to_boxes(boxes_xyxy, crop_x1, crop_y1, crop_x2, crop_y2):
    """
    框变换到裁剪后坐标系。
    完全在窗外 -> 删除；压线 -> 裁剪；面积过小 -> 删除。
    返回 (new_boxes, kept, removed)
    """
    new_boxes = []
    removed = 0
    for cls, x1, y1, x2, y2 in boxes_xyxy:
        if x2 <= crop_x1 or x1 >= crop_x2 or y2 <= crop_y1 or y1 >= crop_y2:
            removed += 1
            continue
        nx1 = max(x1, crop_x1) - crop_x1
        ny1 = max(y1, crop_y1) - crop_y1
        nx2 = min(x2, crop_x2) - crop_x1
        ny2 = min(y2, crop_y2) - crop_y1
        if nx2 - nx1 <= 1 or ny2 - ny1 <= 1:
            removed += 1
            continue
        new_boxes.append([cls, nx1, ny1, nx2, ny2])
    return new_boxes, len(new_boxes), removed


def save_image(img: Image.Image, out_path: Path, src_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = src_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        img.convert("RGB").save(out_path, quality=95)
    else:
        img.save(out_path)


def save_yolo_labels(boxes, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls, cx, cy, w, h in boxes]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def process_one(
    img_path: Path,
    txt_path: Path,
    out_img_path: Path,
    out_txt_path: Path,
    target_long_edge: float,
    min_short_side: float,
    copy_if_no_need: bool = True,
):
    """
    处理单张图。
    返回信息字典；若 copy_if_no_need=False 且无需裁剪，则不写出，status=skip_no_need。
    """
    img = Image.open(img_path)
    width, height = img.size
    boxes = load_yolo_boxes(txt_path)
    boxes_xyxy = yolo_to_xyxy(boxes, width, height)

    # 多目标时：裁剪量只由「短边最小的目标」决定
    l_need, min_short_before, min_short_px = compute_needed_long_edge(
        boxes_xyxy, width, height, target_long_edge, min_short_side
    )

    if l_need is None:
        if not copy_if_no_need:
            return {
                "status": "skip_no_need",
                "crop": (0, 0, width, height),
                "removed": 0,
                "kept": len(boxes),
                "min_short_before": min_short_before,
                "min_short_after": min_short_before,
                "min_short_px": min_short_px,
                "size": (width, height, width, height),
            }
        new_img = img
        new_boxes_xyxy = boxes_xyxy
        removed = 0
        crop_box = (0, 0, width, height)
        status = "copied"
    else:
        x1, y1, x2, y2 = plan_crop(width, height, boxes_xyxy, l_need)
        crop_box = (x1, y1, x2, y2)
        new_img = img.crop(crop_box)
        new_boxes_xyxy, _, removed = apply_crop_to_boxes(boxes_xyxy, x1, y1, x2, y2)
        status = "cropped"

    new_w, new_h = new_img.size
    yolo_boxes = xyxy_to_yolo(new_boxes_xyxy, new_w, new_h)
    save_image(new_img, out_img_path, img_path)
    save_yolo_labels(yolo_boxes, out_txt_path)

    scale = target_long_edge / max(new_w, new_h) if max(new_w, new_h) > 0 else 1.0
    # 裁剪后仍以「最小目标短边」作为验收指标
    shorts = [scaled_short_side(b, scale) for b in new_boxes_xyxy]
    min_s = min(shorts) if shorts else None

    return {
        "status": status,
        "crop": crop_box,
        "removed": removed,
        "kept": len(yolo_boxes),
        "min_short_before": min_short_before,
        "min_short_after": min_s,
        "min_short_px": min_short_px,
        "size": (width, height, new_w, new_h),
    }


def process_dataset(
    image_dir,
    label_dir,
    output_dir,
    target_long_edge=1280,
    min_short_side=20,
    copy_if_no_need=True,
):
    """
    批量处理。

    :param image_dir: 图片目录
    :param label_dir: YOLO txt 标签目录
    :param output_dir: 输出根目录，写出 images/ 与 labels/
    :param target_long_edge: 指定长边分辨率
    :param min_short_side: 该分辨率下目标短边下限（像素）
    :param copy_if_no_need: 无需裁剪的样本是否原样复制到输出目录
    """
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    out_img_dir = output_dir / "images"
    out_lbl_dir = output_dir / "labels"

    txt_files = sorted(
        p for p in label_dir.rglob("*.txt") if p.name.lower() not in SKIP_TXT
    )
    print(f"图片目录: {image_dir}")
    print(f"标签目录: {label_dir}")
    print(f"输出目录: {output_dir}")
    print(f"目标长边: {target_long_edge}, 最小短边: {min_short_side}")
    print("多目标策略: 仅以图中短边最小的目标为裁剪标准")
    print(f"标签数: {len(txt_files)}")
    print(f"无需裁剪时复制: {copy_if_no_need}")

    n_crop = n_copy = n_skip = n_miss = 0
    n_removed_boxes = 0

    for txt in tqdm(txt_files, desc="处理中", unit="张"):
        rel = txt.relative_to(label_dir)
        img = find_image_for_label(txt, image_dir, label_dir)
        if img is None:
            n_miss += 1
            tqdm.write(f"[缺图] {txt}")
            continue

        out_img = out_img_dir / rel.with_suffix(img.suffix)
        out_txt = out_lbl_dir / rel
        info = process_one(
            img,
            txt,
            out_img,
            out_txt,
            target_long_edge=target_long_edge,
            min_short_side=min_short_side,
            copy_if_no_need=copy_if_no_need,
        )

        if info["status"] == "cropped":
            n_crop += 1
            n_removed_boxes += info["removed"]
            before = info.get("min_short_before")
            after = info.get("min_short_after")
            before_txt = f"{before:.2f}" if before is not None else "N/A"
            after_txt = f"{after:.2f}" if after is not None else "N/A"
            ow, oh, nw, nh = info["size"]
            tqdm.write(
                f"[裁剪] {img.name}: {ow}x{oh} -> {nw}x{nh}, "
                f"crop={info['crop']}, removed={info['removed']}, "
                f"min_short {before_txt} -> {after_txt}"
            )
        elif info["status"] == "copied":
            n_copy += 1
        else:
            n_skip += 1

    print(
        f"\n完成: 裁剪 {n_crop}, 复制 {n_copy}, 跳过(无需裁剪未写出) {n_skip}, "
        f"缺图 {n_miss}, 删除框总数 {n_removed_boxes}"
    )
    print(f"输出: {out_img_dir}  |  {out_lbl_dir}")


'''
python Analyze_datasets/按短边下限裁剪图像并更新yolo标签.py
'''


def main():
    # ---- 路径配置 ----
    IMAGE_DIR = r"/home/gaoping/桌面/temp_data/balloon20261204/坪山/20261209ok/10/images"
    LABEL_DIR = IMAGE_DIR.replace('images', 'labels')
    
    parent = Path(IMAGE_DIR).resolve().parent
    OUTPUT_DIR = parent.parent / f"{parent.name}_crop_by_min_short_side"

    # ---- 关键参数 ----
    # 指定分辨率：等比例缩放到该长边后再衡量短边（与统计脚本一致）
    TARGET_LONG_EDGE = 960
    # 该分辨率下，目标短边不得小于该像素值；否则触发裁剪放大
    MIN_SHORT_SIDE = 10
    # True: 无需裁剪的样本也复制到输出；False: 只输出被裁剪的样本
    COPY_IF_NO_NEED = True
    # print(OUTPUT_DIR)

    process_dataset(
        IMAGE_DIR,
        LABEL_DIR,
        OUTPUT_DIR,
        target_long_edge=TARGET_LONG_EDGE,
        min_short_side=MIN_SHORT_SIDE,
        copy_if_no_need=COPY_IF_NO_NEED,
    )


if __name__ == "__main__":
    main()
