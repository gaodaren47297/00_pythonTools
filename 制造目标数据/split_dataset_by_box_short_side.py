"""
按 YOLO box 短边像素尺寸，将 images + labels 划分到自定义区间文件夹。

短边在统一指定的长边分辨率下换算（等比例缩放后再算像素短边），避免原图分辨率不一致导致分档偏差。

同一标签含多个 box 时，默认取各 box 短边（取整到像素）的众数作为该图分档依据；
若存在多个并列众数，再取这些众数的中位数。

阈值示例 thresholds=[300, 500] 时目录为：
  300/          -> short < 300
  300-500/      -> 300 <= short < 500
  500/          -> short >= 500

阈值示例 thresholds=[100, 150, 200, 600, 900] 时目录为：
  100/, 100-150/, 150-200/, 200-600/, 600-900/, 900/
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_yolo_boxes(txt_path: Path):
    boxes = []
    if not txt_path.is_file():
        return boxes
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append((cls, cx, cy, w, h))
    return boxes


def scaled_size_by_long_edge(img_w: int, img_h: int, target_long_edge: int | float | None):
    """
    将图像等比例缩放到指定长边后，返回缩放后的宽高。
    target_long_edge 为 None 时，不缩放，直接返回原图尺寸。
    """
    if target_long_edge is None:
        return float(img_w), float(img_h)
    orig_long = max(img_w, img_h)
    if orig_long <= 0:
        return float(img_w), float(img_h)
    scale = float(target_long_edge) / orig_long
    return img_w * scale, img_h * scale


def box_short_sides_px(boxes, img_w: float, img_h: float):
    shorts = []
    for _, _, _, w, h in boxes:
        bw = abs(w) * img_w
        bh = abs(h) * img_h
        shorts.append(min(bw, bh))
    return shorts


def _median(values) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return float(s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2)


def summarize_short(shorts, mode: str = "mode") -> float | None:
    if not shorts:
        return None
    if mode == "min":
        return float(min(shorts))
    if mode == "max":
        return float(max(shorts))
    if mode == "median":
        return _median(shorts)
    if mode == "mode":
        # 浮点短边几乎不重复，先取整到像素再统计众数
        rounded = [int(round(s)) for s in shorts]
        counter = Counter(rounded)
        max_freq = max(counter.values())
        modes = sorted(v for v, c in counter.items() if c == max_freq)
        if len(modes) == 1:
            return float(modes[0])
        # 并列众数：取众数列表的中位数
        return _median(modes)
    raise ValueError("mode must be 'min', 'max', 'median' or 'mode'")


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def build_bin_ranges(thresholds: list[int | float]):
    """
    thresholds 必须长度 >= 1（内部会排序去重）。
    返回 [(name, low, high), ...]，high=None 表示无上界。
    """
    ts = sorted({float(t) for t in thresholds})
    if not ts:
        raise ValueError("thresholds 不能为空")

    ranges = []
    t0 = ts[0]
    ranges.append((f"{_fmt(t0)}", None, t0))

    for a, b in zip(ts[:-1], ts[1:]):
        ranges.append((f"{_fmt(a)}-{_fmt(b)}", a, b))

    t_last = ts[-1]
    ranges.append((f"{_fmt(t_last)}", t_last, None))
    return ranges


def assign_bin_name(short_px: float, ranges) -> str:
    for name, low, high in ranges:
        if low is None and high is not None:
            if short_px < high:
                return name
        elif high is None and low is not None:
            if short_px >= low:
                return name
        else:
            if low <= short_px < high:
                return name
    return ranges[-1][0]


def find_label(label_dir: Path, stem: str) -> Path | None:
    p = label_dir / f"{stem}.txt"
    return p if p.is_file() else None


def _copy_or_link(src: Path, dst: Path, copy_mode: str):
    if dst.exists():
        return
    if copy_mode == "hardlink":
        try:
            dst.hardlink_to(src)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def split_dataset_by_box_short_side(
    img_dir: str | Path,
    label_dir: str | Path,
    out_dir: str | Path,
    thresholds: list[int | float],
    target_long_edge: int | float = 1280,
    short_mode: str = "mode",
    copy_mode: str = "copy",
    skip_empty_label: bool = True,
):
    """
    :param target_long_edge: 统一换算短边时的目标长边分辨率。
                             先把原图等比例缩放到该长边，再计算 box 短边像素；
                             传 None 则按原图像素尺寸计算。
    """
    img_dir = Path(img_dir)
    label_dir = Path(label_dir)
    out_dir = Path(out_dir)
    ranges = build_bin_ranges(thresholds)

    print("分档规则:")
    for name, low, high in ranges:
        if low is None:
            print(f"  [{name}]  short < {high}")
        elif high is None:
            print(f"  [{name}]  short >= {low}")
        else:
            print(f"  [{name}]  {low} <= short < {high}")
    if target_long_edge is None:
        print("短边换算分辨率: 原图像素（不缩放）")
    else:
        print(f"短边换算分辨率: 统一缩放到长边 {target_long_edge} 像素后再计算")
    print(f"短边汇总方式: {short_mode}")

    for name, _, _ in ranges:
        (out_dir / name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / name / "labels").mkdir(parents=True, exist_ok=True)
    (out_dir / "_no_box" / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "_no_box" / "labels").mkdir(parents=True, exist_ok=True)

    img_paths = [
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]

    counts = {name: 0 for name, _, _ in ranges}
    counts["_no_box"] = 0
    failed = 0

    def place(src_img: Path, src_lbl: Path | None, bin_name: str):
        dst_img = out_dir / bin_name / "images" / src_img.name
        _copy_or_link(src_img, dst_img, copy_mode)
        if src_lbl is not None and src_lbl.is_file():
            dst_lbl = out_dir / bin_name / "labels" / src_lbl.name
            _copy_or_link(src_lbl, dst_lbl, copy_mode)

    for img_path in tqdm(img_paths, desc="划分中", unit="张"):
        label_path = find_label(label_dir, img_path.stem)
        try:
            with Image.open(img_path) as im:
                orig_w, orig_h = im.size
        except Exception as e:
            print(f"读图失败 {img_path}: {e}")
            failed += 1
            continue

        scaled_w, scaled_h = scaled_size_by_long_edge(orig_w, orig_h, target_long_edge)
        boxes = read_yolo_boxes(label_path) if label_path else []
        shorts = box_short_sides_px(boxes, scaled_w, scaled_h)
        short_px = summarize_short(shorts, mode=short_mode)

        if short_px is None:
            if skip_empty_label:
                place(img_path, label_path, "_no_box")
                counts["_no_box"] += 1
            else:
                failed += 1
            continue

        bin_name = assign_bin_name(short_px, ranges)
        place(img_path, label_path, bin_name)
        counts[bin_name] += 1

    print("\n完成统计:")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"  failed: {failed}")
    print(f"输出目录: {out_dir}")


'''
python 制造目标数据\split_dataset_by_box_short_side.py
'''

def main():
    img_dir = fr"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/dataset_RGBship20261030/iShip-1V2/val/images/"
    label_dir = img_dir.replace("images", "labels")
    out_dir = fr"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/dataset_RGBship20261030/iShip-1V2_val_spliteby_short"

    # 统一换算短边时的目标长边（与统计脚本一致）；None 表示按原图像素
    target_long_edge = 960

    # 可自定义任意阈值；例如 [100, 150, 200, 600, 900]
    thresholds = [21, 42, 84, 168,]
    # thresholds = [100, 150, 200, 600, 900]

    # 多目标图用哪个短边代表整图: "mode"(众数) | "min" | "max" | "median"
    short_mode = "mode"

    split_dataset_by_box_short_side(
        img_dir=img_dir,
        label_dir=label_dir,
        out_dir=out_dir,
        thresholds=thresholds,
        target_long_edge=target_long_edge,
        short_mode=short_mode,
        copy_mode="copy",
        skip_empty_label=True,
    )




if __name__ == "__main__":
    main()