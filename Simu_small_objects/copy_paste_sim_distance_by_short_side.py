"""
用 YOLO 标签抠目标，外扩裁剪后按短边缩放到指定像素，copy-paste 到背景图，
用于测试检测模型对不同像素尺寸目标的识别下限（模拟不同距离）。

流程概览:
  1. 读取源图 + YOLO 标签 (class cx cy w h，归一化)
  2. 将每个目标框向外放大 EXPAND_RATIO（默认 50%，即宽高变为原来的 1.5 倍）
  3. 按外扩后的区域从原图抠出 patch（带一点上下文）
  4. 按「原始 GT 框短边」缩放到指定像素尺寸 target_short
  5. 将缩放后的 patch 随机粘贴到背景图上
  6. 写出合成图 + 对应 YOLO 标签（标签对应缩放后的原始目标框，而非外扩整块）

生成模式 GEN_MODE:
  - "per_bg": 每个短边尺寸 × 每张背景各生成一张；目标有放回随机抽取（原逻辑）
  - "exhaust_objs": 每个短边尺寸下用尽所有源目标；背景可随机多次复用
  - "fixed_count": 人为指定各短边尺寸下目标总个数；源目标与背景均可随机复用

依赖: opencv-python, numpy, tqdm
"""

# from nt import replace
import os
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ===================== 配置（按需修改） =====================
# 生成模式:
#   "per_bg"       — 按背景遍历，目标有放回随机抽（原逻辑）
#   "exhaust_objs" — 用尽所有源目标，背景随机复用
#   "fixed_count"  — 人为指定各短边尺寸下目标总个数，源目标/背景均可随机复用
GEN_MODE = "per_bg"
GEN_MODE = "fixed_count"

# 仅 fixed_count 模式有效：每种短边像素尺寸下要生成的目标总个数（不是图片张数）
# int: 所有尺寸共用；list: 与 TARGET_SHORT_SIDES 一一对应；dict: {短边: 目标个数}
# TOTAL_OBJS = 100
# TOTAL_OBJS = [5000, 8000, 6000,3000,2500,2000]   # train
# TOTAL_OBJS = [1500, 2600, 1800,900,750,600]  # val 
TOTAL_OBJS = { 9: 3500,10: 6000, 11:5000,15:2000,20:2000}
# TOTAL_OBJS = {9: 1160,10: 2000, 11:1700,15:670,20:670}

# 源目标数据：含目标的图像与同名 YOLO txt
IMG_DIR = "/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/simulate_trainData/train_balloon/images/"
# IMG_DIR = "/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/balloon_imgs/images/"
LABEL_DIR = IMG_DIR.replace('images',"labels")

# 背景图目录：建议使用无目标或接近真实场景的干净背景
BG_DIR=FR'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/simulate_trainData/train_background960/'
# BG_DIR = fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/background_960'

# 输出目录  
OUT_IMG_DIR = fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/simulate_trainData/sim20261203/train/images'
# OUT_IMG_DIR=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/simData_luls02_ext05/images'
OUT_LABEL_DIR = OUT_IMG_DIR.replace('images','labels')

# 要模拟的短边像素尺寸列表（不同“距离”）
# 短边越小 ≈ 目标越远；可按模型输入分辨率调整范围
# TARGET_SHORT_SIDES = [8,10,12,20,25,30,]
# TARGET_SHORT_SIDES = [9,15]
TARGET_SHORT_SIDES = [9,10,11,15,20,]

# 框向外放大比例：0.5 表示宽高各变为原来的 1.5 倍（中心不变）
EXPAND_RATIO = 1

# 每张合成图粘贴几个目标（测最小可识别尺寸时建议先用 1，避免互相干扰）
# int 或单元素列表: 每张图目标数固定；多元素列表: 每张图从中随机取一个
OBJS_PER_IMAGE = 5
OBJS_PER_IMAGE = [ 3, 5,7,9]

# 随机放置最大尝试次数（避免与已放置框重叠时反复采样）
MAX_TRY_PLACE = 5

# 多目标时是否允许框重叠
ALLOW_OVERLAP = False

# 是否开启融合过渡（多尺度拉普拉斯融合 + 统计对齐）
USE_BLENDING = True
# 融合强度 (0.0 ~ 1.0)：0.0 表示完全不融合（硬贴），1.0 表示完全按背景对齐
# 建议 0.3~0.7 之间，既有过渡又不至于让目标消失
BLENDING_STRENGTH = 0.4

# 支持的图像后缀
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# 随机种子，便于复现
SEED = 42
# ============================================================


def list_images(folder):
    """列出目录下所有支持后缀的图像，按文件名排序。"""
    return sorted(
        p for p in Path(folder).iterdir()
        if p.suffix.lower() in IMG_EXTS
    )


def read_yolo_labels(txt_path):
    """
    读取 YOLO 标签文件。

    每行格式: class cx cy w h（均为相对整图宽高的归一化值，范围约 [0,1]）
    返回: [(cls, cx, cy, w, h), ...]
    """
    labels = []
    if not Path(txt_path).exists():
        return labels
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            labels.append((cls, cx, cy, w, h))
    return labels


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    """
    YOLO 归一化中心框 -> 像素绝对坐标 (xmin, ymin, xmax, ymax)。

    cx, cy, w, h 是相对宽高的比例；返回值为浮点像素坐标。
    """
    xmin = (cx - w / 2.0) * img_w
    ymin = (cy - h / 2.0) * img_h
    xmax = (cx + w / 2.0) * img_w
    ymax = (cy + h / 2.0) * img_h
    return xmin, ymin, xmax, ymax


def xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    """
    像素绝对坐标 (xmin, ymin, xmax, ymax) -> YOLO 归一化 (cx, cy, w, h)。
    """
    bw = max(0.0, xmax - xmin)
    bh = max(0.0, ymax - ymin)
    cx = xmin + bw / 2.0
    cy = ymin + bh / 2.0
    return cx / img_w, cy / img_h, bw / img_w, bh / img_h


def expand_xyxy(xmin, ymin, xmax, ymax, img_w, img_h, ratio=0.5):
    """
    将框向外放大 ratio（默认 0.5 = 向外放大 50%）。

    规则:
      - 框中心不变
      - 新宽 = 旧宽 * (1 + ratio)，新高同理
      - 结果 clamp 到图像边界内，避免越界

    注意: 贴边目标外扩后实际放大比例可能略小于设定值。
    """
    bw = xmax - xmin
    bh = ymax - ymin
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    nw = bw * (1.0 + ratio)
    nh = bh * (1.0 + ratio)
    nx1 = max(0.0, cx - nw / 2.0)
    ny1 = max(0.0, cy - nh / 2.0)
    nx2 = min(float(img_w), cx + nw / 2.0)
    ny2 = min(float(img_h), cy + nh / 2.0)
    return nx1, ny1, nx2, ny2


def boxes_overlap(a, b):
    """判断两个轴对齐矩形是否相交（边界相接不算重叠）。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def crop_object(img, label, expand_ratio=0.5):
    """
    根据一条 YOLO 标签从原图抠出目标。

    步骤:
      1. 将归一化框转为像素 xyxy
      2. 按 expand_ratio 外扩后裁剪 patch
      3. 记录「原始目标框」在 patch 坐标系中的位置（后续缩放/贴图/写标签都用它）

    返回:
      (patch, obj_box_in_patch, cls)
        - patch: 外扩后裁剪的 BGR 图像块
        - obj_box_in_patch: 原 GT 框在 patch 内的 (x1,y1,x2,y2)
        - cls: 类别 id
      失败时返回 None（框过小、裁剪为空等）
    """
    h, w = img.shape[:2]
    cls, cx, cy, bw, bh = label
    x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)

    # 原框过小则跳过，避免无意义噪声
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    # 外扩后的裁剪区域
    ex1, ey1, ex2, ey2 = expand_xyxy(x1, y1, x2, y2, w, h, expand_ratio)
    ix1, iy1, ix2, iy2 = map(int, map(round, (ex1, ey1, ex2, ey2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    patch = img[iy1:iy2, ix1:ix2].copy()
    if patch.size == 0:
        return None

    # 将原目标框从整图坐标映射到 patch 局部坐标
    obj_box = (x1 - ix1, y1 - iy1, x2 - ix1, y2 - iy1)
    return patch, obj_box, cls


def scale_patch_by_obj_short_side(patch, obj_box, target_short):
    """
    按「原始目标框短边」缩放到 target_short 像素，整块外扩 patch 同步缩放。

    这样做的目的:
      - 标签里目标短边 ≈ target_short，便于按像素尺寸评估检出能力
      - 外扩上下文随目标等比缩放，贴图时边缘更自然一些

    插值策略:
      - 缩小 (scale < 1): INTER_AREA，更抗锯齿
      - 放大 (scale >= 1): INTER_LINEAR

    返回:
      scaled_patch, scaled_obj_box
    """
    ox1, oy1, ox2, oy2 = obj_box
    ow = max(1e-6, ox2 - ox1)
    oh = max(1e-6, oy2 - oy1)
    short = min(ow, oh)
    scale = target_short / short

    ph, pw = patch.shape[:2]
    new_w = max(1, int(round(pw * scale)))
    new_h = max(1, int(round(ph * scale)))

    # INTER_AREA：缩小首选，失真/混叠最小；INTER_LANCZOS4：较清晰但可能振铃，更锐偶发伪影，更慢；
    # INTER_CUBIC：适合放大；INTER_LINEAR 默认，缩小效果差；  INTER_NEAREST：块状感强，效果最差
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(patch, (new_w, new_h), interpolation=interp)

    # 原目标框坐标同步乘以同一缩放系数
    sox1 = ox1 * scale
    soy1 = oy1 * scale
    sox2 = ox2 * scale
    soy2 = oy2 * scale
    return scaled, (sox1, soy1, sox2, soy2)


def align_stats(src_crop, dst_bg_roi, strength=0.5):
    """
    带强度的背景域对齐。
    strength: 0.0 (保留原图) ~ 1.0 (完全对齐背景)
    """
    if strength <= 0: return src_crop
    
    src_crop_f = src_crop.astype(np.float32)
    dst_bg_roi_f = dst_bg_roi.astype(np.float32)
    res = src_crop_f.copy()

    for i in range(3):
        s_mean = np.mean(src_crop_f[:, :, i])
        s_std = np.std(src_crop_f[:, :, i])
        d_mean = np.mean(dst_bg_roi_f[:, :, i])
        d_std = np.std(dst_bg_roi_f[:, :, i])

        # 计算目标对齐值
        target_val = (src_crop_f[:, :, i] - s_mean) * (d_std / (s_std + 1e-6)) + d_mean
        # 按强度混合
        res[:, :, i] = src_crop_f[:, :, i] * (1.0 - strength) + target_val * strength

    return np.clip(res, 0, 255).astype(np.uint8)


def laplacian_pyramid_blending(img_fg, img_bg, mask, num_levels=2):
    """
    拉普拉斯金字塔融合。
    对于小目标，num_levels 建议设小（如 1 或 2）。
    """
    h, w = img_fg.shape[:2]
    
    # 确保尺寸是 2 的幂次方的倍数，方便 pyrDown/pyrUp
    # 这里简单处理：如果尺寸太小不足以做 num_levels 次下采样，则减小层数
    actual_levels = num_levels
    temp_h, temp_w = h, w
    for i in range(num_levels):
        if temp_h % 2 != 0 or temp_w % 2 != 0 or temp_h < 4 or temp_w < 4:
            actual_levels = i
            break
        temp_h //= 2
        temp_w //= 2

    if actual_levels == 0:
        # 退化为简单的 Alpha 混合
        m = mask.astype(np.float32) / 255.0
        if len(m.shape) == 2:
            m = cv2.merge([m] * 3)
        res = img_fg.astype(np.float32) * m + img_bg.astype(np.float32) * (1.0 - m)
        return np.clip(res, 0, 255).astype(np.uint8)

    # 1. 生成高斯金字塔
    G_fg = img_fg.astype(np.float32)
    G_bg = img_bg.astype(np.float32)
    G_mask = mask.astype(np.float32) / 255.0
    if len(G_mask.shape) == 2:
        G_mask = cv2.merge([G_mask] * 3)

    gp_fg = [G_fg]
    gp_bg = [G_bg]
    gp_mask = [G_mask]

    for i in range(actual_levels):
        G_fg = cv2.pyrDown(G_fg)
        G_bg = cv2.pyrDown(G_bg)
        G_mask = cv2.pyrDown(G_mask)
        gp_fg.append(G_fg)
        gp_bg.append(G_bg)
        gp_mask.append(G_mask)

    # 2. 生成拉普拉斯金字塔
    lp_fg = [gp_fg[actual_levels]]
    lp_bg = [gp_bg[actual_levels]]
    
    for i in range(actual_levels, 0, -1):
        size = (gp_fg[i-1].shape[1], gp_fg[i-1].shape[0])
        GE_fg = cv2.pyrUp(gp_fg[i], dstsize=size)
        GE_bg = cv2.pyrUp(gp_bg[i], dstsize=size)
        lp_fg.append(gp_fg[i-1] - GE_fg)
        lp_bg.append(gp_bg[i-1] - GE_bg)

    # 3. 在每一层进行融合
    LS = []
    for l_fg, l_bg, m in zip(lp_fg, lp_bg, gp_mask[::-1]):
        ls = l_fg * m + l_bg * (1.0 - m)
        LS.append(ls)

    # 4. 重建图像
    ls_result = LS[0]
    for i in range(1, actual_levels + 1):
        size = (LS[i].shape[1], LS[i].shape[0])
        ls_result = cv2.pyrUp(ls_result, dstsize=size)
        ls_result = cv2.add(ls_result, LS[i])

    return np.clip(ls_result, 0, 255).astype(np.uint8)


def paste_object(bg, patch, obj_box, placed_boxes, allow_overlap=False, max_try=50):
    """
    将缩放后的 patch 随机粘贴到背景图 bg 上（矩形硬贴，覆盖背景像素）。

    参数:
      bg: 背景图（会被原地修改）
      patch: 待粘贴图像块
      obj_box: 原目标框在 patch 内的坐标，用于换算最终标签框
      placed_boxes: 已放置目标的像素框列表，用于重叠检查
      allow_overlap: True 时允许与已放置框重叠
      max_try: 随机采样放置位置的最大次数

    返回:
      粘贴成功时返回原目标在背景上的像素框 (x1,y1,x2,y2)；
      放不下或多次尝试仍重叠则返回 None。
    """
    bh, bw = bg.shape[:2]
    ph, pw = patch.shape[:2]

    # patch 任一边不小于背景时无法完整放下
    if ph >= bh or pw >= bw:
        return None

    ox1, oy1, ox2, oy2 = obj_box

    for _ in range(max_try):
        # 保证 patch 完整落在背景内
        x0 = random.randint(0, bw - pw)
        y0 = random.randint(0, bh - ph)

        # 原目标框映射到背景坐标系
        fx1 = x0 + ox1
        fy1 = y0 + oy1
        fx2 = x0 + ox2
        fy2 = y0 + oy2

        # 数值安全：再裁到背景范围（理论上应已在内）
        fx1c = max(0.0, fx1)
        fy1c = max(0.0, fy1)
        fx2c = min(float(bw), fx2)
        fy2c = min(float(bh), fy2)
        if fx2c - fx1c < 1 or fy2c - fy1c < 1:
            continue

        final_box = (fx1c, fy1c, fx2c, fy2c)
        if (not allow_overlap) and any(boxes_overlap(final_box, b) for b in placed_boxes):
            continue

        if not USE_BLENDING:
            # 矩形 copy-paste：直接覆盖对应区域
            bg[y0:y0 + ph, x0:x0 + pw] = patch
        else:
            # 进阶融合处理
            roi = bg[y0:y0 + ph, x0:x0 + pw].copy()
            
            # 1. 带强度的统计对齐 (避免目标彻底同化)
            aligned_patch = align_stats(patch, roi, strength=BLENDING_STRENGTH)
            
            # 2. 生成带核心保护的软掩码
            # mask=255 表示前景，mask=0 表示背景
            mask = np.zeros((ph, pw), dtype=np.uint8)
            
            # 保护 obj_box 核心区域：在 obj_box 内部填充白色
            ox1, oy1, ox2, oy2 = map(int, map(round, obj_box))
            # 略微收缩 obj_box 边缘，从这里开始向 patch 边缘做过渡
            cv2.rectangle(mask, (ox1, oy1), (ox2, oy2), 255, -1)
            
            # 对核心区域外的边缘进行羽化
            # 羽化半径取决于外扩区域的大小
            blur_k = int(max(3, min(ph, pw) // 4))
            if blur_k % 2 == 0: blur_k += 1
            mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
            
            # 3. 多尺度拉普拉斯金字塔融合
            # 小目标 level 设为 1，中大目标设为 2
            n_levels = 3 if min(ph, pw) > 32 else 2
            blended = laplacian_pyramid_blending(aligned_patch, roi, mask, num_levels=n_levels)
            
            bg[y0:y0 + ph, x0:x0 + pw] = blended

        return final_box

    return None


def collect_objects(img_dir, label_dir, expand_ratio):
    """
    遍历源数据集，收集所有可粘贴目标。

    每个元素为 dict:
      {
        "patch": 外扩裁剪块,
        "obj_box": 原框在 patch 内坐标,
        "cls": 类别,
        "src": 来源文件名（便于排查）
      }
    """
    objects = []
    for img_path in tqdm(list_images(img_dir), desc="收集目标"):
        label_path = Path(label_dir) / (img_path.stem + ".txt")
        labels = read_yolo_labels(label_path)
        if not labels:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for lab in labels:
            out = crop_object(img, lab, expand_ratio)
            if out is None:
                continue
            patch, obj_box, cls = out
            objects.append({
                "patch": patch,
                "obj_box": obj_box,
                "cls": cls,
                "src": img_path.name,
            })
    return objects


def save_yolo_label(path, boxes, img_w, img_h):
    """
    将像素坐标框列表写成 YOLO txt。

    boxes: [(cls, x1, y1, x2, y2), ...]
    宽或高非法的框会被跳过。
    """
    lines = []
    for cls, x1, y1, x2, y2 in boxes:
        cx, cy, w, h = xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def sample_objs_per_image(objs_per_image):
    """
    解析本张图应粘贴的目标数。

    - int: 固定该数量
    - 单元素序列: 固定为该元素
    - 多元素序列: 从中随机选一个
    """
    if isinstance(objs_per_image, int):
        n = objs_per_image
    elif isinstance(objs_per_image, (list, tuple)):
        if not objs_per_image:
            raise ValueError("OBJS_PER_IMAGE 列表不能为空")
        n = objs_per_image[0] if len(objs_per_image) == 1 else random.choice(objs_per_image)
    else:
        raise TypeError(
            f"OBJS_PER_IMAGE 应为 int 或 list/tuple，当前类型: {type(objs_per_image)!r}"
        )
    n = int(n)
    if n < 1:
        raise ValueError(f"每张图目标数须 >= 1，当前: {n}")
    return n


def resolve_total_objs(total_objs, target_shorts):
    """
    将 TOTAL_OBJS 解析为与 target_shorts 等长的「目标总个数」列表。

    - int: 每个短边尺寸共用该目标总数
    - list/tuple: 与 target_shorts 一一对应
    - dict: 按短边像素值取个数，如 {8: 100, 10: 200}
    """
    if isinstance(total_objs, int):
        counts = [total_objs] * len(target_shorts)
    elif isinstance(total_objs, (list, tuple)):
        if len(total_objs) != len(target_shorts):
            raise ValueError(
                f"TOTAL_OBJS 列表长度 ({len(total_objs)}) 须与 "
                f"TARGET_SHORT_SIDES ({len(target_shorts)}) 一致"
            )
        counts = list(total_objs)
    elif isinstance(total_objs, dict):
        counts = []
        for s in target_shorts:
            if s not in total_objs and int(s) not in total_objs:
                raise ValueError(f"TOTAL_OBJS 字典缺少短边尺寸键: {s}")
            counts.append(total_objs.get(s, total_objs.get(int(s))))
    else:
        raise TypeError(
            f"TOTAL_OBJS 应为 int / list / dict，当前类型: {type(total_objs)!r}"
        )

    counts = [int(c) for c in counts]
    if any(c < 1 for c in counts):
        raise ValueError(f"TOTAL_OBJS 各档目标总数须 >= 1，当前: {counts}")
    return counts


def try_paste_obj(canvas, obj, short, out_boxes, allow_overlap=ALLOW_OVERLAP, max_try=MAX_TRY_PLACE):
    """
    将单个目标按 short 缩放后尝试粘贴到 canvas。

    成功返回 True 并向 out_boxes 追加 (cls, x1, y1, x2, y2)；失败返回 False。
    """
    H, W = canvas.shape[:2]
    scaled_patch, scaled_obj_box = scale_patch_by_obj_short_side(
        obj["patch"], obj["obj_box"], short
    )
    ph, pw = scaled_patch.shape[:2]
    if ph >= H or pw >= W:
        return False

    final_box = paste_object(
        canvas,
        scaled_patch,
        scaled_obj_box,
        [b[1:] for b in out_boxes],
        allow_overlap=allow_overlap,
        max_try=max_try,
    )
    if final_box is None:
        return False
    out_boxes.append((obj["cls"], *final_box))
    return True


def _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx):
    """写出一张合成图及其 YOLO 标签，返回下一序号。"""
    H, W = canvas.shape[:2]
    name = f"sim_s{short:03d}_{idx:06d}.jpg"
    img_out = Path(out_img_dir) / name
    lab_out = Path(out_label_dir) / (Path(name).stem + ".txt")
    cv2.imwrite(str(img_out), canvas)
    save_yolo_label(lab_out, out_boxes, W, H)
    return idx + 1


def generate_per_bg(objects, backgrounds, out_img_dir, out_label_dir, target_shorts, objs_per_image):
    """
    原逻辑: 每个短边尺寸 × 每张背景各尝试一张；目标有放回 random.choice。
    """
    idx = 0
    for short in target_shorts:
        for bg_path in tqdm(backgrounds, desc=f"[per_bg] 短边={short}px"):
            bg = cv2.imread(str(bg_path))
            if bg is None:
                continue
            canvas = bg.copy()
            out_boxes = []
            n_paste = sample_objs_per_image(objs_per_image)

            for _ in range(n_paste):
                obj = random.choice(objects)
                try_paste_obj(canvas, obj, short, out_boxes)

            if not out_boxes:
                continue
            idx = _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx)

    return idx


def generate_exhaust_objs(objects, backgrounds, out_img_dir, out_label_dir, target_shorts, objs_per_image):
    """
    用尽源目标: 每个短边尺寸下打乱后依次消费全部目标；背景 random.choice 可复用。

    放置失败的目标仍计为已消费（避免死循环），并计入 skipped。
    """
    idx = 0
    for short in target_shorts:
        pool = objects[:]
        random.shuffle(pool)
        i = 0
        skipped = 0
        n = len(pool)
        pbar = tqdm(total=n, desc=f"[exhaust] 短边={short}px")

        bg_fail = 0
        while i < n:
            bg_path = random.choice(backgrounds)
            bg = cv2.imread(str(bg_path))
            if bg is None:
                bg_fail += 1
                if bg_fail > len(backgrounds) * 3:
                    raise RuntimeError("多次无法读取背景图，请检查 BG_DIR。")
                continue
            bg_fail = 0
            canvas = bg.copy()
            out_boxes = []
            n_paste = sample_objs_per_image(objs_per_image)

            while len(out_boxes) < n_paste and i < n:
                obj = pool[i]
                i += 1
                pbar.update(1)
                if not try_paste_obj(canvas, obj, short, out_boxes):
                    skipped += 1

            if not out_boxes:
                continue
            idx = _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx)

        pbar.close()
        used = n - skipped
        print(f"  短边={short}px: 源目标 {n}, 成功粘贴 {used}, 跳过 {skipped}")

    return idx


def generate_fixed_count(
    objects, backgrounds, out_img_dir, out_label_dir, target_shorts, objs_per_image, total_objs
):
    """
    人为指定目标总数: 每个短边尺寸下成功粘贴的目标个数达到 TOTAL_OBJS；
    源目标与背景均 random.choice 有放回复用。图片张数由总数与 OBJS_PER_IMAGE 共同决定。
    """
    counts = resolve_total_objs(total_objs, target_shorts)
    print("  各短边目标总数: " + ", ".join(f"{s}px→{c}" for s, c in zip(target_shorts, counts)))

    idx = 0
    for short, n_need in zip(target_shorts, counts):
        placed = 0
        bg_fail = 0
        empty_fail = 0
        pbar = tqdm(total=n_need, desc=f"[fixed] 短边={short}px")

        while placed < n_need:
            bg_path = random.choice(backgrounds)
            bg = cv2.imread(str(bg_path))
            if bg is None:
                bg_fail += 1
                if bg_fail > len(backgrounds) * 3:
                    raise RuntimeError("多次无法读取背景图，请检查 BG_DIR。")
                continue
            bg_fail = 0

            canvas = bg.copy()
            out_boxes = []
            remain = n_need - placed
            n_paste = min(sample_objs_per_image(objs_per_image), remain)

            for _ in range(n_paste):
                if len(out_boxes) >= remain:
                    break
                obj = random.choice(objects)
                try_paste_obj(canvas, obj, short, out_boxes)

            if not out_boxes:
                empty_fail += 1
                if empty_fail > max(100, n_need * 5):
                    raise RuntimeError(
                        f"短边={short}px 连续无法贴上任何目标，请检查尺寸/背景分辨率。"
                    )
                continue
            empty_fail = 0

            idx = _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx)
            placed += len(out_boxes)
            pbar.n = placed
            pbar.refresh()

        pbar.close()
        print(f"  短边={short}px: 目标总数 {placed}")

    return idx


def generate(
    img_dir=IMG_DIR,
    label_dir=LABEL_DIR,
    bg_dir=BG_DIR,
    out_img_dir=OUT_IMG_DIR,
    out_label_dir=OUT_LABEL_DIR,
    target_shorts=None,
    expand_ratio=EXPAND_RATIO,
    objs_per_image=OBJS_PER_IMAGE,
    gen_mode=GEN_MODE,
    total_objs=None,
):
    """
    主流程: 收集目标 -> 按短边尺寸列表合成 -> 保存图像与标签。

    gen_mode:
      - "per_bg": 按背景遍历，目标有放回随机抽
      - "exhaust_objs": 用尽所有源目标，背景随机复用
      - "fixed_count": 人为指定各短边目标总数，源目标/背景均可随机复用

    objs_per_image:
      - int / 单元素列表: 每张图目标数固定
      - 多元素列表: 每张图从中随机取一个

    total_objs (仅 fixed_count):
      - int: 各短边共用目标总数
      - list: 与 target_shorts 一一对应
      - dict: {短边: 目标个数}

    输出文件名示例: sim_s008_000123.jpg
      - s008 表示目标短边约 8 像素
      - 000123 为全局递增序号
    """
    if target_shorts is None:
        target_shorts = TARGET_SHORT_SIDES
    if total_objs is None:
        total_objs = TOTAL_OBJS

    valid_modes = ("per_bg", "exhaust_objs", "fixed_count")
    if gen_mode not in valid_modes:
        raise ValueError(f"未知 GEN_MODE={gen_mode!r}，可选: {valid_modes}")

    random.seed(SEED)
    np.random.seed(SEED)

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)

    objects = collect_objects(img_dir, label_dir, expand_ratio)
    backgrounds = list_images(bg_dir)
    if not objects:
        raise RuntimeError("未收集到任何目标，请检查图像/标签路径。")
    if not backgrounds:
        raise RuntimeError("背景目录为空。")

    print(f"模式: {gen_mode}, 目标数: {len(objects)}, 背景数: {len(backgrounds)}")

    if gen_mode == "per_bg":
        idx = generate_per_bg(
            objects, backgrounds, out_img_dir, out_label_dir, target_shorts, objs_per_image
        )
    elif gen_mode == "exhaust_objs":
        idx = generate_exhaust_objs(
            objects, backgrounds, out_img_dir, out_label_dir, target_shorts, objs_per_image
        )
    else:
        idx = generate_fixed_count(
            objects, backgrounds, out_img_dir, out_label_dir,
            target_shorts, objs_per_image, total_objs,
        )

    print(f"完成，共生成 {idx} 张。输出: {out_img_dir}")


if __name__ == "__main__":
    # 使用前请先修改文件顶部的路径、TARGET_SHORT_SIDES、GEN_MODE、TOTAL_OBJS 等配置
    generate()
