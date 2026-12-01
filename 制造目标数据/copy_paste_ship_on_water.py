"""
船目标 copy-paste 到背景水面区域
================================================================================
使用说明（推荐阅读顺序）
================================================================================
1) 修改顶部路径:
     IMG_DIR / LABEL_DIR  — 船图 + YOLO 标签
     BG_DIR               — 仅背景图即可（无需自备水面 mask）
     OUT_IMG_DIR          — 合成图输出
     SAVE_WATER_MASK_DIR  — 建议先打开，检查水面分割 overlay

2) 选择水面分割后端 WATER_MASK_BACKEND（三选一）:
     "yolo26_sem_ade20k"  — 【默认推荐】YOLO26 ADE20K 语义分割官方权重
                            权重示例: yolo26m-sem-ade20k.pt
                            注意: 不要用 yolo26*-seg.pt（COCO 实例分割无 water 类）
                                  也不要用 yolo26*-sem.pt（Cityscapes 无海域类）
                            依赖: pip install -U ultralytics
                            首次运行会自动下载权重。

     "sam3"               — Meta SAM3 文本提示分割水域（开放词汇，海面往往更准）
                            提示词: SAM3_TEXT_PROMPTS，如 ("water","sea","ocean")
                            【推荐】本地已有 weights/sam3.pt 时用 SAM3_IMPL="official"
                              （官方仓库 API，直接 load .pt，不会再去 HuggingFace 下载）
                            可选 SAM3_IMPL="transformers"：需 HF 目录格式权重
                              （config.json + 分片 safetensors，不能直接读 sam3.pt）
                            官方包导入：pip install -e <sam3仓库>，或设 SAM3_REPO_DIR
                            显存占用较大，建议先预取 mask 再合成。

     "cv"                 — 传统 CV（地平线 + HSV/纹理投票 + 可选 GrabCut）
                            无额外深度学习依赖，但精度通常不如上面两种。

3) 建议工作流:
     a. WATER_MASK_BACKEND 设好，SAVE_WATER_MASK_DIR 指向可写目录
     b. 先跑一遍预取（generate 默认 prefetch_masks=True），看 *_overlay.jpg
     c. 满意后再大批量 copy-paste；已有 *_mask.png 时可开
        REUSE_SAVED_WATER_MASK=True 跳过重复推理

4) 流程概览:
     读船图+标签 → crop/缩放 → 从背景估计水面 mask → 仅在水面采样粘贴
     → 写出合成图 + YOLO 标签

依赖（按后端）:
  公共: opencv-python, numpy, tqdm
  yolo26_sem_ade20k: ultralytics (YOLO26)
  sam3: transformers(+torch) 或 facebookresearch/sam3
================================================================================
"""

import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ===================== 配置（按需修改） =====================
# 生成模式:
#   "per_bg"       — 按背景遍历，目标有放回随机抽
#   "exhaust_objs" — 用尽所有源目标，背景随机复用
#   "fixed_count"  — 人为指定各短边尺寸下目标总个数
GEN_MODE = "fixed_count"
GEN_MODE = "per_bg"

# 仅 fixed_count: int / list(与短边一一对应) / dict{短边: 个数}
TOTAL_OBJS = {8: 800, 9: 1200, 10: 3200, 12: 2000, 15: 1200, 20: 800}

# 源目标：船图 + 同名 YOLO txt
IMG_DIR = "/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/simulate_smallObject/train_object/images/"
IMG_DIR=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/balloon_imgs/images/'
LABEL_DIR = IMG_DIR.replace("images", "labels")

# 背景图（只需提供这个；水面 mask 由脚本自动从背景估计）
BG_DIR = "/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/simulate_smallObject/train_background960/"
BG_DIR=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/background_960/'
# 水面 mask 缓存/可视化目录（写 *_mask.png 与 *_overlay.jpg）；None 表示不落盘
SAVE_WATER_MASK_DIR = None
SAVE_WATER_MASK_DIR = BG_DIR.rstrip("/").rstrip("\\") + "_mask"

# 若 SAVE_WATER_MASK_DIR 中已有同名 *_mask.png，则直接复用，跳过模型推理
REUSE_SAVED_WATER_MASK = True

# 输出
OUT_IMG_DIR ="/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/test_balloon_onBG/images"
OUT_LABEL_DIR = OUT_IMG_DIR.replace("images", "labels")

TARGET_SHORT_SIDES = [8, 9, 10, 12, 15, 20]

# 框外扩比例（0=不外扩）；中心不变，宽高变为 (1+ratio) 倍
EXPAND_RATIO = 0.1

# 每张图粘贴目标数: int 固定；多元素 list 则每张随机选一个
OBJS_PER_IMAGE = [3, 5,7 ]

MAX_TRY_PLACE = 20
ALLOW_OVERLAP = False

# ----- 水面约束（粘贴采样） -----
# "obj_center": 目标框中心在水面（推荐）
# "obj_box":    整个目标框区域都在水面
# "patch":      整个粘贴块都在水面（最严）
WATER_CONSTRAINT = "patch"

# 对水面 mask 腐蚀像素，避免贴到岸边
MASK_ERODE_PX = 8

# =====================================================================
# 水面分割后端（核心配置）
# ---------------------------------------------------------------------
# "yolo26_sem_ade20k" | "sam3" | "cv"
# 海面场景优先试 sam3；已有 ultralytics/YOLO26 环境用 yolo26_sem_ade20k 
# =====================================================================
WATER_MASK_BACKEND = "yolo26_sem_ade20k"
WATER_MASK_BACKEND = "sam3"

# 权重目录：默认放在本脚本同级的 weights/ 下（安装脚本会下载到此处）
_SCRIPT_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = _SCRIPT_DIR / "weights"

# ----- YOLO26 ADE20K 语义分割 -----
# 必须用 *-sem-ade20k.pt（含 water/sea/river/lake）
# 错误示例: yolo26n-seg.pt（COCO 实例分割）、yolo26n-sem.pt（Cityscapes）
# 本地默认路径: 制造目标数据/weights/yolo26m-sem-ade20k.pt
YOLO26_SEM_WEIGHTS = str(WEIGHTS_DIR / "yolo26m-sem-ade20k.pt")
YOLO26_SEM_IMGSZ = 960          # 与背景分辨率接近更佳
YOLO26_SEM_DEVICE = None        # None=自动；或 "0" / "cpu"
# 按类名匹配水域（大小写不敏感；会与 model.names 求交）
YOLO26_WATER_CLASS_NAMES = (
    "water", "sea", "river", "lake", "waterfall", "swimming pool",
)

# ----- SAM3 文本提示分割 -----
# "official":     facebookresearch/sam3，直接加载本地 sam3.pt（本机已有权重时首选）
# "transformers": HuggingFace transformers.Sam3Model（需 HF 目录格式，不能读 .pt）
# "auto":         有本地 .pt → official；否则有 HF 目录 → transformers；再否则 transformers+HF_ID
# 本地已有 weights/sam3.pt 时固定用官方推理；不要用 transformers 读 .pt
SAM3_IMPL = "official"
SAM3_HF_ID = "facebook/sam3"
# 本地单文件权重（官方 impl 使用；存在则优先，且 load_from_HF=False）
SAM3_CHECKPOINT = str(WEIGHTS_DIR / "sam3.pt")
# 本地 HF 目录（transformers impl 使用；huggingface 下载后可软链/拷贝到此处）
SAM3_LOCAL_DIR = str(WEIGHTS_DIR / "sam3")
# 官方 sam3 源码根目录（含 sam3/ 包与 assets/bpe_*.gz）。
# 推荐: cd <该目录> && pip install -e .   （当前 any 环境已可 import 时可不依赖 path 注入）
# 例: "/home/gaoping/00_need_to_Do/Sam3_linux"
SAM3_REPO_DIR = os.environ.get("SAM3_REPO_DIR", "/home/gaoping/00_need_to_Do/Sam3_linux")
SAM3_DEVICE = None              # None=自动 cuda/cpu
SAM3_TEXT_PROMPTS = ("water", "sea", "ocean")  # 短名词；多提示结果取并集
SAM3_SCORE_THRESHOLD = 0.5
SAM3_MASK_THRESHOLD = 0.5  # 仅 transformers 后处理使用；official 用 processor 内 0.5

# DL(sam3/yolo26) 失败时是否回退到传统 CV。
# False：只打印错误，返回空 mask（该背景会被跳过），不静默用 CV 兜底。
DL_FALLBACK_TO_CV = False

# ----- 传统 CV 参数（backend="cv" 或 DL 回退时使用） -----
HORIZON_SEARCH_Y = (0.15, 0.75)
WATER_VOTE_THRESH = 2
TEXTURE_WIN = 31
TEXTURE_PERCENTILE = 40
BLUE_MARGIN = 8
AUTO_H_RANGES = ((70, 140), (90, 150))
AUTO_S_MAX_FOR_GRAY = 60
AUTO_S_MIN_FOR_COLOR = 15
AUTO_V_RANGE = (25, 245)
AUTO_MORPH_KSIZE = 9
AUTO_MIN_COMPONENT_RATIO = 0.03
USE_GRABCUT_REFINE = True
GRABCUT_ITERS = 3
# 地平线以上强制去掉（CV 建议 True；DL 通常可 False，由模型自己区分天空/水面）
FORCE_BELOW_HORIZON = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEED = 42

# 进程内缓存：同一背景多次复用时不重复算 mask
_WATER_MASK_CACHE = {}
# 懒加载模型单例
_YOLO26_SEM_MODEL = None
_YOLO26_WATER_IDS = None
_SAM3_BUNDLE = None  # (impl_name, model_or_processor_bundle)
# ============================================================


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def read_yolo_labels(txt_path):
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
    xmin = (cx - w / 2.0) * img_w
    ymin = (cy - h / 2.0) * img_h
    xmax = (cx + w / 2.0) * img_w
    ymax = (cy + h / 2.0) * img_h
    return xmin, ymin, xmax, ymax


def xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    bw = max(0.0, xmax - xmin)
    bh = max(0.0, ymax - ymin)
    cx = xmin + bw / 2.0
    cy = ymin + bh / 2.0
    return cx / img_w, cy / img_h, bw / img_w, bh / img_h


def expand_xyxy(xmin, ymin, xmax, ymax, img_w, img_h, ratio=0.5):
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
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def crop_object(img, label, expand_ratio=0.0):
    """
    阶段1-抠船：YOLO 归一化框 → 像素框 →（可选外扩）裁剪 patch。

    返回:
      patch   — 外扩后裁下的图像块
      obj_box — 「原始 GT 框」在 patch 局部坐标（写标签用它，不用外扩整块）
      cls     — 类别 id
    """
    h, w = img.shape[:2]
    cls, cx, cy, bw, bh = label
    # 归一化中心框 → 像素 xyxy
    x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    # 外扩仅影响裁剪区域；GT 框本身不变
    ex1, ey1, ex2, ey2 = expand_xyxy(x1, y1, x2, y2, w, h, expand_ratio)
    ix1, iy1, ix2, iy2 = map(int, map(round, (ex1, ey1, ex2, ey2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    patch = img[iy1:iy2, ix1:ix2].copy()
    if patch.size == 0:
        return None

    # 把原 GT 从整图坐标映射到 patch 内坐标，后续缩放/贴图/写标签都跟这个走
    obj_box = (x1 - ix1, y1 - iy1, x2 - ix1, y2 - iy1)
    return patch, obj_box, cls


def scale_patch_by_obj_short_side(patch, obj_box, target_short):
    """
    阶段3-缩放：按「原 GT 框短边」缩放到 target_short 像素。

    整块 patch（含外扩上下文）等比缩放；obj_box 同步乘 scale，
    保证标签里目标短边 ≈ target_short（模拟不同距离）。
    """
    ox1, oy1, ox2, oy2 = obj_box
    ow = max(1e-6, ox2 - ox1)
    oh = max(1e-6, oy2 - oy1)
    short = min(ow, oh)
    scale = target_short / short

    ph, pw = patch.shape[:2]
    new_w = max(1, int(round(pw * scale)))
    new_h = max(1, int(round(ph * scale)))
    # 缩小用 AREA 更抗锯齿；放大用 LINEAR
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(patch, (new_w, new_h), interpolation=interp)

    return scaled, (ox1 * scale, oy1 * scale, ox2 * scale, oy2 * scale)


# -------------------- 水面 mask（仅从背景图自动估计） --------------------

def estimate_horizon_y(bg):
    """
    估计地平线行号：在竖直方向找「颜色/亮度突变」最强的行。
    海天背景通常天空在上、水面在下；找不到时退回图像中部偏上。
    """
    H, W = bg.shape[:2]
    y0 = int(H * HORIZON_SEARCH_Y[0])
    y1 = int(H * HORIZON_SEARCH_Y[1])
    y0 = max(1, min(y0, H - 2))
    y1 = max(y0 + 2, min(y1, H - 1))

    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 每行均值，再对行差分找突变
    row_mean = gray.mean(axis=1)
    # 平滑后差分，抑制噪声
    k = max(5, (H // 80) | 1)
    row_s = cv2.GaussianBlur(row_mean.reshape(-1, 1), (1, k), 0).ravel()
    diff = np.abs(np.diff(row_s))
    # 只在搜索带内取最大
    band = diff[y0:y1]
    if band.size == 0 or float(band.max()) < 1e-3:
        return int(H * 0.40)

    # 也结合水平边缘密度（地平线附近水平边较多）
    edges = cv2.Canny(bg, 50, 150)
    horiz = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    horiz = np.abs(horiz)
    edge_row = edges.mean(axis=1).astype(np.float32)
    sob_row = horiz.mean(axis=1)
    score = diff.copy()
    score[y0:y1] = (
        0.5 * (band / (band.max() + 1e-6))
        + 0.3 * (edge_row[y0:y1] / (edge_row[y0:y1].max() + 1e-6))
        + 0.2 * (sob_row[y0:y1] / (sob_row[y0:y1].max() + 1e-6))
    )
    hy = int(y0 + np.argmax(score[y0:y1]))
    return hy


def _hue_water_like(h, s, v):
    """HSV 水色：彩色蓝绿 或 低饱和灰蓝区域。"""
    v0, v1 = AUTO_V_RANGE
    in_v = (v >= v0) & (v <= v1)
    hue_ok = np.zeros(h.shape, dtype=bool)
    for a, b in AUTO_H_RANGES:
        hue_ok |= (h >= a) & (h <= b)
    color_water = hue_ok & (s >= AUTO_S_MIN_FOR_COLOR) & in_v
    gray_water = hue_ok & (s <= AUTO_S_MAX_FOR_GRAY) & in_v
    # 阴天海面可能几乎无色相：低饱和 + 中等亮度也算候选（靠位置/纹理再筛）
    dull = (s <= AUTO_S_MAX_FOR_GRAY) & in_v & (v >= 40) & (v <= 200)
    return color_water | gray_water | dull


def _texture_smooth_mask(bg):
    """低局部纹理能量 = 开阔水面/天空更平滑。"""
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = max(5, int(TEXTURE_WIN) | 1)
    mean = cv2.blur(gray, (win, win))
    energy = cv2.blur((gray - mean) ** 2, (win, win))
    thr = np.percentile(energy, TEXTURE_PERCENTILE)
    return energy <= thr


def _keep_large_components(mask, min_ratio=None):
    if min_ratio is None:
        min_ratio = AUTO_MIN_COMPONENT_RATIO
    bin01 = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bin01, 8)
    if n <= 1:
        return mask
    H, W = mask.shape
    min_area = max(64, int(H * W * min_ratio))
    kept = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            kept[labels == i] = 255
    return kept


def _grabcut_refine(bg, init_mask, horizon_y):
    """
    用粗 mask 作 GrabCut 种子精修水面边界。
    明显水面=GC_FGD，明显非水=GC_BGD，其余=GC_PR_*。
    """
    H, W = bg.shape[:2]
    gc = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)

    # 地平线以上：确定背景
    if FORCE_BELOW_HORIZON:
        gc[: max(0, horizon_y), :] = cv2.GC_BGD

    water = init_mask > 0
    # 腐蚀得到高置信水面；膨胀环得到可能水面
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    sure_fg = cv2.erode(init_mask, k, iterations=2) > 0
    sure_bg = (~water) & (cv2.dilate(init_mask, k, iterations=2) == 0)
    if FORCE_BELOW_HORIZON:
        sure_fg[:horizon_y, :] = False

    gc[sure_bg] = cv2.GC_BGD
    gc[water & ~sure_fg] = cv2.GC_PR_FGD
    gc[sure_fg] = cv2.GC_FGD

    if int(sure_fg.sum()) < 64 or int((gc == cv2.GC_BGD).sum()) < 64:
        return init_mask

    try:
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(bg, gc, None, bgd, fgd, GRABCUT_ITERS, cv2.GC_INIT_WITH_MASK)
        out = np.where(
            (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        if FORCE_BELOW_HORIZON:
            out[:horizon_y, :] = 0
        if int((out > 0).sum()) < 32:
            return init_mask
        return out
    except cv2.error:
        return init_mask


def estimate_water_mask(bg):
    """
    仅从背景图自动估计水面二值 mask（255=水面）。

    策略:
      1) 估地平线，默认只在其下方贴船
      2) 多线索投票：水色(HSV/偏蓝) + 低纹理 + 位于地平线下
      3) 形态学清理 + 大连通域
      4) 可选 GrabCut 精修
    """
    H, W = bg.shape[:2]
    horizon_y = estimate_horizon_y(bg)

    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = cv2.split(bg.astype(np.int16))

    cue_color = _hue_water_like(h, s, v)
    cue_blue = (b - r) > BLUE_MARGIN
    cue_smooth = _texture_smooth_mask(bg)
    below = np.zeros((H, W), dtype=bool)
    below[horizon_y:, :] = True

    # 色相或偏蓝算「颜色像水」一票
    colorish = cue_color | cue_blue
    votes = (
        colorish.astype(np.uint8)
        + cue_smooth.astype(np.uint8)
        + below.astype(np.uint8)
    )
    raw = votes >= int(WATER_VOTE_THRESH)

    # 地平线以上强制去掉（避免把天空当水面）
    if FORCE_BELOW_HORIZON:
        raw[:horizon_y, :] = False

    mask = (raw.astype(np.uint8)) * 255
    k = max(3, int(AUTO_MORPH_KSIZE) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = _keep_large_components(mask)

    # 兜底：投票几乎失败时，用地平线以下整块中下部作为可贴区域
    if int((mask > 0).sum()) < max(64, int(H * W * 0.02)):
        fallback = np.zeros((H, W), dtype=np.uint8)
        y_start = min(H - 1, max(horizon_y, int(H * 0.35)))
        fallback[y_start:, :] = 255
        # 去掉高纹理（岸边/建筑）
        fallback[~cue_smooth] = 0
        mask = _keep_large_components(fallback, min_ratio=0.02)

    if USE_GRABCUT_REFINE and int((mask > 0).sum()) >= 64:
        mask = _grabcut_refine(bg, mask, horizon_y)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = _keep_large_components(mask)

    if FORCE_BELOW_HORIZON:
        mask[:horizon_y, :] = 0

    return mask, horizon_y


def _maybe_save_mask(mask, bg_path, horizon_y=None, bg=None, backend_tag=None):
    """可选：把自动 mask 与叠加预览写到 SAVE_WATER_MASK_DIR。"""
    out_dir = SAVE_WATER_MASK_DIR
    if not out_dir:
        return
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem = Path(bg_path).stem
    cv2.imwrite(str(root / f"{stem}_mask.png"), mask)
    if bg is not None:
        overlay = bg.copy()
        tint = overlay.copy()
        tint[mask > 0] = (0, 180, 255)  # 水面标橙
        vis = cv2.addWeighted(overlay, 0.55, tint, 0.45, 0)
        if horizon_y is not None:
            cv2.line(vis, (0, int(horizon_y)), (vis.shape[1] - 1, int(horizon_y)), (0, 255, 0), 2)
        tag = backend_tag or WATER_MASK_BACKEND
        cv2.putText(
            vis, f"backend={tag}", (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
        )
        cv2.imwrite(str(root / f"{stem}_overlay.jpg"), vis)


def _saved_mask_path(bg_path):
    if not SAVE_WATER_MASK_DIR:
        return None
    return Path(SAVE_WATER_MASK_DIR) / f"{Path(bg_path).stem}_mask.png"


def _try_load_saved_mask(bg_path, expect_hw):
    """REUSE_SAVED_WATER_MASK 时尝试读已有 mask。"""
    if not REUSE_SAVED_WATER_MASK:
        return None
    p = _saved_mask_path(bg_path)
    if p is None or not p.exists():
        return None
    mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[:2] != expect_hw:
        mask = cv2.resize(mask, (expect_hw[1], expect_hw[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255


def _postprocess_water_mask(mask, bg=None, force_below_horizon=None):
    """
    统一后处理：二值化 → 可选地平线裁切 → 腐蚀。
    force_below_horizon=None 时: CV 后端用 FORCE_BELOW_HORIZON；DL 默认不裁。
    """
    if mask is None:
        return None, None
    mask = (mask > 0).astype(np.uint8) * 255
    horizon_y = None
    if force_below_horizon is None:
        force_below_horizon = (WATER_MASK_BACKEND == "cv") and FORCE_BELOW_HORIZON
    if force_below_horizon and bg is not None:
        horizon_y = estimate_horizon_y(bg)
        mask = mask.copy()
        mask[:horizon_y, :] = 0

    if MASK_ERODE_PX > 0 and int((mask > 0).sum()) > 0:
        k = MASK_ERODE_PX * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        eroded = cv2.erode(mask, kernel)
        if int((eroded > 0).sum()) >= 32:
            mask = eroded
    return mask, horizon_y


# -------------------- YOLO26 ADE20K 语义分割（DL 后端之一） --------------------
# 推理得到整图语义类别图 → 取出 water/sea/river/lake 等类像素并成二值水面 mask

def _resolve_device(explicit):
    if explicit is not None and explicit != "":
        return explicit
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_yolo26_sem_model():
    """
    懒加载 YOLO26 ADE20K 语义分割官方权重。

    使用说明:
      - 权重必须是 yolo26*-sem-ade20k.pt
      - ultralytics 需支持 semantic 任务（YOLO26 文档: task=semantic）
      - 首次调用自动下载权重到 ultralytics 缓存目录
    """
    global _YOLO26_SEM_MODEL, _YOLO26_WATER_IDS
    if _YOLO26_SEM_MODEL is not None:
        return _YOLO26_SEM_MODEL, _YOLO26_WATER_IDS

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "WATER_MASK_BACKEND=yolo26_sem_ade20k 需要 ultralytics。"
            "请执行: pip install -U ultralytics"
        ) from e

    weights = YOLO26_SEM_WEIGHTS
    wlow = str(weights).lower()
    if "ade20k" not in wlow:
        print(
            "[warn] YOLO26_SEM_WEIGHTS 不含 'ade20k'。"
            "Cityscapes 的 *-sem.pt 与 COCO 的 *-seg.pt 通常无法分割海域。"
            f"当前: {weights}"
        )

    print(f"[water-mask] 加载 YOLO26 语义分割: {weights}")
    model = YOLO(weights)
    names = model.names or {}
    # names 可能是 dict[int,str] 或 list
    if isinstance(names, dict):
        id2name = {int(k): str(v) for k, v in names.items()}
    else:
        id2name = {i: str(n) for i, n in enumerate(names)}

    # 仅精确匹配类名，避免 "sea" 误匹配 "seat"
    want = {n.lower().strip() for n in YOLO26_WATER_CLASS_NAMES}
    water_ids = set()
    for i, n in id2name.items():
        nl = n.lower().strip()
        if nl in want:
            water_ids.add(i)

    if not water_ids:
        print(f"[warn] 未能在 model.names 中匹配水域类。names={id2name}")
        print(f"       请对照 YOLO26_WATER_CLASS_NAMES={YOLO26_WATER_CLASS_NAMES} 修改配置。")
    else:
        matched = {i: id2name[i] for i in sorted(water_ids)}
        print(f"[water-mask] YOLO26 水域类 id→name: {matched}")

    _YOLO26_SEM_MODEL = model
    _YOLO26_WATER_IDS = water_ids
    return model, water_ids


def estimate_water_mask_yolo26_sem(bg):
    """
    YOLO26 ADE20K 语义分割 → 水域二值 mask。

    输出: uint8 (H,W)，255=水面；失败返回 None。
    读取 result.semantic_mask.data（稠密类别图），再按水域类 id 取并集。
    """
    model, water_ids = _get_yolo26_sem_model()
    if not water_ids:
        return None

    device = _resolve_device(YOLO26_SEM_DEVICE)
    results = model.predict(
        source=bg,
        imgsz=YOLO26_SEM_IMGSZ,
        device=device,
        verbose=False,
    )
    if not results:
        return None
    r0 = results[0]
    sem = getattr(r0, "semantic_mask", None)
    if sem is None:
        raise RuntimeError(
            "当前 ultralytics 结果无 semantic_mask。"
            "请确认使用 YOLO26 语义分割权重 (yolo26*-sem-ade20k.pt)，"
            "并升级 ultralytics 到支持 semantic 任务的版本。"
        )
    data = sem.data if hasattr(sem, "data") else sem
    if hasattr(data, "cpu"):
        data = data.cpu().numpy()
    sem_map = np.asarray(data)
    if sem_map.ndim == 3:
        # 偶发 (1,H,W)
        sem_map = sem_map[0]
    H, W = bg.shape[:2]
    if sem_map.shape[:2] != (H, W):
        sem_map = cv2.resize(
            sem_map.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST
        ).astype(sem_map.dtype)

    mask = np.isin(sem_map, list(water_ids)).astype(np.uint8) * 255
    if int((mask > 0).sum()) < 32:
        return None
    return mask


# -------------------- SAM3 文本提示分割（DL 后端之二） --------------------
# 对 "water"/"sea"/"ocean" 等短名词分别分割，多提示 mask 取并集作为水面区域

def _sam3_local_pt():
    """若本地 sam3.pt 存在则返回绝对路径，否则 None。"""
    p = Path(SAM3_CHECKPOINT) if SAM3_CHECKPOINT else None
    if p and p.is_file():
        return str(p.resolve())
    return None


def _sam3_local_hf_dir():
    """若本地 HF 格式目录非空则返回路径，否则 None。"""
    d = Path(SAM3_LOCAL_DIR) if SAM3_LOCAL_DIR else None
    if d and d.is_dir() and any(d.iterdir()):
        return str(d.resolve())
    return None


def _sam3_repo_root():
    """解析官方仓库根目录（含 sam3/ 与 assets/）。"""
    candidates = []
    if SAM3_REPO_DIR:
        candidates.append(Path(SAM3_REPO_DIR))
    env = os.environ.get("SAM3_REPO_DIR")
    if env:
        candidates.append(Path(env))
    for root in candidates:
        if root.is_dir() and (root / "sam3" / "__init__.py").is_file():
            return root.resolve()
    return None


def _sam3_bpe_path():
    """官方 SimpleTokenizer 所需 BPE 词表路径。"""
    root = _sam3_repo_root()
    if root is not None:
        p = root / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if p.is_file():
            return str(p)
    # 已 editable 安装时，包内相对 assets 也可
    try:
        import sam3 as _sam3_pkg
        p = Path(_sam3_pkg.__file__).resolve().parent.parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if p.is_file():
            return str(p)
    except Exception:
        pass
    return None


def _ensure_official_sam3_importable():
    """
    保证能 import sam3（官方仓库）。
    优先已安装包；失败则把 SAM3_REPO_DIR 注入 sys.path。
    依赖缺失（iopath/decord 等）时抛出真实错误，避免被吞掉。
    """
    try:
        import sam3  # noqa: F401
        return
    except ImportError as e_first:
        first_err = e_first

    root = _sam3_repo_root()
    if root is not None:
        root_s = str(root)
        if root_s not in sys.path:
            sys.path.insert(0, root_s)
        try:
            import sam3  # noqa: F401
            print(f"[water-mask] 已从 SAM3_REPO_DIR 注入: {root_s}")
            return
        except ImportError as e_inj:
            raise ImportError(
                "已找到官方 sam3 源码目录，但导入失败（缺依赖）。\n"
                f"  目录: {root_s}\n"
                f"  原因: {e_inj}\n"
                "请在当前环境安装: pip install iopath timm ftfy regex decord einops huggingface_hub\n"
                f"或: cd {root_s} && pip install -e ."
            ) from e_inj

    raise ImportError(
        "SAM3_IMPL=official 需要 facebookresearch/sam3。\n"
        "请任选其一:\n"
        "  1) cd <sam3仓库> && pip install -e .\n"
        "  2) 设置 SAM3_REPO_DIR 指向含 sam3/ 包的仓库根目录\n"
        f"     当前 SAM3_REPO_DIR={SAM3_REPO_DIR!r}\n"
        f"首次 ImportError: {first_err}"
    )


def _resolve_sam3_impl():
    """
    解析实际使用的实现。本地 sam3.pt 优先走 official，避免 transformers 误触发 HF 下载。
    """
    requested = (SAM3_IMPL or "auto").lower().strip()
    pt = _sam3_local_pt()
    hf_dir = _sam3_local_hf_dir()

    if requested in ("", "auto"):
        if pt:
            return "official"
        if hf_dir:
            return "transformers"
        return "transformers"

    if requested == "transformers" and pt and not hf_dir:
        # transformers 读不了 .pt；有本地 pt 时自动改走官方加载，避免挂在 HF 下载上
        print(
            "[water-mask] 检测到本地 sam3.pt 且无 HF 目录，"
            "自动改用 SAM3_IMPL=official（transformers 无法直接加载 .pt）"
        )
        return "official"

    if requested not in ("transformers", "official"):
        raise ValueError(
            f"未知 SAM3_IMPL={SAM3_IMPL!r}，可选: auto / official / transformers"
        )
    return requested


def _get_sam3_bundle():
    """
    懒加载 SAM3。

    权重优先级:
      1) 本地 SAM3_CHECKPOINT（weights/sam3.pt）→ official + load_from_HF=False
      2) 本地 SAM3_LOCAL_DIR（HF 目录）→ transformers from_pretrained(本地)
      3) 否则 transformers 才可能走 HuggingFace 远程（需权限与登录）
    """
    global _SAM3_BUNDLE
    if _SAM3_BUNDLE is not None:
        return _SAM3_BUNDLE

    impl = _resolve_sam3_impl()
    device = SAM3_DEVICE
    if device is None or device == "":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    if impl == "transformers":
        try:
            from transformers import Sam3Model, Sam3Processor
        except ImportError as e:
            raise ImportError(
                "SAM3_IMPL=transformers 需要: pip install transformers accelerate pillow torch\n"
                "并申请 facebook/sam3 权限后执行 huggingface-cli login"
            ) from e

        hf_dir = _sam3_local_hf_dir()
        src = hf_dir if hf_dir else SAM3_HF_ID
        if not hf_dir:
            print(
                "[water-mask] 未找到本地 HF 目录 "
                f"{SAM3_LOCAL_DIR}，将从 HuggingFace 拉取 {SAM3_HF_ID} "
                "（可能很慢；若已有 sam3.pt 请改用 SAM3_IMPL=official）"
            )
        print(f"[water-mask] 加载 SAM3(transformers): {src} @ {device}")
        model = Sam3Model.from_pretrained(src).to(device).eval()
        processor = Sam3Processor.from_pretrained(src)
        _SAM3_BUNDLE = ("transformers", model, processor, device)
        return _SAM3_BUNDLE

    if impl == "official":
        # 对齐官方 test_sam3.py:
        #   build_sam3_image_model(bpe_path=..., checkpoint_path=..., load_from_HF=False)
        #   Sam3Processor(model, confidence_threshold=...)
        _ensure_official_sam3_importable()
        try:
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor as OfficialProc
        except ImportError as e:
            raise ImportError(
                "已找到 sam3 包路径，但导入失败（可能缺 iopath/timm/decord 等依赖）。\n"
                "请在当前环境: pip install iopath timm ftfy regex decord einops huggingface_hub\n"
                f"或: cd {SAM3_REPO_DIR} && pip install -e ."
            ) from e

        bpe_path = _sam3_bpe_path()
        if not bpe_path:
            raise FileNotFoundError(
                "找不到官方 BPE 词表 assets/bpe_simple_vocab_16e6.txt.gz。\n"
                f"请确认 SAM3_REPO_DIR={SAM3_REPO_DIR!r} 指向完整官方仓库根目录。"
            )

        ckpt = _sam3_local_pt()
        if ckpt:
            print(
                f"[water-mask] 加载 SAM3(official) 本地权重: {ckpt} @ {device}\n"
                f"             bpe={bpe_path}"
            )
            model = build_sam3_image_model(
                bpe_path=bpe_path,
                checkpoint_path=ckpt,
                load_from_HF=False,
                device=device,
                eval_mode=True,
            )
        else:
            print(
                f"[water-mask] 未找到本地 {SAM3_CHECKPOINT}，"
                f"official 将从 HuggingFace 下载 sam3.pt @ {device}"
            )
            model = build_sam3_image_model(
                bpe_path=bpe_path,
                checkpoint_path=None,
                load_from_HF=True,
                device=device,
                eval_mode=True,
            )
        # 官方: processor 绑定 device + confidence_threshold；mask 阈值在 processor 内固定 0.5
        processor = OfficialProc(
            model,
            device=device,
            confidence_threshold=float(SAM3_SCORE_THRESHOLD),
        )
        _SAM3_BUNDLE = ("official", model, processor, device)
        return _SAM3_BUNDLE

    raise ValueError(f"未知 SAM3_IMPL={SAM3_IMPL!r}，可选: auto / official / transformers")


def estimate_water_mask_sam3(bg):
    """
    SAM3 文本提示分割水域，多提示 mask 取并集。

    提示词用短名词（如 water / sea / ocean），不要写成「segment the water」这类指令句。
    支持 SAM3_IMPL=transformers（HF）或 official（facebookresearch/sam3）。
    """
    from PIL import Image
    import torch

    bundle = _get_sam3_bundle()
    impl = bundle[0]
    H, W = bg.shape[:2]
    rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    union = np.zeros((H, W), dtype=np.uint8)
    prompts = SAM3_TEXT_PROMPTS or ("water",)

    # transformers 路径：每个 text prompt 单独推理，masks 并到 union
    if impl == "transformers":
        _, model, processor, device = bundle
        for text in prompts:
            inputs = processor(images=pil, text=str(text), return_tensors="pt")
            # 搬到设备
            moved = {}
            for k, v in inputs.items():
                if hasattr(v, "to"):
                    moved[k] = v.to(device)
                else:
                    moved[k] = v
            with torch.no_grad():
                outputs = model(**moved)
            target_sizes = moved.get("original_sizes")
            if target_sizes is None:
                target_sizes = [[H, W]]
            else:
                target_sizes = target_sizes.tolist()
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=float(SAM3_SCORE_THRESHOLD),
                mask_threshold=float(SAM3_MASK_THRESHOLD),
                target_sizes=target_sizes,
            )[0]
            masks = results.get("masks", [])
            for m in masks:
                if hasattr(m, "cpu"):
                    m = m.cpu().numpy()
                m = np.asarray(m)
                if m.ndim == 3:
                    m = m[0]
                if m.shape[:2] != (H, W):
                    m = cv2.resize(
                        m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
                    )
                union |= ((m > 0).astype(np.uint8) * 255)

    elif impl == "official":
        # 官方推理流程（同 test_sam3.py）:
        #   state = processor.set_image(image)
        #   processor.reset_all_prompts(state)
        #   state = processor.set_text_prompt(prompt=..., state=state)
        #   state["masks"]: [N,1,H,W] bool
        _, _model, processor, _device = bundle
        state = processor.set_image(pil)
        prompt_list = [str(t) for t in prompts]

        def _accumulate_official_masks(masks_tensor):
            nonlocal union
            if masks_tensor is None:
                return
            if hasattr(masks_tensor, "cpu"):
                masks_np = masks_tensor.detach().float().cpu().numpy()
            else:
                masks_np = np.asarray(masks_tensor)
            if masks_np.size == 0:
                return
            # [N,1,H,W] / [N,H,W] / [H,W]
            if masks_np.ndim == 4:
                masks_iter = masks_np[:, 0]
            elif masks_np.ndim == 3:
                masks_iter = masks_np
            else:
                masks_iter = masks_np[None, ...]
            for m in masks_iter:
                m = np.asarray(m)
                if m.shape[:2] != (H, W):
                    m = cv2.resize(
                        (m > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
                    )
                union |= ((m > 0).astype(np.uint8) * 255)

        # 优先批量文本编码（官方 set_text_prompts_batch）；否则逐条 reset + set_text_prompt
        if hasattr(processor, "set_text_prompts_batch") and len(prompt_list) > 1:
            batch_results = processor.set_text_prompts_batch(prompt_list, state)
            for item in batch_results:
                _accumulate_official_masks(item.get("masks"))
        else:
            for text in prompt_list:
                if hasattr(processor, "reset_all_prompts"):
                    processor.reset_all_prompts(state)
                state = processor.set_text_prompt(prompt=text, state=state)
                _accumulate_official_masks(state.get("masks"))
    else:
        raise RuntimeError(f"未处理的 SAM3 impl: {impl}")

    if int((union > 0).sum()) < 32:
        return None
    return union


# -------------------- 统一入口 --------------------

def _estimate_water_mask_by_backend(bg):
    """
    阶段2-水面分割分发：按 WATER_MASK_BACKEND 选择推理实现。

    返回 (mask, horizon_y, backend_used)
      - yolo26 / sam3 成功：horizon_y=None（DL 自己区分天空/水面）
      - DL 失败且 DL_FALLBACK_TO_CV=False：打印错误，返回 (None, None, backend)
      - cv 或 DL 失败且允许回退：走传统 estimate_water_mask，可能带地平线
    """
    backend = (WATER_MASK_BACKEND or "cv").lower().strip()

    # ---- 深度学习后端：YOLO26 ADE20K 语义分割 ----
    if backend == "yolo26_sem_ade20k":
        try:
            mask = estimate_water_mask_yolo26_sem(bg)
            if mask is not None:
                return mask, None, backend
            print(
                "[warn] YOLO26 水域 mask 为空，尝试回退 CV…"
                if DL_FALLBACK_TO_CV
                else "[warn] YOLO26 水域 mask 为空（不回退 CV，跳过该背景）"
            )
        except Exception as e:
            print(f"[warn] YOLO26 水面分割失败: {e}")
            if not DL_FALLBACK_TO_CV:
                print("[warn] YOLO26 失败且未开启 CV 回退，跳过该背景")
                return None, None, backend

    # ---- 深度学习后端：SAM3 文本提示分割 ----
    elif backend == "sam3":
        try:
            mask = estimate_water_mask_sam3(bg)
            if mask is not None:
                return mask, None, backend
            print(
                "[warn] SAM3 水域 mask 为空，尝试回退 CV…"
                if DL_FALLBACK_TO_CV
                else "[warn] SAM3 水域 mask 为空（不回退 CV，跳过该背景）"
            )
        except Exception as e:
            print(f"[warn] SAM3 水面分割失败: {e}")
            if not DL_FALLBACK_TO_CV:
                print("[warn] SAM3 失败且未开启 CV 回退，跳过该背景")
                return None, None, backend

    elif backend != "cv":
        raise ValueError(
            f"未知 WATER_MASK_BACKEND={WATER_MASK_BACKEND!r}，"
            f"可选: yolo26_sem_ade20k / sam3 / cv"
        )

    # ---- 传统 CV：主路径，或 DL 失败后的兜底 ----
    if backend == "cv" or DL_FALLBACK_TO_CV:
        mask, horizon_y = estimate_water_mask(bg)
        return mask, horizon_y, "cv"
    return None, None, backend


def get_water_mask(bg, bg_path):
    """
    阶段2入口：获取背景对应的水面二值 mask（255=水面）。

    查找优先级（由快到慢）:
      1) 进程内 _WATER_MASK_CACHE（同一背景多次复用不重复算）
      2) 磁盘 REUSE：SAVE_WATER_MASK_DIR/{stem}_mask.png
      3) 后端推理 → 后处理(腐蚀等) → 可选落盘 overlay 便于目视检查
    """
    key = str(Path(bg_path).resolve()) if bg_path is not None else str(id(bg))
    # 1) 内存命中
    if key in _WATER_MASK_CACHE:
        return _WATER_MASK_CACHE[key]

    H, W = bg.shape[:2]
    # 2) 磁盘已有最终 mask：直接复用，避免重复推理/二次腐蚀
    loaded = _try_load_saved_mask(bg_path, (H, W))
    if loaded is not None and int((loaded > 0).sum()) >= 32:
        _WATER_MASK_CACHE[key] = loaded
        return loaded

    # 3) 调用选定后端推理
    raw_mask, horizon_y, used = _estimate_water_mask_by_backend(bg)
    # DL 一般不再做「地平线以上清零」；CV 才按 FORCE_BELOW_HORIZON 裁
    force_hz = FORCE_BELOW_HORIZON if used == "cv" else False
    mask, hz2 = _postprocess_water_mask(
        raw_mask, bg=bg, force_below_horizon=force_hz
    )
    if horizon_y is None:
        horizon_y = hz2

    if mask is None or int((mask > 0).sum()) < 32:
        _WATER_MASK_CACHE[key] = None
        return None

    # 落盘 mask + 橙色叠加预览，方便检查分割是否准
    _maybe_save_mask(mask, bg_path, horizon_y=horizon_y, bg=bg, backend_tag=used)
    _WATER_MASK_CACHE[key] = mask
    return mask


def build_integral_01(mask):
    """mask 非0 -> 1，返回积分图 (H+1, W+1)。"""
    bin01 = (mask > 0).astype(np.float64)
    return cv2.integral(bin01)


def rect_sum(integ, x1, y1, x2, y2):
    """区域 [y1:y2, x1:x2) 的像素和。"""
    return integ[y2, x2] - integ[y1, x2] - integ[y2, x1] + integ[y1, x1]


def region_all_water(integ, x1, y1, x2, y2):
    """整数像素矩形是否全部为水面。"""
    x1i, y1i = int(np.floor(x1)), int(np.floor(y1))
    x2i, y2i = int(np.ceil(x2)), int(np.ceil(y2))
    H = integ.shape[0] - 1
    W = integ.shape[1] - 1
    x1i = max(0, x1i)
    y1i = max(0, y1i)
    x2i = min(W, x2i)
    y2i = min(H, y2i)
    if x2i <= x1i or y2i <= y1i:
        return False
    area = (x2i - x1i) * (y2i - y1i)
    return abs(rect_sum(integ, x1i, y1i, x2i, y2i) - area) < 1e-6


def point_on_water(mask, x, y):
    H, W = mask.shape[:2]
    xi = int(round(x))
    yi = int(round(y))
    if xi < 0 or yi < 0 or xi >= W or yi >= H:
        return False
    return mask[yi, xi] > 0


def water_ok_for_placement(mask, integ, x0, y0, ph, pw, obj_box, constraint):
    """
    判断把 patch 放在左上角 (x0,y0) 时，是否满足 WATER_CONSTRAINT:
      - patch      : 整个粘贴块都在水面（最严）
      - obj_box    : 缩放后的目标框区域都在水面
      - obj_center : 目标框中心点在水面（默认，较宽松）
    """
    ox1, oy1, ox2, oy2 = obj_box
    if constraint == "patch":
        return region_all_water(integ, x0, y0, x0 + pw, y0 + ph)
    if constraint == "obj_box":
        return region_all_water(
            integ, x0 + ox1, y0 + oy1, x0 + ox2, y0 + oy2
        )
    # obj_center：只要求中心落在水面上
    cx = x0 + (ox1 + ox2) / 2.0
    cy = y0 + (oy1 + oy2) / 2.0
    return point_on_water(mask, cx, cy)


def _candidate_origin_from_anchor(ax, ay, ph, pw, obj_box, constraint, H, W):
    """
    由一个水面锚点 (ax,ay) 反推 patch 左上角 (x0,y0)。

    obj_center: 锚点当作目标框中心
    obj_box   : 锚点落在目标框内某随机相对位置
    patch     : 锚点落在 patch 覆盖范围内某处
    越界则返回 None。
    """
    ox1, oy1, ox2, oy2 = obj_box
    if constraint == "obj_center":
        ocx = (ox1 + ox2) / 2.0
        ocy = (oy1 + oy2) / 2.0
        x0 = int(round(ax - ocx))
        y0 = int(round(ay - ocy))
    elif constraint == "obj_box":
        tx, ty = random.random(), random.random()
        bx = ox1 + tx * max(1e-6, ox2 - ox1)
        by = oy1 + ty * max(1e-6, oy2 - oy1)
        x0 = int(round(ax - bx))
        y0 = int(round(ay - by))
    else:  # patch
        x0 = ax - random.randint(0, max(0, pw - 1))
        y0 = ay - random.randint(0, max(0, ph - 1))

    if x0 < 0 or y0 < 0 or x0 + pw > W or y0 + ph > H:
        return None
    return x0, y0


def paste_object_on_water(
    bg,
    patch,
    obj_box,
    water_mask,
    placed_boxes,
    allow_overlap=False,
    max_try=80,
    constraint=None,
):
    """
    阶段3-水面内粘贴：不是全图随机，只在水面像素上采样位置。

    流程:
      1) 取出所有水面像素作为候选锚点
      2) 随机抽锚点 → 按约束反推 patch 左上角 (x0,y0)
      3) water_ok_for_placement 校验（中心/整框/整块是否在水面）
      4) 可选与已放置框做重叠检查
      5) 矩形硬贴覆盖背景像素，返回映射后的 GT 像素框

    返回最终目标像素框 (x1,y1,x2,y2)；失败返回 None。
    """
    if constraint is None:
        constraint = WATER_CONSTRAINT
    if water_mask is None:
        return None

    bh, bw = bg.shape[:2]
    ph, pw = patch.shape[:2]
    if ph >= bh or pw >= bw:
        return None
    if water_mask.shape[:2] != (bh, bw):
        return None

    # 候选锚点 = 所有水面像素坐标
    ys, xs = np.where(water_mask > 0)
    if len(xs) == 0:
        return None

    # 积分图用于快速判断矩形区域是否「全是水面」(obj_box / patch 约束)
    integ = build_integral_01(water_mask)
    ox1, oy1, ox2, oy2 = obj_box
    n_water = len(xs)

    for _ in range(max_try):
        # 随机水面锚点 → 候选粘贴原点
        i = random.randrange(n_water)
        origin = _candidate_origin_from_anchor(
            int(xs[i]), int(ys[i]), ph, pw, obj_box, constraint, bh, bw
        )
        if origin is None:
            continue
        x0, y0 = origin
        # 约束未满足（例如框中心没落在水面）则重试
        if not water_ok_for_placement(
            water_mask, integ, x0, y0, ph, pw, obj_box, constraint
        ):
            continue

        # patch 内 obj_box 映射到背景整图坐标 → 即最终 YOLO 标签框
        fx1 = x0 + ox1
        fy1 = y0 + oy1
        fx2 = x0 + ox2
        fy2 = y0 + oy2
        fx1c = max(0.0, fx1)
        fy1c = max(0.0, fy1)
        fx2c = min(float(bw), fx2)
        fy2c = min(float(bh), fy2)
        if fx2c - fx1c < 1 or fy2c - fy1c < 1:
            continue

        final_box = (fx1c, fy1c, fx2c, fy2c)
        # 多目标时默认不允许标签框相交
        if (not allow_overlap) and any(boxes_overlap(final_box, b) for b in placed_boxes):
            continue

        # 矩形 copy-paste：直接覆盖对应区域
        bg[y0:y0 + ph, x0:x0 + pw] = patch
        return final_box

    return None


# -------------------- 数据收集 / 写出 --------------------

def collect_objects(img_dir, label_dir, expand_ratio):
    """
    阶段1：遍历源数据集，把每个 YOLO 目标抠成可粘贴对象。

    每个元素:
      patch   — 裁剪图像块
      obj_box — 原 GT 在 patch 内坐标
      cls     — 类别
      src     — 来源文件名（排查用）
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
    lines = []
    for cls, x1, y1, x2, y2 in boxes:
        cx, cy, w, h = xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def sample_objs_per_image(objs_per_image):
    if isinstance(objs_per_image, int):
        n = objs_per_image
    elif isinstance(objs_per_image, (list, tuple)):
        if not objs_per_image:
            raise ValueError("OBJS_PER_IMAGE 列表不能为空")
        n = objs_per_image[0] if len(objs_per_image) == 1 else random.choice(objs_per_image)
    else:
        raise TypeError(f"OBJS_PER_IMAGE 类型错误: {type(objs_per_image)!r}")
    n = int(n)
    if n < 1:
        raise ValueError(f"每张图目标数须 >= 1，当前: {n}")
    return n


def resolve_total_objs(total_objs, target_shorts):
    if isinstance(total_objs, int):
        counts = [total_objs] * len(target_shorts)
    elif isinstance(total_objs, (list, tuple)):
        if len(total_objs) != len(target_shorts):
            raise ValueError("TOTAL_OBJS 列表长度须与 TARGET_SHORT_SIDES 一致")
        counts = list(total_objs)
    elif isinstance(total_objs, dict):
        counts = []
        for s in target_shorts:
            if s not in total_objs and int(s) not in total_objs:
                raise ValueError(f"TOTAL_OBJS 缺少短边键: {s}")
            counts.append(total_objs.get(s, total_objs.get(int(s))))
    else:
        raise TypeError(f"TOTAL_OBJS 类型错误: {type(total_objs)!r}")
    counts = [int(c) for c in counts]
    if any(c < 1 for c in counts):
        raise ValueError(f"TOTAL_OBJS 各档须 >= 1: {counts}")
    return counts


def prepare_background(bg_path):
    """读一张背景图 + 取其水面 mask；mask 不可用时返回 (bg, None)。"""
    bg = cv2.imread(str(bg_path))
    if bg is None:
        return None, None
    mask = get_water_mask(bg, bg_path)
    if mask is None or int((mask > 0).sum()) < 32:
        return bg, None
    return bg, mask


def try_paste_obj(canvas, water_mask, obj, short, out_boxes,
                  allow_overlap=None, max_try=None, constraint=None):
    """
    单目标完整粘贴管线：缩放(短边=short) → 水面内选位 → 写入 canvas / out_boxes。

    成功返回 True，并向 out_boxes 追加 (cls, x1, y1, x2, y2)；失败返回 False。
    """
    if allow_overlap is None:
        allow_overlap = ALLOW_OVERLAP
    if max_try is None:
        max_try = MAX_TRY_PLACE
    if constraint is None:
        constraint = WATER_CONSTRAINT
    if water_mask is None:
        return False
    H, W = canvas.shape[:2]
    # 先按目标短边缩放到指定像素，再尝试贴到水面
    scaled_patch, scaled_obj_box = scale_patch_by_obj_short_side(
        obj["patch"], obj["obj_box"], short
    )
    ph, pw = scaled_patch.shape[:2]
    if ph >= H or pw >= W:
        return False

    final_box = paste_object_on_water(
        canvas,
        scaled_patch,
        scaled_obj_box,
        water_mask,
        [b[1:] for b in out_boxes],  # 已放置框，用于重叠检查
        allow_overlap=allow_overlap,
        max_try=max_try,
        constraint=constraint,
    )
    if final_box is None:
        return False
    out_boxes.append((obj["cls"], *final_box))
    return True


def _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx):
    """写出一张合成图及其 YOLO 标签；文件名含短边尺寸与全局序号。"""
    H, W = canvas.shape[:2]
    name = f"ship_water_s{short:03d}_{idx:06d}.jpg"
    img_out = Path(out_img_dir) / name
    lab_out = Path(out_label_dir) / (Path(name).stem + ".txt")
    cv2.imwrite(str(img_out), canvas)
    save_yolo_label(lab_out, out_boxes, W, H)
    return idx + 1


# -------------------- 生成模式（阶段4） --------------------
# per_bg       : 每个短边 × 每张背景各生成一张；目标有放回抽取
# exhaust_objs : 每个短边用尽源目标；背景可随机复用
# fixed_count  : 每个短边贴够 TOTAL_OBJS 个目标；源目标/背景均可复用

def generate_per_bg(objects, backgrounds, out_img_dir, out_label_dir,
                    target_shorts, objs_per_image):
    """按背景遍历：短边尺寸 × 背景图 笛卡尔积，每张图随机贴若干船。"""
    idx = 0
    skip_no_mask = 0
    for short in target_shorts:
        for bg_path in tqdm(backgrounds, desc=f"[per_bg] 短边={short}px"):
            bg, mask = prepare_background(bg_path)
            if bg is None:
                continue
            if mask is None:
                skip_no_mask += 1
                continue
            canvas = bg.copy()
            out_boxes = []
            n_paste = sample_objs_per_image(objs_per_image)
            for _ in range(n_paste):
                try_paste_obj(canvas, mask, random.choice(objects), short, out_boxes)
            if not out_boxes:
                continue
            idx = _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx)
    if skip_no_mask:
        print(f"[warn] 跳过无水面 mask 的背景次数: {skip_no_mask}")
    return idx


def generate_exhaust_objs(objects, backgrounds, out_img_dir, out_label_dir,
                          target_shorts, objs_per_image):
    """
    用尽源目标：每个短边尺寸下打乱后依次消费全部船目标；背景 random 可复用。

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
            # 换一张能拿到水面 mask 的背景
            bg_path = random.choice(backgrounds)
            bg, mask = prepare_background(bg_path)
            if bg is None or mask is None:
                bg_fail += 1
                if bg_fail > len(backgrounds) * 5:
                    raise RuntimeError(
                        "多次无法得到水面 mask。请检查 BG_DIR、WATER_MASK_BACKEND，"
                        "或查看 SAVE_WATER_MASK_DIR 中的 overlay；CV 可调 WATER_VOTE_THRESH。"
                    )
                continue
            bg_fail = 0
            canvas = bg.copy()
            out_boxes = []
            n_paste = sample_objs_per_image(objs_per_image)
            # 本张图尽量贴满 n_paste，同时推进源目标游标 i
            while len(out_boxes) < n_paste and i < n:
                obj = pool[i]
                i += 1
                pbar.update(1)
                if not try_paste_obj(canvas, mask, obj, short, out_boxes):
                    skipped += 1
            if not out_boxes:
                continue
            idx = _save_synthetic(out_img_dir, out_label_dir, canvas, out_boxes, short, idx)
        pbar.close()
        print(f"  短边={short}px: 源目标 {n}, 成功 {n - skipped}, 跳过 {skipped}")
    return idx


def generate_fixed_count(objects, backgrounds, out_img_dir, out_label_dir,
                         target_shorts, objs_per_image, total_objs):
    """
    指定目标总数：每个短边尺寸下成功粘贴数达到 TOTAL_OBJS。

    源目标与背景均有放回 random.choice；图片张数由总数与 OBJS_PER_IMAGE 共同决定。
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
            bg, mask = prepare_background(bg_path)
            if bg is None or mask is None:
                bg_fail += 1
                if bg_fail > len(backgrounds) * 5:
                    raise RuntimeError(
                        "多次无法得到水面 mask。请检查 BG_DIR、WATER_MASK_BACKEND，"
                        "并查看 SAVE_WATER_MASK_DIR 叠加图。"
                    )
                continue
            bg_fail = 0
            canvas = bg.copy()
            out_boxes = []
            remain = n_need - placed
            # 本张贴多少：OBJS_PER_IMAGE 采样，且不超过剩余需求
            n_paste = min(sample_objs_per_image(objs_per_image), remain)
            for _ in range(n_paste):
                if len(out_boxes) >= remain:
                    break
                try_paste_obj(canvas, mask, random.choice(objects), short, out_boxes)
            if not out_boxes:
                empty_fail += 1
                if empty_fail > max(100, n_need * 5):
                    raise RuntimeError(
                        f"短边={short}px 连续无法在水面贴上目标，"
                        f"请检查 mask / WATER_CONSTRAINT / 目标尺寸。"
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


def prefetch_water_masks(backgrounds, save_dir=None):
    """
    预计算全部背景的水面 mask（可写到 save_dir 方便检查）。

    建议先只跑预取、人工看 overlay，再大批量合成:
      SAVE_WATER_MASK_DIR = ".../xxx_mask"
      WATER_MASK_BACKEND = "yolo26_sem_ade20k"  # 或 sam3
      generate(prefetch_masks=True)  # 默认会预取
    """
    global SAVE_WATER_MASK_DIR
    if save_dir is not None:
        SAVE_WATER_MASK_DIR = save_dir
    ok, fail = 0, 0
    desc = f"水面mask[{WATER_MASK_BACKEND}]"
    for p in tqdm(backgrounds, desc=desc):
        bg, mask = prepare_background(p)
        if bg is None or mask is None:
            fail += 1
        else:
            ok += 1
    print(f"水面 mask({WATER_MASK_BACKEND}): 成功 {ok}, 失败 {fail}")
    if SAVE_WATER_MASK_DIR:
        print(f"  已写入(若开启): {SAVE_WATER_MASK_DIR}  (*_mask.png / *_overlay.jpg)")
    return ok, fail


def generate(
    img_dir=None,
    label_dir=None,
    bg_dir=None,
    out_img_dir=None,
    out_label_dir=None,
    target_shorts=None,
    expand_ratio=None,
    objs_per_image=None,
    gen_mode=None,
    total_objs=None,
    save_water_mask_dir=None,
    prefetch_masks=True,
    water_mask_backend=None,
):
    """
    主入口总控（对应整条流水线）:

      ① 校验配置 / 建输出目录
      ② collect_objects —— 收集船 patch
      ③ list_images(BG) —— 列出背景
      ④ prefetch_water_masks —— 预计算水面 mask（建议开，尤其 DL）
      ⑤ 按 GEN_MODE 合成并写出图像+标签

    water_mask_backend: 覆盖全局 WATER_MASK_BACKEND；None 则用文件顶部配置。
    prefetch_masks: True 时先对全部背景跑分割并缓存。
    """
    global SAVE_WATER_MASK_DIR, WATER_MASK_BACKEND

    # ---------- ① 参数合并与校验 ----------
    img_dir = IMG_DIR if img_dir is None else img_dir
    label_dir = LABEL_DIR if label_dir is None else label_dir
    bg_dir = BG_DIR if bg_dir is None else bg_dir
    out_img_dir = OUT_IMG_DIR if out_img_dir is None else out_img_dir
    out_label_dir = OUT_LABEL_DIR if out_label_dir is None else out_label_dir
    target_shorts = TARGET_SHORT_SIDES if target_shorts is None else target_shorts
    expand_ratio = EXPAND_RATIO if expand_ratio is None else expand_ratio
    objs_per_image = OBJS_PER_IMAGE if objs_per_image is None else objs_per_image
    gen_mode = GEN_MODE if gen_mode is None else gen_mode
    total_objs = TOTAL_OBJS if total_objs is None else total_objs
    if save_water_mask_dir is not None:
        SAVE_WATER_MASK_DIR = save_water_mask_dir
    if water_mask_backend is not None:
        WATER_MASK_BACKEND = water_mask_backend

    valid_modes = ("per_bg", "exhaust_objs", "fixed_count")
    if gen_mode not in valid_modes:
        raise ValueError(f"未知 GEN_MODE={gen_mode!r}，可选: {valid_modes}")
    if WATER_CONSTRAINT not in ("obj_center", "obj_box", "patch"):
        raise ValueError(f"未知 WATER_CONSTRAINT={WATER_CONSTRAINT!r}")
    valid_backends = ("yolo26_sem_ade20k", "sam3", "cv")
    if WATER_MASK_BACKEND not in valid_backends:
        raise ValueError(
            f"未知 WATER_MASK_BACKEND={WATER_MASK_BACKEND!r}，可选: {valid_backends}"
        )

    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)
    _WATER_MASK_CACHE.clear()

    # ---------- ②③ 收集船目标 + 背景列表 ----------
    objects = collect_objects(img_dir, label_dir, expand_ratio)
    backgrounds = list_images(bg_dir)
    if not objects:
        raise RuntimeError("未收集到任何目标，请检查图像/标签路径。")
    if not backgrounds:
        raise RuntimeError("背景目录为空。")

    print(
        f"[config] WATER_MASK_BACKEND={WATER_MASK_BACKEND}, "
        f"SAVE_WATER_MASK_DIR={SAVE_WATER_MASK_DIR}, "
        f"REUSE_SAVED_WATER_MASK={REUSE_SAVED_WATER_MASK}"
    )
    if WATER_MASK_BACKEND == "yolo26_sem_ade20k":
        print(f"[config] YOLO26_SEM_WEIGHTS={YOLO26_SEM_WEIGHTS}, imgsz={YOLO26_SEM_IMGSZ}")
    elif WATER_MASK_BACKEND == "sam3":
        print(
            f"[config] SAM3_IMPL={SAM3_IMPL}, prompts={SAM3_TEXT_PROMPTS}, "
            f"hf={SAM3_HF_ID}"
        )

    # ---------- ④ 预取水面 mask（写入缓存/磁盘，合成阶段可复用） ----------
    if prefetch_masks:
        ok, _fail = prefetch_water_masks(backgrounds, save_dir=SAVE_WATER_MASK_DIR)
    else:
        # 仅抽样检查，不扫全量（适合调试）
        ok = 0
        sample_n = min(20, len(backgrounds))
        for p in backgrounds[:sample_n]:
            _, mask = prepare_background(p)
            if mask is not None:
                ok += 1
        print(f"抽样前{sample_n}张自动 mask 成功: {ok}")

    print(
        f"模式: {gen_mode}, 目标: {len(objects)}, 背景: {len(backgrounds)}, "
        f"约束: {WATER_CONSTRAINT}, backend: {WATER_MASK_BACKEND}"
    )
    if ok == 0:
        raise RuntimeError(
            "无法估计水面 mask。排查:\n"
            "  - yolo26: 确认 YOLO26_SEM_WEIGHTS 为 *-sem-ade20k.pt，且 ultralytics 支持 semantic\n"
            "  - sam3: 确认 HF 权限/登录，或 SAM3_IMPL=official 已安装\n"
            "  - cv: 调小 WATER_VOTE_THRESH，或 FORCE_BELOW_HORIZON=False\n"
            "  - 打开 SAVE_WATER_MASK_DIR 查看 *_overlay.jpg"
        )

    # ---------- ⑤ 按生成模式合成 ----------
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
    return idx


if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # 快速切换示例（任选其一，或直接改文件顶部 WATER_MASK_BACKEND）:
    #
    #   # 1) YOLO26 ADE20K 语义分割（默认）
    #   WATER_MASK_BACKEND = "yolo26_sem_ade20k"
    #   YOLO26_SEM_WEIGHTS = "yolo26m-sem-ade20k.pt"
    #
    #   # 2) SAM3 文本提示（海面往往更准；需 HF 权限）
    #   WATER_MASK_BACKEND = "sam3"
    #   SAM3_TEXT_PROMPTS = ("water", "sea", "ocean")
    #
    #   # 3) 传统 CV
    #   WATER_MASK_BACKEND = "cv"
    #
    # 建议: 先看 SAVE_WATER_MASK_DIR 下 *_overlay.jpg，再继续合成。
    # -------------------------------------------------------------------------
    generate()
