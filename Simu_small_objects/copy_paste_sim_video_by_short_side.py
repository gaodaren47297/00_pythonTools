"""
把带目标的视频按可配置尺度缩小后贴到背景视频上，生成指定分辨率的模拟视频。
用于测试检测模型对远距离小目标的识别下限。

有逐帧框时，按参考目标的短边像素控制尺度（与 copy_paste_sim_distance_by_short_side.py 同一指标），
并写出 YOLO / MOT 真值。没有框时，只能整帧缩放，配置的是缩放倍数或贴块短边，不是目标短边。

贴图:
  bbox       按框外扩后抠出来再贴（默认）。框内仍是目标视频自己的背景，标签对应原框。
  full_frame 整帧等比缩小成一块贴上。

布局与运动（位置每条视频只定一次，或沿匀速轨迹走，不会逐帧乱跳）:
  preserve + source  整帧共用一个 scale 和原点，目标保持原视频里的相对运动
  preserve + lock    参考目标中心钉在画面上的一个点
  independent        每个框按自己的短边缩放并单独放置，相对布局会被拆开

依赖: opencv-python, numpy, tqdm
可选: ffmpeg（带 libx264）。没有时退回 OpenCV mp4v，并打印警告。
"""

import random
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ===================== 配置（按需修改） =====================

# ---------- 输入 ----------
# 目标视频、背景视频：文件或目录
TGT_VIDEO = ""
BG_VIDEO = ""
# none: 无框，整帧缩放
# yolo: 每帧一个 txt，归一化 class cx cy w h。帧号从文件名解析
# mot:  gt.txt，逗号分隔 frame,id,x,y,w,h[,conf,class,visibility]
LABEL_MODE = "yolo"
# yolo 填标签目录；mot 填 gt.txt 或其所在目录。空则在视频旁边自动找
LABEL_DIR = ""
# None 表示不过滤
CLASS_IDS = None
TRACK_IDS = None
# YOLO 文件名里的帧号基数：000000.txt 对应第 0 帧则填 0
YOLO_FRAME_BASE = 0
# MOT 的 frame 列基数，MOTChallenge 通常为 1
MOT_FRAME_BASE = 1

# ---------- 配对 ----------
# product: 每个目标 × 每个背景 × 每一档尺度
# zip:     按文件名排序后一一对应
# one_bg:  所有目标视频共用第一个背景
PAIR_MODE = "product"

# ---------- 尺度 ----------
# 有框时：参考目标短边要缩放到的像素。每一档单独出一条视频
TARGET_SHORT_SIDES = [8, 12, 16]
# 无框时二选一。PASTE_SHORT_SIDES 非空则用它（贴上去那一块的短边），否则用 SCALE_FACTORS
SCALE_FACTORS = [0.1, 0.2]
PASTE_SHORT_SIDES = None
# largest / first / track_id / class
REF_RULE = "largest"
REF_TRACK_ID = None
REF_CLASS_ID = None
# first_frame: 只在参考帧算一次 scale，源视频里目标自己的大小变化会保留
# per_frame:   每帧把参考目标短边锁到设定像素
SCALE_LOCK = "first_frame"
# area / linear / cubic / nearest / lanczos。缩小默认 area
INTERP_DOWN = "area"
INTERP_UP = "linear"

# ---------- 贴图 ----------
# bbox / full_frame
PASTE_MODE = "bbox"
# 0.5 表示宽高变为 1.5 倍，中心不变。0 表示紧贴原框
EXPAND_RATIO = 0.5
# preserve / independent
LAYOUT = "preserve"
# source / lock
MOTION = "source"
# 参考目标中心的像素坐标 (x, y)。None 则在 PLACE_REGION 里随机一次
# independent 时，该坐标只给第一个目标，其余仍在区域内随机
PLACE_XY = None
# 归一化区域 (x0, y0, x1, y1)，随机锚点落在这里
PLACE_REGION = (0.1, 0.1, 0.9, 0.9)
# 锚点速度，像素/秒。(0, 0) 表示不额外平移
VELOCITY = (0.0, 0.0)
# clip: 允许出画，可见比例低于 MIN_VISIBLE_RATIO 的目标不贴、不写标签
# hold: 参考目标贴边停住，尽量完整留在画面内
EDGE_POLICY = "clip"
MIN_VISIBLE_RATIO = 0.3

# ---------- 画布与背景 ----------
# (宽, 高)
OUT_SIZE = (960, 540)
# center_crop / random_crop / resize_keep_aspect_crop / resize_stretch / letterbox
# random_crop 的窗口每条视频只抽一次
BG_FIT = "center_crop"
# 背景比输出小的时候是否允许放大
BG_UPSCALE = False
BG_PAD_COLOR = (0, 0, 0)

# ---------- 时间 ----------
# None 则使用背景视频帧率
OUT_FPS = None
# min / bg / target / seconds
DURATION_MODE = "min"
DURATION_SEC = 10.0
# 时长长于较短一侧时，是否循环较短的那条
LOOP = True
BG_START_SEC = 0.0
TGT_START_SEC = 0.0

# ---------- 外观（默认关闭，避免和「像素尺寸」混在一起） ----------
# 羽化只减弱矩形边，不会把框内的源背景抠掉
FEATHER_PX = 0
BLUR_SIGMA = 0.0
# none / border。border 只匹配外扩环，不改框内目标；外扩为 0 时没有环，等于不处理
COLOR_MATCH = "none"

# ---------- 输出 ----------
OUT_DIR = ""
# yolo / mot / both。无框时不写标签
LABEL_FORMAT = "both"
FOURCC = "mp4v"
FFMPEG_CRF = 18
# 导出前若干帧并画上框，便于目视检查。0 表示不导出
PREVIEW_FRAMES = 5
# 额外把每一帧存成图像，标签仍在 labels_yolo（需要 LABEL_FORMAT 含 yolo）
SAVE_FRAMES = False
SEED = 42

# ============================================================

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".mpeg", ".mpg", ".ts", ".webm"}
CFG_KEYS = [
    "TGT_VIDEO", "BG_VIDEO", "LABEL_MODE", "LABEL_DIR", "CLASS_IDS", "TRACK_IDS",
    "YOLO_FRAME_BASE", "MOT_FRAME_BASE", "PAIR_MODE", "TARGET_SHORT_SIDES",
    "SCALE_FACTORS", "PASTE_SHORT_SIDES", "REF_RULE", "REF_TRACK_ID", "REF_CLASS_ID",
    "SCALE_LOCK", "INTERP_DOWN", "INTERP_UP", "PASTE_MODE", "EXPAND_RATIO", "LAYOUT",
    "MOTION", "PLACE_XY", "PLACE_REGION", "VELOCITY", "EDGE_POLICY", "MIN_VISIBLE_RATIO",
    "OUT_SIZE", "BG_FIT", "BG_UPSCALE", "BG_PAD_COLOR", "OUT_FPS", "DURATION_MODE",
    "DURATION_SEC", "LOOP", "BG_START_SEC", "TGT_START_SEC", "FEATHER_PX", "BLUR_SIGMA",
    "COLOR_MATCH", "OUT_DIR", "LABEL_FORMAT", "FOURCC", "FFMPEG_CRF", "PREVIEW_FRAMES",
    "SAVE_FRAMES", "SEED",
]
_INTERP = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
    "lanczos": cv2.INTER_LANCZOS4,
}
_FFMPEG_OK = None
_FFMPEG_WARNED = False


def current_cfg():
    """读取顶部配置。列表单独拷贝，避免运行过程中改到全局量。"""
    cfg = {}
    for key in CFG_KEYS:
        value = globals()[key]
        if isinstance(value, list):
            cfg[key] = list(value)
        elif isinstance(value, tuple):
            cfg[key] = tuple(value)
        else:
            cfg[key] = value
    return cfg


def normalize(overrides=None):
    cfg = current_cfg()
    for key, value in (overrides or {}).items():
        if key not in cfg:
            raise KeyError(f"未知配置: {key}")
        cfg[key] = value

    cfg["LABEL_MODE"] = str(cfg["LABEL_MODE"]).lower()
    cfg["PAIR_MODE"] = str(cfg["PAIR_MODE"]).lower()
    cfg["PASTE_MODE"] = str(cfg["PASTE_MODE"]).lower()
    cfg["LAYOUT"] = str(cfg["LAYOUT"]).lower()
    cfg["MOTION"] = str(cfg["MOTION"]).lower()
    cfg["EDGE_POLICY"] = str(cfg["EDGE_POLICY"]).lower()
    cfg["BG_FIT"] = str(cfg["BG_FIT"]).lower()
    cfg["SCALE_LOCK"] = str(cfg["SCALE_LOCK"]).lower()
    cfg["COLOR_MATCH"] = str(cfg["COLOR_MATCH"]).lower()
    cfg["LABEL_FORMAT"] = str(cfg["LABEL_FORMAT"]).lower()
    cfg["REF_RULE"] = str(cfg["REF_RULE"]).lower()

    choices = {
        "LABEL_MODE": {"none", "yolo", "mot"},
        "PAIR_MODE": {"product", "zip", "one_bg"},
        "PASTE_MODE": {"bbox", "full_frame"},
        "LAYOUT": {"preserve", "independent"},
        "MOTION": {"source", "lock"},
        "EDGE_POLICY": {"clip", "hold"},
        "BG_FIT": {
            "center_crop", "random_crop", "resize_keep_aspect_crop",
            "resize_stretch", "letterbox",
        },
        "SCALE_LOCK": {"first_frame", "per_frame"},
        "COLOR_MATCH": {"none", "border"},
        "LABEL_FORMAT": {"yolo", "mot", "both"},
        "REF_RULE": {"largest", "first", "track_id", "class"},
        "INTERP_DOWN": set(_INTERP),
        "INTERP_UP": set(_INTERP),
        "DURATION_MODE": {"min", "bg", "target", "seconds"},
    }
    for key, allowed in choices.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{key}={cfg[key]!r} 不在 {sorted(allowed)}")

    out_w, out_h = cfg["OUT_SIZE"]
    if int(out_w) < 2 or int(out_h) < 2:
        raise ValueError(f"OUT_SIZE 过小: {cfg['OUT_SIZE']}")
    cfg["OUT_SIZE"] = (int(out_w), int(out_h))
    if cfg["REF_RULE"] == "track_id" and cfg["REF_TRACK_ID"] is None:
        raise ValueError("REF_RULE=track_id 时需要设置 REF_TRACK_ID")
    if cfg["REF_RULE"] == "class" and cfg["REF_CLASS_ID"] is None:
        raise ValueError("REF_RULE=class 时需要设置 REF_CLASS_ID")
    if len(cfg["PLACE_REGION"]) != 4:
        raise ValueError("PLACE_REGION 需要 4 个数 (x0, y0, x1, y1)")
    if len(cfg["VELOCITY"]) != 2:
        raise ValueError("VELOCITY 需要 (vx, vy)")
    if len(str(cfg["FOURCC"])) != 4:
        raise ValueError("FOURCC 需要 4 个字符，例如 mp4v")
    return cfg


def list_videos(path):
    if path is None or str(path).strip() == "":
        return []
    folder = Path(path)
    if folder.is_file() and folder.suffix.lower() in VIDEO_EXTS:
        return [folder]
    if folder.is_dir():
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    return []


def pair_videos(targets, backgrounds, mode):
    if mode == "product":
        return [(t, b) for t in targets for b in backgrounds]
    if mode == "one_bg":
        if not backgrounds:
            return []
        return [(t, backgrounds[0]) for t in targets]
    n = min(len(targets), len(backgrounds))
    if len(targets) != len(backgrounds):
        print(f"警告: zip 两侧数量不一致，只处理前 {n} 对")
    return list(zip(targets[:n], backgrounds[:n]))


def scale_tag(kind, value):
    if kind == "factor":
        return f"x{value:.3f}"
    prefix = "s" if kind == "object_short" else "p"
    if abs(value - round(value)) < 1e-6:
        return f"{prefix}{int(round(value)):03d}"
    text = f"{value:g}".replace(".", "p")
    return prefix + text


def build_jobs(cfg):
    if cfg["LABEL_MODE"] != "none":
        values = cfg["TARGET_SHORT_SIDES"] or []
        if not values:
            raise ValueError("有标注时 TARGET_SHORT_SIDES 不能为空")
        kind = "object_short"
    elif cfg["PASTE_SHORT_SIDES"]:
        values = cfg["PASTE_SHORT_SIDES"]
        kind = "paste_short"
    else:
        values = cfg["SCALE_FACTORS"] or []
        if not values:
            raise ValueError("无标注时需要 SCALE_FACTORS 或 PASTE_SHORT_SIDES")
        kind = "factor"
    jobs = []
    for value in values:
        value = float(value)
        if value <= 0:
            raise ValueError(f"尺度必须 > 0，当前 {value}")
        jobs.append({"kind": kind, "value": value, "tag": scale_tag(kind, value)})
    return jobs


def yolo_to_xyxy(cx, cy, bw, bh, img_w, img_h):
    x1 = (cx - bw / 2.0) * img_w
    y1 = (cy - bh / 2.0) * img_h
    x2 = (cx + bw / 2.0) * img_w
    y2 = (cy + bh / 2.0) * img_h
    return x1, y1, x2, y2


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / img_w, cy / img_h, bw / img_w, bh / img_h


def expand_xyxy(x1, y1, x2, y2, img_w, img_h, ratio):
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    nw = bw * (1.0 + float(ratio))
    nh = bh * (1.0 + float(ratio))
    nx1 = max(0.0, cx - nw / 2.0)
    ny1 = max(0.0, cy - nh / 2.0)
    nx2 = min(float(img_w), cx + nw / 2.0)
    ny2 = min(float(img_h), cy + nh / 2.0)
    return nx1, ny1, nx2, ny2


def box_short(box):
    return min(box["x2"] - box["x1"], box["y2"] - box["y1"])


def box_area(box):
    return max(0.0, box["x2"] - box["x1"]) * max(0.0, box["y2"] - box["y1"])


def _as_id_set(values):
    if values is None:
        return None
    return {int(v) for v in values}


def parse_frame_index(stem, video_stem, base):
    """从标签文件名解析源视频帧号。支持 000001、frame_000001、{视频名}_000001。"""
    if stem.isdigit():
        return int(stem) - int(base)
    if stem.startswith("frame_"):
        num = stem[6:]
        if num.isdigit():
            return int(num) - int(base)
    prefix = video_stem + "_"
    if stem.startswith(prefix):
        num = stem[len(prefix):].split("_")[0]
        if num.isdigit():
            return int(num) - int(base)
    return None


def read_yolo_file(path, img_w, img_h, class_ids):
    boxes = []
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    warned = False
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        if (bw > 1.5 or bh > 1.5) and not warned:
            print(f"警告: {path} 的宽高大于 1.5，YOLO 标签应为归一化坐标")
            warned = True
        if class_ids is not None and cls not in class_ids:
            continue
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, img_w, img_h)
        boxes.append({
            "cls": cls,
            "track_id": len(boxes),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return boxes


def load_yolo_dir(label_dir, video_stem, img_w, img_h, cfg):
    label_dir = Path(label_dir)
    class_ids = _as_id_set(cfg["CLASS_IDS"])
    track_ids = _as_id_set(cfg["TRACK_IDS"])
    base = int(cfg["YOLO_FRAME_BASE"])
    dedicated = label_dir / video_stem
    search_dirs = [dedicated] if dedicated.is_dir() else [label_dir]
    by_frame = {}
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.txt")):
            index = parse_frame_index(path.stem, video_stem, base)
            if index is None or index < 0:
                continue
            boxes = read_yolo_file(path, img_w, img_h, class_ids)
            if track_ids is not None:
                boxes = [b for b in boxes if b["track_id"] in track_ids]
                for i, box in enumerate(boxes):
                    box["track_id"] = i
            by_frame[index] = boxes
    return by_frame


def load_mot(path, cfg):
    class_ids = _as_id_set(cfg["CLASS_IDS"])
    track_ids = _as_id_set(cfg["TRACK_IDS"])
    base = int(cfg["MOT_FRAME_BASE"])
    by_frame = {}
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in (line.split(",") if "," in line else line.split())]
        if len(parts) < 6:
            continue
        frame = int(float(parts[0])) - base
        track_id = int(float(parts[1]))
        if track_ids is not None and track_id not in track_ids:
            continue
        x, y, bw, bh = map(float, parts[2:6])
        if len(parts) > 6 and float(parts[6]) == 0:
            continue
        cls = int(float(parts[7])) if len(parts) > 7 else 0
        if class_ids is not None and cls not in class_ids:
            continue
        by_frame.setdefault(frame, []).append({
            "cls": cls,
            "track_id": track_id,
            "x1": x, "y1": y, "x2": x + bw, "y2": y + bh,
        })
    return by_frame


def resolve_label_source(video, cfg):
    mode = cfg["LABEL_MODE"]
    if mode == "none":
        return None
    raw = str(cfg["LABEL_DIR"]).strip()
    if raw:
        return Path(raw)
    parent = video.parent
    if mode == "yolo":
        for cand in (parent / "labels", parent / video.stem):
            if cand.is_dir():
                return cand
        return None
    for cand in (parent / f"{video.stem}.txt", parent / "gt.txt", parent / video.stem / "gt.txt"):
        if cand.is_file():
            return cand
    return None


def load_labels(video, size, cfg):
    """返回 (by_frame, source_path)。无标注时 by_frame 为空字典。"""
    source = resolve_label_source(video, cfg)
    if cfg["LABEL_MODE"] == "none":
        return {}, None
    if source is None:
        print(f"警告: 没有找到 {video.name} 的标注")
        return {}, None
    img_w, img_h = size
    if cfg["LABEL_MODE"] == "yolo":
        if source.is_file():
            print(f"警告: YOLO 标注应为目录，当前是文件: {source}")
            return {}, source
        return load_yolo_dir(source, video.stem, img_w, img_h, cfg), source
    mot_path = source
    if source.is_dir():
        cand = [source / f"{video.stem}.txt", source / "gt.txt", source / video.stem / "gt.txt"]
        mot_path = next((p for p in cand if p.is_file()), None)
        if mot_path is None:
            print(f"警告: 目录里没有 MOT 标注: {source}")
            return {}, source
    return load_mot(mot_path, cfg), mot_path


def select_ref(boxes, cfg):
    if not boxes:
        return None
    rule = cfg["REF_RULE"]
    if rule == "track_id":
        for box in boxes:
            if box["track_id"] == int(cfg["REF_TRACK_ID"]):
                return box
        return None
    if rule == "class":
        cid = int(cfg["REF_CLASS_ID"])
        cands = [box for box in boxes if box["cls"] == cid]
        if not cands:
            return None
        return max(cands, key=box_area)
    if rule == "first":
        return boxes[0]
    return max(boxes, key=box_area)


def find_ref(by_frame, start_idx, cfg):
    for index in sorted(by_frame):
        if index < start_idx:
            continue
        ref = select_ref(by_frame[index], cfg)
        if ref is not None and box_short(ref) >= 1:
            return index, ref
    return None, None


class SequentialCapture:
    """顺序读帧。只在起始位置和循环回绕时 seek，其余帧依次 read。"""

    def __init__(self, path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频: {path}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
        if not fps or fps != fps or fps < 1e-3:
            fps = 25.0
        self.fps = fps
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.next_idx = 0
        self.last_idx = None
        self.last_frame = None
        if self.n <= 0 or self.w <= 0 or self.h <= 0:
            self._measure()

    def _measure(self):
        n = 0
        frame = None
        while True:
            ok, item = self.cap.read()
            if not ok or item is None:
                break
            frame = item
            n += 1
        self.n = n
        if frame is not None:
            self.h, self.w = frame.shape[:2]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.next_idx = 0

    def get(self, index):
        if index is None or index < 0 or index >= self.n:
            return None
        if self.last_idx == index and self.last_frame is not None:
            return self.last_frame.copy()
        if index != self.next_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.next_idx = index
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        self.next_idx = index + 1
        self.last_idx = index
        self.last_frame = frame
        return frame.copy()

    def close(self):
        self.cap.release()


def start_index(fps, n, start_sec):
    if n <= 0:
        return None
    index = int(round(float(start_sec) * float(fps)))
    if index < 0:
        index = 0
    if index >= n:
        return None
    return index


def usable_seconds(fps, n, start_sec):
    index = start_index(fps, n, start_sec)
    if index is None:
        return 0.0
    return (n - index) / float(fps)


def frame_index_at(t_out, fps, n, start_sec, loop):
    """输出时间 t_out 对应的源帧号。不循环时，末尾四舍五入超出的一帧夹到最后一帧。"""
    begin = start_index(fps, n, start_sec)
    if begin is None:
        return None
    usable = n - begin
    off = int(round(float(t_out) * float(fps)))
    if off < 0:
        off = 0
    if loop:
        off %= usable
    elif off >= usable:
        off = usable - 1
    return begin + off


def output_duration(tgt_dur, bg_dur, cfg):
    mode = cfg["DURATION_MODE"]
    if cfg["LOOP"]:
        if mode == "seconds":
            dur = float(cfg["DURATION_SEC"])
        elif mode == "bg":
            dur = bg_dur
        elif mode == "target":
            dur = tgt_dur
        else:
            dur = min(tgt_dur, bg_dur)
    else:
        if mode == "seconds":
            requested = float(cfg["DURATION_SEC"])
        elif mode == "bg":
            requested = bg_dur
        elif mode == "target":
            requested = tgt_dur
        else:
            requested = min(tgt_dur, bg_dur)
        dur = min(requested, tgt_dur, bg_dur)
        if requested > dur + 1e-6:
            print(f"警告: 未开启循环，时长从 {requested:.3f}s 截到 {dur:.3f}s")
    return max(0.0, float(dur))


def plan_bg(bw, bh, out_w, out_h, mode, upscale, rng):
    """决定背景如何变成输出分辨率。随机裁剪窗口在这里只抽一次。"""
    if mode == "resize_stretch":
        if (bw < out_w or bh < out_h) and not upscale:
            return None
        return {"kind": "stretch", "resize_to": (out_w, out_h), "crop_xy": None}

    if mode == "letterbox":
        scale = min(out_w / bw, out_h / bh)
        if scale > 1 and not upscale:
            scale = 1.0
        nw = max(1, min(out_w, int(round(bw * scale))))
        nh = max(1, min(out_h, int(round(bh * scale))))
        return {"kind": "letterbox", "resize_to": (nw, nh), "crop_xy": None}

    scale = 1.0
    if mode == "resize_keep_aspect_crop":
        scale = max(out_w / bw, out_h / bh)
        if scale > 1 and not upscale:
            return None
    elif bw < out_w or bh < out_h:
        if not upscale:
            return None
        scale = max(out_w / bw, out_h / bh)

    nw = int(round(bw * scale))
    nh = int(round(bh * scale))
    if scale != 1:
        nw = max(nw, out_w)
        nh = max(nh, out_h)
    if nw < out_w or nh < out_h:
        return None
    if mode == "random_crop":
        x0 = rng.randint(0, nw - out_w) if nw > out_w else 0
        y0 = rng.randint(0, nh - out_h) if nh > out_h else 0
    else:
        x0 = (nw - out_w) // 2
        y0 = (nh - out_h) // 2
    resize_to = None if abs(scale - 1.0) < 1e-9 else (nw, nh)
    return {"kind": "crop", "resize_to": resize_to, "crop_xy": (x0, y0)}


def ensure_bgr(frame):
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def apply_bg(frame, plan, out_w, out_h, pad_color, interp_down, interp_up):
    work = ensure_bgr(frame)
    resize_to = plan["resize_to"]
    if resize_to is not None and (work.shape[1], work.shape[0]) != resize_to:
        tw, th = resize_to
        shrink = tw < work.shape[1] or th < work.shape[0]
        interp = interp_down if shrink else interp_up
        work = cv2.resize(work, (tw, th), interpolation=interp)
    if plan["kind"] == "letterbox":
        canvas = np.full((out_h, out_w, 3), pad_color, dtype=np.uint8)
        h, w = work.shape[:2]
        x0 = max(0, (out_w - w) // 2)
        y0 = max(0, (out_h - h) // 2)
        w = min(w, out_w - x0)
        h = min(h, out_h - y0)
        canvas[y0:y0 + h, x0:x0 + w] = work[:h, :w]
        return canvas
    if plan["kind"] == "stretch":
        if work.shape[0] != out_h or work.shape[1] != out_w:
            work = cv2.resize(work, (out_w, out_h), interpolation=interp_up)
        return work.copy()
    x0, y0 = plan["crop_xy"]
    h, w = work.shape[:2]
    if w < out_w or h < out_h:
        return None
    x0 = min(max(0, x0), w - out_w)
    y0 = min(max(0, y0), h - out_h)
    return work[y0:y0 + out_h, x0:x0 + out_w].copy()


def choose_interp(scale, cfg):
    name = cfg["INTERP_DOWN"] if scale < 1 else cfg["INTERP_UP"]
    return _INTERP[name]


def feather_mask(height, width, px):
    px = int(px)
    if px <= 0 or height <= 0 or width <= 0:
        return np.ones((height, width), np.float32)
    ys = np.arange(height)
    xs = np.arange(width)
    ys = np.minimum(ys, ys[::-1])
    xs = np.minimum(xs, xs[::-1])
    dist = np.minimum(ys[:, None], xs[None, :]).astype(np.float32)
    return np.clip(dist / float(px), 0.0, 1.0)


def maybe_blur(patch, sigma):
    sigma = float(sigma or 0)
    if sigma <= 0:
        return patch
    ph, pw = patch.shape[:2]
    k = int(round(sigma * 6.0)) | 1
    k = max(3, k)
    limit = min(ph, pw)
    if limit < 3:
        return patch
    if k > limit:
        k = limit if limit % 2 == 1 else limit - 1
    if k < 3:
        return patch
    return cv2.GaussianBlur(patch, (k, k), sigma)


def match_border(src, bg, inner):
    """按外扩环的均值/方差对齐背景，框内部像素保持不变。"""
    h, w = src.shape[:2]
    mask = np.ones((h, w), dtype=bool)
    x1, y1, x2, y2 = inner
    ix1 = max(0, int(np.floor(x1)))
    iy1 = max(0, int(np.floor(y1)))
    ix2 = min(w, int(np.ceil(x2)))
    iy2 = min(h, int(np.ceil(y2)))
    if ix2 > ix1 and iy2 > iy1:
        mask[iy1:iy2, ix1:ix2] = False
    if int(mask.sum()) < 8:
        return src
    out = src.astype(np.float32)
    back = bg.astype(np.float32)
    for c in range(3):
        s = out[:, :, c][mask]
        d = back[:, :, c][mask]
        ss = float(s.std())
        if ss < 1e-3:
            gain = 1.0
            bias = float(d.mean() - s.mean())
        else:
            gain = float(d.std()) / ss
            bias = float(d.mean() - s.mean() * gain)
        channel = out[:, :, c]
        channel[mask] = channel[mask] * gain + bias
    return np.clip(out, 0, 255).astype(np.uint8)


def blend_patch(canvas, patch, x0, y0, feather_px, inner_box, color_match):
    ch, cw = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    cx1, cy1 = max(0, int(x0)), max(0, int(y0))
    cx2, cy2 = min(cw, int(x0) + pw), min(ch, int(y0) + ph)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    px1 = cx1 - int(x0)
    py1 = cy1 - int(y0)
    px2 = px1 + (cx2 - cx1)
    py2 = py1 + (cy2 - cy1)
    src = patch[py1:py2, px1:px2]
    if color_match == "border" and inner_box is not None:
        shifted = (
            inner_box[0] - px1, inner_box[1] - py1,
            inner_box[2] - px1, inner_box[3] - py1,
        )
        src = match_border(src, canvas[cy1:cy2, cx1:cx2], shifted)
    if feather_px and int(feather_px) > 0:
        alpha = feather_mask(ph, pw, feather_px)[py1:py2, px1:px2][..., None]
        dst = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
        mixed = src.astype(np.float32) * alpha + dst * (1.0 - alpha)
        canvas[cy1:cy2, cx1:cx2] = np.clip(mixed, 0, 255).astype(np.uint8)
    else:
        canvas[cy1:cy2, cx1:cx2] = src


def visible_box(x1, y1, x2, y2, img_w, img_h, min_ratio):
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0:
        return None
    ix1 = max(0.0, x1)
    iy1 = max(0.0, y1)
    ix2 = min(float(img_w), x2)
    iy2 = min(float(img_h), y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter / area < float(min_ratio):
        return None
    if ix2 - ix1 < 0.5 or iy2 - iy1 < 0.5:
        return None
    return ix1, iy1, ix2, iy2


def clamp_center(cx, cy, bw, bh, img_w, img_h):
    if bw >= img_w:
        cx = img_w / 2.0
    else:
        cx = min(max(cx, bw / 2.0), img_w - bw / 2.0)
    if bh >= img_h:
        cy = img_h / 2.0
    else:
        cy = min(max(cy, bh / 2.0), img_h - bh / 2.0)
    return cx, cy


def sample_anchor(cfg, rng, out_w, out_h):
    if cfg["PLACE_XY"] is not None:
        x, y = cfg["PLACE_XY"]
        return float(x), float(y)
    x0, y0, x1, y1 = cfg["PLACE_REGION"]
    return rng.uniform(x0 * out_w, x1 * out_w), rng.uniform(y0 * out_h, y1 * out_h)


def scaled_content_size(paste_mode, box, scale, expand, fw, fh):
    if paste_mode == "full_frame" or box is None:
        return fw * scale, fh * scale
    x1, y1, x2, y2 = expand_xyxy(box["x1"], box["y1"], box["x2"], box["y2"], fw, fh, expand)
    return (x2 - x1) * scale, (y2 - y1) * scale


def job_scale(job, ref, fw, fh):
    if job["kind"] == "factor":
        return float(job["value"])
    if job["kind"] == "paste_short":
        short = min(fw, fh)
        return float(job["value"]) / max(short, 1e-6)
    short = box_short(ref)
    return float(job["value"]) / max(short, 1e-6)


def hold_origin(ox, oy, ref, scale, out_w, out_h):
    cx = ox + (ref["x1"] + ref["x2"]) / 2.0 * scale
    cy = oy + (ref["y1"] + ref["y2"]) / 2.0 * scale
    bw = (ref["x2"] - ref["x1"]) * scale
    bh = (ref["y2"] - ref["y1"]) * scale
    ncx, ncy = clamp_center(cx, cy, bw, bh, out_w, out_h)
    return ox + (ncx - cx), oy + (ncy - cy)


def origin_for_frame(state, ref, scale, t, cfg, out_w, out_h):
    vx, vy = cfg["VELOCITY"]
    ax = state["anchor"][0] + float(vx) * t
    ay = state["anchor"][1] + float(vy) * t
    if ref is None:
        return state["ox"], state["oy"]
    if cfg["MOTION"] == "lock":
        cx = (ref["x1"] + ref["x2"]) / 2.0
        cy = (ref["y1"] + ref["y2"]) / 2.0
        ox = ax - cx * scale
        oy = ay - cy * scale
    else:
        ox = ax - state["ref0_cx"] * scale
        oy = ay - state["ref0_cy"] * scale
    if cfg["EDGE_POLICY"] == "hold":
        ox, oy = hold_origin(ox, oy, ref, scale, out_w, out_h)
    return ox, oy


def paste_bbox(canvas, frame, box, scale, ox, oy, cfg):
    src_h, src_w = frame.shape[:2]
    out_h, out_w = canvas.shape[:2]
    if box["x2"] <= 0 or box["y2"] <= 0 or box["x1"] >= src_w or box["y1"] >= src_h:
        return None
    ex1, ey1, ex2, ey2 = expand_xyxy(
        box["x1"], box["y1"], box["x2"], box["y2"], src_w, src_h, cfg["EXPAND_RATIO"]
    )
    ix1 = min(max(0, int(round(ex1))), src_w - 1)
    iy1 = min(max(0, int(round(ey1))), src_h - 1)
    ix2 = min(max(ix1 + 1, int(round(ex2))), src_w)
    iy2 = min(max(iy1 + 1, int(round(ey2))), src_h)
    patch = frame[iy1:iy2, ix1:ix2]
    if patch.size == 0:
        return None
    nw = max(1, int(round(patch.shape[1] * scale)))
    nh = max(1, int(round(patch.shape[0] * scale)))
    if nw > out_w or nh > out_h:
        return "overflow"
    interp = choose_interp(scale, cfg)
    resized = cv2.resize(patch, (nw, nh), interpolation=interp)
    resized = maybe_blur(resized, cfg["BLUR_SIGMA"])
    x0 = int(round(ox + ix1 * scale))
    y0 = int(round(oy + iy1 * scale))
    gx1 = x0 + (box["x1"] - ix1) * scale
    gy1 = y0 + (box["y1"] - iy1) * scale
    gx2 = x0 + (box["x2"] - ix1) * scale
    gy2 = y0 + (box["y2"] - iy1) * scale
    clipped = visible_box(gx1, gy1, gx2, gy2, out_w, out_h, cfg["MIN_VISIBLE_RATIO"])
    if clipped is None:
        return None
    inner = (
        (box["x1"] - ix1) * scale,
        (box["y1"] - iy1) * scale,
        (box["x2"] - ix1) * scale,
        (box["y2"] - iy1) * scale,
    )
    blend_patch(canvas, resized, x0, y0, cfg["FEATHER_PX"], inner, cfg["COLOR_MATCH"])
    return {
        "x1": clipped[0], "y1": clipped[1], "x2": clipped[2], "y2": clipped[3],
        "cls": box["cls"], "track_id": box["track_id"],
    }


def paste_full(canvas, frame, boxes, scale, ox, oy, cfg):
    src_h, src_w = frame.shape[:2]
    out_h, out_w = canvas.shape[:2]
    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    if nw > out_w or nh > out_h:
        return "overflow"
    interp = choose_interp(scale, cfg)
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    resized = maybe_blur(resized, cfg["BLUR_SIGMA"])
    x0 = int(round(ox))
    y0 = int(round(oy))
    blend_patch(canvas, resized, x0, y0, cfg["FEATHER_PX"], None, "none")
    labels = []
    for box in boxes:
        gx1 = x0 + box["x1"] * scale
        gy1 = y0 + box["y1"] * scale
        gx2 = x0 + box["x2"] * scale
        gy2 = y0 + box["y2"] * scale
        clipped = visible_box(gx1, gy1, gx2, gy2, out_w, out_h, cfg["MIN_VISIBLE_RATIO"])
        if clipped is None:
            continue
        labels.append({
            "x1": clipped[0], "y1": clipped[1], "x2": clipped[2], "y2": clipped[3],
            "cls": box["cls"], "track_id": box["track_id"],
        })
    return labels


def scale_meaning(kind):
    if kind == "object_short":
        return "object_short_side"
    if kind == "paste_short":
        return "paste_frame_short_side_not_object"
    return "scale_factor_not_object_short_side"


def init_state(job, ref, fw, fh, cfg, rng, out_w, out_h):
    scale = job_scale(job, ref, fw, fh)
    if ref is None:
        ref = {"x1": 0.0, "y1": 0.0, "x2": float(fw), "y2": float(fh), "cls": -1, "track_id": -1}
    ref0_cx = (ref["x1"] + ref["x2"]) / 2.0
    ref0_cy = (ref["y1"] + ref["y2"]) / 2.0
    anchor = sample_anchor(cfg, rng, out_w, out_h)
    if cfg["EDGE_POLICY"] == "hold":
        bw = (ref["x2"] - ref["x1"]) * scale
        bh = (ref["y2"] - ref["y1"]) * scale
        anchor = clamp_center(anchor[0], anchor[1], bw, bh, out_w, out_h)
    ox = anchor[0] - ref0_cx * scale
    oy = anchor[1] - ref0_cy * scale
    return {
        "scale": scale,
        "scale_min": scale,
        "scale_max": scale,
        "anchor": anchor,
        "ref0_cx": ref0_cx,
        "ref0_cy": ref0_cy,
        "ox": ox,
        "oy": oy,
        "objs": {},
        "overflow_warned": False,
        "ref_cls": ref.get("cls", -1),
        "ref_track": ref.get("track_id", -1),
        "ref_short": box_short(ref),
    }


def ensure_independent(state, box, job, cfg, rng, out_w, out_h):
    tid = box["track_id"]
    if tid in state["objs"]:
        item = state["objs"][tid]
        if cfg["SCALE_LOCK"] == "per_frame" and job["kind"] == "object_short":
            short = box_short(box)
            if short >= 1:
                item["scale"] = float(job["value"]) / short
        return item
    if job["kind"] == "object_short":
        scale = float(job["value"]) / max(box_short(box), 1e-6)
    else:
        scale = state["scale"]
    if cfg["PLACE_XY"] is not None and not state["objs"]:
        anchor = (float(cfg["PLACE_XY"][0]), float(cfg["PLACE_XY"][1]))
    else:
        anchor = sample_anchor({"PLACE_XY": None, "PLACE_REGION": cfg["PLACE_REGION"]}, rng, out_w, out_h)
    bw = (box["x2"] - box["x1"]) * scale
    bh = (box["y2"] - box["y1"]) * scale
    if cfg["EDGE_POLICY"] == "hold":
        anchor = clamp_center(anchor[0], anchor[1], bw, bh, out_w, out_h)
    item = {
        "scale": scale,
        "anchor": anchor,
        "c0": ((box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0),
    }
    state["objs"][tid] = item
    state["scale_min"] = min(state["scale_min"], scale)
    state["scale_max"] = max(state["scale_max"], scale)
    return item


def independent_origin(item, box, t, cfg, out_w, out_h):
    vx, vy = cfg["VELOCITY"]
    ax = item["anchor"][0] + float(vx) * t
    ay = item["anchor"][1] + float(vy) * t
    cx = (box["x1"] + box["x2"]) / 2.0
    cy = (box["y1"] + box["y2"]) / 2.0
    scale = item["scale"]
    if cfg["MOTION"] == "lock":
        dcx, dcy = ax, ay
    else:
        dcx = ax + (cx - item["c0"][0]) * scale
        dcy = ay + (cy - item["c0"][1]) * scale
    if cfg["EDGE_POLICY"] == "hold":
        bw = (box["x2"] - box["x1"]) * scale
        bh = (box["y2"] - box["y1"]) * scale
        dcx, dcy = clamp_center(dcx, dcy, bw, bh, out_w, out_h)
    return dcx - cx * scale, dcy - cy * scale, scale


def update_locked_scale(state, boxes, job, cfg):
    scale = state["scale"]
    if cfg["SCALE_LOCK"] == "per_frame" and job["kind"] == "object_short" and boxes:
        ref = select_ref(boxes, cfg)
        if ref is not None and box_short(ref) >= 1:
            scale = float(job["value"]) / box_short(ref)
            state["scale"] = scale
    state["scale_min"] = min(state["scale_min"], scale)
    state["scale_max"] = max(state["scale_max"], scale)
    return scale


def render_frame(canvas, frame, boxes, state, t, job, cfg):
    """把当前目标帧贴到画布上，返回保留下来的真值框。"""
    out_h, out_w = canvas.shape[:2]
    src_h, src_w = frame.shape[:2]
    paste_mode = cfg["PASTE_MODE"]
    layout = cfg["LAYOUT"]
    labels = []

    if paste_mode == "bbox" and layout == "independent":
        for box in sorted(boxes, key=lambda b: b["track_id"]):
            item = ensure_independent(state, box, job, cfg, state["rng"], out_w, out_h)
            ox, oy, scale = independent_origin(item, box, t, cfg, out_w, out_h)
            pasted = paste_bbox(canvas, frame, box, scale, ox, oy, cfg)
            if pasted == "overflow":
                if not state["overflow_warned"]:
                    print("警告: 有目标缩放后比画布还大，该目标已跳过")
                    state["overflow_warned"] = True
                continue
            if pasted is not None:
                labels.append(pasted)
        return labels

    if boxes and cfg["LABEL_MODE"] != "none":
        ref = select_ref(boxes, cfg)
    else:
        ref = {"x1": 0.0, "y1": 0.0, "x2": float(src_w), "y2": float(src_h), "cls": -1, "track_id": -1}
    scale = update_locked_scale(state, boxes, job, cfg)
    ox, oy = origin_for_frame(state, ref, scale, t, cfg, out_w, out_h)
    state["ox"], state["oy"] = ox, oy

    if paste_mode == "full_frame":
        pasted = paste_full(canvas, frame, boxes, scale, ox, oy, cfg)
        if pasted == "overflow":
            if not state["overflow_warned"]:
                print("警告: 整帧缩放后比画布还大，该帧未贴目标")
                state["overflow_warned"] = True
            return []
        return pasted

    for box in sorted(boxes, key=lambda b: b["track_id"]):
        pasted = paste_bbox(canvas, frame, box, scale, ox, oy, cfg)
        if pasted == "overflow":
            if not state["overflow_warned"]:
                print("警告: 有目标缩放后比画布还大，该目标已跳过")
                state["overflow_warned"] = True
            continue
        if pasted is not None:
            labels.append(pasted)
    return labels


def draw_boxes(image, labels):
    vis = image.copy()
    for box in labels:
        p1 = (int(round(box["x1"])), int(round(box["y1"])))
        p2 = (int(round(box["x2"])), int(round(box["y2"])))
        cv2.rectangle(vis, p1, p2, (0, 255, 0), 1)
    return vis


def safe_imwrite(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def write_yolo_frame(path, labels, img_w, img_h):
    lines = []
    for box in labels:
        cx, cy, bw, bh = xyxy_to_yolo(box["x1"], box["y1"], box["x2"], box["y2"], img_w, img_h)
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"{int(box['cls'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    Path(path).write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")


def mot_line(frame_no, box):
    x = box["x1"]
    y = box["y1"]
    bw = box["x2"] - box["x1"]
    bh = box["y2"] - box["y1"]
    return (
        f"{frame_no},{int(box['track_id'])},{x:.2f},{y:.2f},{bw:.2f},{bh:.2f},"
        f"1,{int(box['cls'])},1\n"
    )


def ffmpeg_x264_available():
    global _FFMPEG_OK
    if _FFMPEG_OK is not None:
        return _FFMPEG_OK
    if shutil.which("ffmpeg") is None:
        _FFMPEG_OK = False
        return False
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        _FFMPEG_OK = False
        return False
    _FFMPEG_OK = result.returncode == 0 and "libx264" in result.stdout
    return _FFMPEG_OK


class FfmpegWriter:
    def __init__(self, path, width, height, fps, crf):
        self.width = width
        self.height = height
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{float(fps):.6f}",
            "-i", "-", "-an",
            "-c:v", "libx264", "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
            str(path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        self._err = []
        self._th = threading.Thread(target=self._drain, daemon=True)
        self._th.start()

    def _drain(self):
        data = self.proc.stderr.read()
        if data:
            self._err.append(data.decode("utf-8", "replace")[-2000:])

    def write(self, frame):
        if self.proc.poll() is not None:
            raise RuntimeError("ffmpeg 已退出: " + "".join(self._err))
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise RuntimeError(f"帧尺寸 {frame.shape[1]}x{frame.shape[0]} 与输出 {self.width}x{self.height} 不一致")
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        code = self.proc.wait()
        self._th.join(timeout=2)
        if code != 0:
            raise RuntimeError(f"ffmpeg 编码失败 ({code}): {''.join(self._err)}")


class CvWriter:
    def __init__(self, path, width, height, fps, fourcc):
        self.width = width
        self.height = height
        self.writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (width, height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"OpenCV 无法写视频: {path}")

    def write(self, frame):
        self.writer.write(np.ascontiguousarray(frame))

    def close(self):
        self.writer.release()


def make_writer(path, width, height, fps, cfg):
    global _FFMPEG_WARNED
    even = width % 2 == 0 and height % 2 == 0
    if even and ffmpeg_x264_available():
        return FfmpegWriter(path, width, height, fps, cfg["FFMPEG_CRF"]), "ffmpeg"
    if not _FFMPEG_WARNED:
        if not even:
            print("警告: 输出宽高不是偶数，跳过 ffmpeg，改用 OpenCV mp4v")
        else:
            print("警告: 未找到带 libx264 的 ffmpeg，改用 OpenCV mp4v。低码率可能损伤小目标")
        _FFMPEG_WARNED = True
    return CvWriter(path, width, height, fps, cfg["FOURCC"]), "opencv"


def unique_stem(folder, stem, suffix):
    path = folder / f"{stem}{suffix}"
    k = 2
    while path.exists():
        path = folder / f"{stem}_{k}{suffix}"
        k += 1
    return path


def content_too_big(paste_mode, ref, scale, cfg, fw, fh, out_w, out_h):
    pw, ph = scaled_content_size(paste_mode, ref, scale, cfg["EXPAND_RATIO"], fw, fh)
    return pw > out_w or ph > out_h, pw, ph


def simulate_pair(tgt_path, bg_path, job, cfg, rng):
    """合成一对视频的一档尺度。跳过时返回 None。"""
    out_w, out_h = cfg["OUT_SIZE"]
    tgt = SequentialCapture(tgt_path)
    bg = SequentialCapture(bg_path)
    writer = None
    try:
        if tgt.n <= 0 or bg.n <= 0:
            print(f"跳过: 视频没有帧 {tgt_path.name} / {bg_path.name}")
            return None
        tgt_start = start_index(tgt.fps, tgt.n, cfg["TGT_START_SEC"])
        bg_start = start_index(bg.fps, bg.n, cfg["BG_START_SEC"])
        if tgt_start is None or bg_start is None:
            print(f"跳过: 起始时间超过视频长度 {tgt_path.name} / {bg_path.name}")
            return None

        labels, label_src = load_labels(tgt_path, (tgt.w, tgt.h), cfg)
        paste_mode = cfg["PASTE_MODE"]
        local = dict(cfg)
        if paste_mode == "bbox" and local["LABEL_MODE"] == "none":
            print(f"警告: {tgt_path.name} 无框，bbox 退化为整帧贴图")
            paste_mode = "full_frame"
            local["PASTE_MODE"] = "full_frame"
        if paste_mode == "full_frame" and local["LAYOUT"] == "independent":
            print("警告: 整帧贴图不使用 independent，已改为 preserve")
            local["LAYOUT"] = "preserve"

        ref_index, ref = (None, None)
        if local["LABEL_MODE"] != "none":
            ref_index, ref = find_ref(labels, tgt_start, local)
            if job["kind"] == "object_short" and ref is None:
                print(f"跳过 {tgt_path.name} {job['tag']}: 没有可用参考框")
                return None

        scale = job_scale(job, ref, tgt.w, tgt.h)
        too_big, pw, ph = content_too_big(paste_mode, ref, scale, local, tgt.w, tgt.h, out_w, out_h)
        if too_big:
            print(
                f"跳过 {tgt_path.name} {job['tag']}: 缩放后贴块 {pw:.1f}x{ph:.1f} "
                f"大于画布 {out_w}x{out_h}"
            )
            return None

        bg_plan = plan_bg(bg.w, bg.h, out_w, out_h, local["BG_FIT"], local["BG_UPSCALE"], rng)
        if bg_plan is None:
            print(f"跳过: 背景 {bg_path.name} 无法适配到 {out_w}x{out_h}（可打开 BG_UPSCALE 或换 BG_FIT）")
            return None

        tgt_dur = usable_seconds(tgt.fps, tgt.n, local["TGT_START_SEC"])
        bg_dur = usable_seconds(bg.fps, bg.n, local["BG_START_SEC"])
        dur = output_duration(tgt_dur, bg_dur, local)
        out_fps = float(local["OUT_FPS"]) if local["OUT_FPS"] else bg.fps
        n_frames = int(round(dur * out_fps))
        if n_frames < 1 or dur <= 0:
            print(f"跳过: 输出时长为 0 ({tgt_path.name})")
            return None

        state = init_state(job, ref, tgt.w, tgt.h, local, rng, out_w, out_h)
        state["rng"] = rng
        out_dir = Path(local["OUT_DIR"])
        video_dir = out_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{tgt_path.stem}_on_{bg_path.stem}_{job['tag']}"
        video_path = unique_stem(video_dir, stem, ".mp4")
        name = video_path.stem

        write_yolo = local["LABEL_MODE"] != "none" and local["LABEL_FORMAT"] in {"yolo", "both"}
        write_mot = local["LABEL_MODE"] != "none" and local["LABEL_FORMAT"] in {"mot", "both"}
        yolo_dir = out_dir / "labels_yolo" / name
        mot_path = out_dir / "labels_mot" / f"{name}.txt"
        preview_dir = out_dir / "preview"
        frame_dir = out_dir / "frames" / name
        if write_yolo:
            yolo_dir.mkdir(parents=True, exist_ok=True)
        if write_mot:
            mot_path.parent.mkdir(parents=True, exist_ok=True)
        if local["SAVE_FRAMES"]:
            frame_dir.mkdir(parents=True, exist_ok=True)

        interp_down = _INTERP[local["INTERP_DOWN"]]
        interp_up = _INTERP[local["INTERP_UP"]]
        pad = tuple(int(v) for v in local["BG_PAD_COLOR"])
        writer, writer_kind = make_writer(video_path, out_w, out_h, out_fps, local)
        mot_lines = []
        written = 0
        first_short = None

        for i in tqdm(range(n_frames), desc=name, leave=False):
            t = i / out_fps
            bg_i = frame_index_at(t, bg.fps, bg.n, local["BG_START_SEC"], local["LOOP"])
            tgt_i = frame_index_at(t, tgt.fps, tgt.n, local["TGT_START_SEC"], local["LOOP"])
            bg_frame = bg.get(bg_i)
            tgt_frame = tgt.get(tgt_i)
            if bg_frame is None or tgt_frame is None:
                print(f"警告: {name} 在第 {i} 帧读取失败，提前结束")
                break
            canvas = apply_bg(bg_frame, bg_plan, out_w, out_h, pad, interp_down, interp_up)
            if canvas is None:
                print(f"警告: 背景帧无法适配，提前结束 {name}")
                break
            boxes = labels.get(tgt_i, []) if local["LABEL_MODE"] != "none" else []
            placed = render_frame(canvas, tgt_frame, boxes, state, t, job, local)
            if canvas.shape[0] != out_h or canvas.shape[1] != out_w:
                raise RuntimeError(f"画布尺寸异常: {canvas.shape}")
            writer.write(canvas)
            if write_yolo:
                write_yolo_frame(yolo_dir / f"{i:06d}.txt", placed, out_w, out_h)
            if write_mot:
                frame_no = i + int(local["MOT_FRAME_BASE"])
                for box in placed:
                    mot_lines.append(mot_line(frame_no, box))
            if local["SAVE_FRAMES"]:
                safe_imwrite(frame_dir / f"{i:06d}.jpg", canvas)
            if i < int(local["PREVIEW_FRAMES"]):
                safe_imwrite(preview_dir / f"{name}_f{i:06d}.jpg", draw_boxes(canvas, placed))
            if placed and first_short is None:
                first_short = min(b["x2"] - b["x1"] for b in placed)
                first_short = min(first_short, min(b["y2"] - b["y1"] for b in placed))
            written += 1

        writer.close()
        writer = None
        if write_mot:
            mot_path.write_text("".join(mot_lines), encoding="utf-8")
        if written == 0:
            print(f"跳过: {name} 没有写出任何帧")
            video_path.unlink(missing_ok=True)
            return None

        meta = {
            "tgt": str(tgt_path),
            "bg": str(bg_path),
            "label_source": "" if label_src is None else str(label_src),
            "label_mode": local["LABEL_MODE"],
            "paste_mode": paste_mode,
            "layout": local["LAYOUT"],
            "motion": local["MOTION"],
            "edge_policy": local["EDGE_POLICY"],
            "scale_lock": local["SCALE_LOCK"],
            "scale_meaning": scale_meaning(job["kind"]),
            "configured_value": job["value"],
            "scale_first": f"{state['scale']:.8f}",
            "scale_min": f"{state['scale_min']:.8f}",
            "scale_max": f"{state['scale_max']:.8f}",
            "ref_frame": "" if ref_index is None else ref_index,
            "ref_class": state["ref_cls"],
            "ref_track": state["ref_track"],
            "ref_short_src": f"{state['ref_short']:.4f}",
            "first_output_box_short_px": "" if first_short is None else f"{first_short:.4f}",
            "out_size": f"{out_w}x{out_h}",
            "fps": f"{out_fps:.6f}",
            "n_frames": written,
            "writer": writer_kind,
            "note": (
                "configured_value 是目标短边像素"
                if job["kind"] == "object_short"
                else "configured_value 不是目标短边，只描述整帧缩了多少"
            ),
        }
        meta_dir = out_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta_path = meta_dir / f"{name}.txt"
        meta_path.write_text(
            "\n".join(f"{k}={v}" for k, v in meta.items()) + "\n",
            encoding="utf-8",
        )
        print(f"写出 {video_path}  ({written} 帧, {writer_kind})")
        return {"video": video_path, "meta": meta_path, "name": name, "frames": written}
    finally:
        tgt.close()
        bg.close()
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                print(f"警告: 关闭视频写入失败: {exc}")


def run(cfg=None):
    cfg = normalize(cfg)
    targets = list_videos(cfg["TGT_VIDEO"])
    backgrounds = list_videos(cfg["BG_VIDEO"])
    if not targets or not backgrounds:
        print("请在脚本顶部配置 TGT_VIDEO、BG_VIDEO，路径下需要有视频文件")
        return []
    if not str(cfg["OUT_DIR"]).strip():
        print("请在脚本顶部配置 OUT_DIR")
        return []
    pairs = pair_videos(targets, backgrounds, cfg["PAIR_MODE"])
    jobs = build_jobs(cfg)
    rng = random.Random(int(cfg["SEED"]))
    done = []
    for tgt, bg in pairs:
        for job in jobs:
            try:
                item = simulate_pair(tgt, bg, job, cfg, rng)
            except Exception as exc:
                print(f"失败 {tgt.name} x {bg.name} {job['tag']}: {exc}")
                continue
            if item is not None:
                done.append(item)
    print(f"完成 {len(done)} 条视频，输出目录: {cfg['OUT_DIR']}")
    return done


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _write_video(path, frames, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"无法写测试视频: {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def _read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h, frames


def _yolo_boxes(path, img_w, img_h):
    text = Path(path).read_text(encoding="utf-8")
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = map(float, line.split()[:5])
        boxes.append((cls, cx * img_w, cy * img_h, bw * img_w, bh * img_h))
    return boxes


def _paint_box(img, x, y, bw, bh, color):
    h, w = img.shape[:2]
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w, int(x + bw))
    y2 = min(h, int(y + bh))
    img[y1:y2, x1:x2] = color


def _make_labeled_clip(folder, name, size, fps, frame_boxes, colors=None):
    """frame_boxes: 每帧一个列表，元素为 (x, y, w, h, cls)。"""
    w, h = size
    frames = []
    label_dir = Path(folder) / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    for i, boxes in enumerate(frame_boxes):
        img = np.zeros((h, w, 3), np.uint8)
        color = (40, 40, 40) if not colors else colors[i]
        img[:] = color
        # colors 用来给整帧（含目标）打上可辨认的颜色，方便核对取到了哪一帧
        box_color = color if colors else (0, 255, 255)
        for x, y, bw, bh, cls in boxes:
            _paint_box(img, x, y, bw, bh, box_color)
        frames.append(img)
        lines = []
        for x, y, bw, bh, cls in boxes:
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
        (label_dir / f"{i:06d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    video = Path(folder) / f"{name}.avi"
    _write_video(video, frames, fps)
    return video, label_dir


def _make_bg(path, size, n, fps, painter):
    w, h = size
    frames = [painter(i, np.zeros((h, w, 3), np.uint8)) for i in range(n)]
    _write_video(path, frames, fps)


def _base_cfg(root, **kwargs):
    cfg = {
        "TGT_VIDEO": "",
        "BG_VIDEO": "",
        "OUT_DIR": str(root),
        "LABEL_MODE": "yolo",
        "LABEL_DIR": "",
        "TARGET_SHORT_SIDES": [8],
        "SCALE_FACTORS": [0.5],
        "PASTE_SHORT_SIDES": None,
        "PASTE_MODE": "bbox",
        "EXPAND_RATIO": 0.0,
        "LAYOUT": "preserve",
        "MOTION": "lock",
        "PLACE_XY": (100, 80),
        "VELOCITY": (0.0, 0.0),
        "EDGE_POLICY": "clip",
        "OUT_SIZE": (200, 160),
        "BG_FIT": "center_crop",
        "BG_UPSCALE": False,
        "OUT_FPS": 10,
        "DURATION_MODE": "min",
        "LOOP": False,
        "BG_START_SEC": 0.0,
        "TGT_START_SEC": 0.0,
        "FEATHER_PX": 0,
        "BLUR_SIGMA": 0.0,
        "COLOR_MATCH": "none",
        "LABEL_FORMAT": "both",
        "PREVIEW_FRAMES": 2,
        "SAVE_FRAMES": False,
        "SEED": 42,
        "SCALE_LOCK": "first_frame",
        "REF_RULE": "largest",
    }
    cfg.update(kwargs)
    return cfg


def _shorts(out_dir, name, img_w, img_h):
    folder = Path(out_dir) / "labels_yolo" / name
    files = sorted(folder.glob("*.txt"))
    seq = []
    for path in files:
        boxes = _yolo_boxes(path, img_w, img_h)
        if not boxes:
            seq.append([])
            continue
        seq.append([(b[3], b[4], b[1], b[2]) for b in boxes])  # w, h, cx, cy
    return seq


def smoke_test():
    """用合成视频检查尺度、贴图位置和跨帧连续性。"""
    import tempfile

    rng = random.Random(0)
    plan = plan_bg(200, 100, 50, 40, "center_crop", False, rng)
    frame = np.full((100, 200, 3), (10, 20, 30), np.uint8)
    fitted = apply_bg(frame, plan, 50, 40, (0, 0, 0), cv2.INTER_AREA, cv2.INTER_LINEAR)
    _check(fitted is not None and fitted.shape == (40, 50, 3), "center_crop 输出尺寸不对")
    _check(plan_bg(20, 10, 50, 40, "center_crop", False, rng) is None, "小背景在不允许放大时应失败")
    letter = plan_bg(20, 10, 50, 40, "letterbox", False, rng)
    lettered = apply_bg(frame[:10, :20], letter, 50, 40, (1, 2, 3), cv2.INTER_AREA, cv2.INTER_LINEAR)
    _check(lettered.shape == (40, 50, 3), "letterbox 输出尺寸不对")
    stretched = plan_bg(20, 10, 50, 40, "resize_stretch", True, rng)
    stretched_img = apply_bg(frame[:10, :20], stretched, 50, 40, (0, 0, 0), cv2.INTER_AREA, cv2.INTER_LINEAR)
    _check(stretched_img.shape == (40, 50, 3), "stretch 输出尺寸不对")
    pairs = pair_videos([Path("a.mp4"), Path("b.mp4")], [Path("c.mp4")], "one_bg")
    _check(len(pairs) == 2 and pairs[1][1].name == "c.mp4", "one_bg 配对不对")

    root = Path(tempfile.mkdtemp(prefix="simvid_"))
    try:
        bg_path = root / "bg.avi"

        def paint_bg(i, img):
            xs = np.arange(img.shape[1], dtype=np.int32)
            img[:, :, 0] = (xs % 256).astype(np.uint8)
            img[:, :, 1] = (xs // 256).astype(np.uint8)
            img[:, :, 2] = 90
            return img

        _make_bg(bg_path, (320, 240), 10, 10, paint_bg)

        n = 10
        moving = []
        for i in range(n):
            moving.append([(30 + 4 * i, 40, 40, 20, 0)])
        tgt_dir = root / "tgt_move"
        tgt_video, label_dir = _make_labeled_clip(tgt_dir, "obj", (160, 120), 10, moving)

        lock_dir = root / "out_lock"
        run(_base_cfg(
            lock_dir,
            TGT_VIDEO=str(tgt_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(label_dir),
            MOTION="lock",
            EXPAND_RATIO=0.5,
            FEATHER_PX=3,
            BLUR_SIGMA=0.6,
            COLOR_MATCH="border",
        ))
        lock_name = "obj_on_bg_s008"
        w, h, frames = _read_video(lock_dir / "videos" / f"{lock_name}.mp4")
        _check((w, h) == (200, 160), f"lock 分辨率 {w}x{h}")
        _check(len(frames) == n, f"lock 帧数 {len(frames)} != {n}")
        seq = _shorts(lock_dir, lock_name, 200, 160)
        centers = []
        for i, items in enumerate(seq):
            _check(len(items) == 1, f"lock 第 {i} 帧框数量 {len(items)}")
            bw, bh, cx, cy = items[0]
            short = min(bw, bh)
            _check(abs(short - 8) <= 1.5, f"lock 短边 {short} 偏离 8")
            _check(abs(cx - 100) <= 1.5 and abs(cy - 80) <= 1.5, f"lock 中心 {(cx, cy)}")
            centers.append((cx, cy))
        jumps = [abs(centers[i][0] - centers[i - 1][0]) + abs(centers[i][1] - centers[i - 1][1]) for i in range(1, len(centers))]
        _check(max(jumps) < 2.0, f"lock 中心跳变 {max(jumps)}")
        _check((lock_dir / "preview" / f"{lock_name}_f000000.jpg").is_file(), "缺少预览图")
        meta = (lock_dir / "meta" / f"{lock_name}.txt").read_text(encoding="utf-8")
        _check("scale_meaning=object_short_side" in meta, "meta 没有标出目标短边")
        mot = (lock_dir / "labels_mot" / f"{lock_name}.txt").read_text(encoding="utf-8")
        _check(mot.splitlines()[0].startswith("1,"), "MOT 帧号不是从 1 开始")

        src_dir = root / "out_source"
        run(_base_cfg(
            src_dir,
            TGT_VIDEO=str(tgt_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(label_dir),
            MOTION="source",
            EXPAND_RATIO=0.0,
        ))
        src_seq = _shorts(src_dir, lock_name, 200, 160)
        xs = [items[0][2] for items in src_seq]
        _check(xs[-1] - xs[0] > 8, f"source 位移过小 {xs[0]} -> {xs[-1]}")
        _check(all(xs[i] - xs[i - 1] >= -0.6 for i in range(1, len(xs))), f"source 中心来回跳 {xs}")

        grow = []
        for i in range(6):
            short = 20 + 4 * i
            grow.append([(10, 20, short * 2, short, 0)])
        grow_video, grow_labels = _make_labeled_clip(root / "tgt_grow", "grow", (160, 120), 10, grow)
        grow_dir = root / "out_grow"
        run(_base_cfg(
            grow_dir,
            TGT_VIDEO=str(grow_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(grow_labels),
            TARGET_SHORT_SIDES=[10],
            SCALE_LOCK="per_frame",
            MOTION="lock",
            DURATION_MODE="target",
        ))
        grow_name = "grow_on_bg_s010"
        grow_seq = _shorts(grow_dir, grow_name, 200, 160)
        _check(len(grow_seq) == 6, f"per_frame 帧数 {len(grow_seq)}")
        for i, items in enumerate(grow_seq):
            short = min(items[0][0], items[0][1])
            _check(abs(short - 10) <= 1.5, f"per_frame 第 {i} 帧短边 {short}")

        full_dir = root / "out_full"
        run(_base_cfg(
            full_dir,
            TGT_VIDEO=str(tgt_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(label_dir),
            PASTE_MODE="full_frame",
            MOTION="lock",
            DURATION_MODE="min",
        ))
        full_seq = _shorts(full_dir, lock_name, 200, 160)
        _check(full_seq and abs(min(full_seq[0][0][0], full_seq[0][0][1]) - 8) <= 1.5, "full_frame 短边不对")

        plain_video, _ = _make_labeled_clip(
            root / "tgt_plain", "plain", (80, 60), 10, [[(10, 10, 20, 16, 0)]] * 5,
        )
        none_dir = root / "out_none"
        run(_base_cfg(
            none_dir,
            TGT_VIDEO=str(plain_video),
            BG_VIDEO=str(bg_path),
            LABEL_MODE="none",
            LABEL_DIR="",
            PASTE_MODE="full_frame",
            SCALE_FACTORS=[0.5],
            TARGET_SHORT_SIDES=[],
            DURATION_MODE="target",
        ))
        none_meta = (none_dir / "meta" / "plain_on_bg_x0.500.txt").read_text(encoding="utf-8")
        _check("scale_factor_not_object_short_side" in none_meta, "无框 meta 没有说明尺度含义")
        _check(not (none_dir / "labels_yolo").exists(), "无框不应写 YOLO 标签")
        _, _, none_frames = _read_video(none_dir / "videos" / "plain_on_bg_x0.500.mp4")
        _check(len(none_frames) == 5, f"无框帧数 {len(none_frames)}")

        two = [[(10, 10, 40, 20, 0), (80, 40, 30, 16, 1)]] * 5
        two_video, two_labels = _make_labeled_clip(root / "tgt_two", "two", (160, 120), 10, two)
        ind_dir = root / "out_ind"
        run(_base_cfg(
            ind_dir,
            TGT_VIDEO=str(two_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(two_labels),
            LAYOUT="independent",
            MOTION="lock",
            PLACE_XY=None,
            DURATION_MODE="target",
            SEED=1,
        ))
        ind_name = "two_on_bg_s008"
        ind_seq = _shorts(ind_dir, ind_name, 200, 160)
        _check(all(len(items) == 2 for items in ind_seq), "independent 每帧应有 2 个框")
        for bw, bh, cx, cy in ind_seq[0]:
            _check(abs(min(bw, bh) - 8) <= 1.5, f"independent 短边 {min(bw, bh)}")
        c0 = [(it[2], it[3]) for it in ind_seq[0]]
        c1 = [(it[2], it[3]) for it in ind_seq[-1]]
        _check(abs(c0[0][0] - c1[0][0]) < 1.5 and abs(c0[1][0] - c1[1][0]) < 1.5, "independent 位置跨帧漂移")

        hold_dir = root / "out_hold"
        run(_base_cfg(
            hold_dir,
            TGT_VIDEO=str(tgt_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(label_dir),
            MOTION="lock",
            EDGE_POLICY="hold",
            VELOCITY=(500.0, 0.0),
            PLACE_XY=(100, 80),
            DURATION_MODE="min",
        ))
        hold_seq = _shorts(hold_dir, lock_name, 200, 160)
        hold_x = [it[0][2] for it in hold_seq]
        _check(hold_x[0] < 130, f"hold 起点异常 {hold_x[0]}")
        _check(abs(hold_x[-1] - 192) <= 2.0, f"hold 未贴在右边界 {hold_x[-1]}")
        _check(all(hold_x[i] + 1e-3 >= hold_x[i - 1] for i in range(1, len(hold_x))), f"hold 往回走 {hold_x}")

        mot_boxes = [(20, 30, 40, 20, 3)] * 3
        mot_video, _ = _make_labeled_clip(root / "tgt_mot", "mot", (160, 120), 10, [mot_boxes] * 3)
        mot_gt = root / "tgt_mot" / "gt.txt"
        lines = []
        for fi in range(3):
            x, y, bw, bh, cls = mot_boxes[0]
            lines.append(f"{fi + 1},7,{x:.1f},{y:.1f},{bw:.1f},{bh:.1f},1,{cls},1")
        mot_gt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        mot_dir = root / "out_mot"
        run(_base_cfg(
            mot_dir,
            TGT_VIDEO=str(mot_video),
            BG_VIDEO=str(bg_path),
            LABEL_MODE="mot",
            LABEL_DIR=str(mot_gt),
            REF_RULE="track_id",
            REF_TRACK_ID=7,
            DURATION_MODE="target",
            LABEL_FORMAT="mot",
        ))
        mot_out = (mot_dir / "labels_mot" / "mot_on_bg_s008.txt").read_text(encoding="utf-8").splitlines()
        _check(len(mot_out) == 3, f"MOT 输出行数 {len(mot_out)}")
        parts = mot_out[0].split(",")
        short = min(float(parts[4]), float(parts[5]))
        _check(abs(short - 8) <= 1.5, f"MOT 短边 {short}")
        _check(parts[7] == "3", f"MOT 类别被改掉 {parts[7]}")

        loop_boxes = [[(30 + 10 * i, 40, 40, 20, 0)] for i in range(4)]
        loop_video, loop_labels = _make_labeled_clip(root / "tgt_loop", "loop", (160, 120), 10, loop_boxes)
        loop_bg = root / "loop_bg.avi"
        _make_bg(loop_bg, (320, 240), 4, 10, paint_bg)
        loop_dir = root / "out_loop"
        run(_base_cfg(
            loop_dir,
            TGT_VIDEO=str(loop_video),
            BG_VIDEO=str(loop_bg),
            LABEL_DIR=str(loop_labels),
            MOTION="source",
            DURATION_MODE="seconds",
            DURATION_SEC=0.8,
            LOOP=True,
            OUT_FPS=10,
        ))
        loop_seq = _shorts(loop_dir, "loop_on_loop_bg_s008", 200, 160)
        _check(len(loop_seq) == 8, f"循环帧数 {len(loop_seq)}")
        _check(abs(loop_seq[4][0][2] - loop_seq[0][0][2]) <= 1.5, "循环后位置没有回到起点")
        _check(loop_seq[1][0][2] > loop_seq[0][0][2] + 1, "循环片段内目标没有移动")

        off_colors = []
        off_boxes = []
        for i in range(10):
            off_boxes.append([(20, 40, 40, 20, 0)])
            off_colors.append((i * 25, 0, 0))
        off_video, off_labels = _make_labeled_clip(
            root / "tgt_off", "off", (160, 120), 10, off_boxes, colors=off_colors,
        )
        off_dir = root / "out_off"
        run(_base_cfg(
            off_dir,
            TGT_VIDEO=str(off_video),
            BG_VIDEO=str(bg_path),
            LABEL_DIR=str(off_labels),
            TGT_START_SEC=0.2,
            MOTION="lock",
            EXPAND_RATIO=0.0,
            DURATION_MODE="min",
        ))
        _, _, off_frames = _read_video(off_dir / "videos" / "off_on_bg_s008.mp4")
        off_seq = _shorts(off_dir, "off_on_bg_s008", 200, 160)
        cx, cy = int(round(off_seq[0][0][2])), int(round(off_seq[0][0][3]))
        pixel = int(off_frames[0][cy, cx, 0])
        _check(abs(pixel - 50) < 20, f"起始偏移后首帧颜色 {pixel}，期望接近第 2 帧的 50")

        grad_dir = root / "out_grad"
        run(_base_cfg(
            grad_dir,
            TGT_VIDEO=str(plain_video),
            BG_VIDEO=str(bg_path),
            LABEL_MODE="none",
            PASTE_MODE="full_frame",
            SCALE_FACTORS=[0.25],
            PLACE_XY=(100, 80),
            BG_FIT="random_crop",
            OUT_SIZE=(50, 40),
            SEED=1,
            DURATION_MODE="target",
            PREVIEW_FRAMES=0,
        ))
        run(_base_cfg(
            root / "out_grad2",
            TGT_VIDEO=str(plain_video),
            BG_VIDEO=str(bg_path),
            LABEL_MODE="none",
            PASTE_MODE="full_frame",
            SCALE_FACTORS=[0.25],
            PLACE_XY=(100, 80),
            BG_FIT="random_crop",
            OUT_SIZE=(50, 40),
            SEED=2,
            DURATION_MODE="target",
            PREVIEW_FRAMES=0,
        ))

        def crop_x(video):
            _, _, fs = _read_video(video)
            xs = []
            for fr in fs:
                xs.append(int(fr[0, 0, 0]) + int(fr[0, 0, 1]) * 256)
            return xs

        xs1 = crop_x(grad_dir / "videos" / "plain_on_bg_x0.250.mp4")
        xs2 = crop_x(root / "out_grad2" / "videos" / "plain_on_bg_x0.250.mp4")
        # 有损编码会让同一窗口的像素差 1～2，窗口本身不应逐帧乱跳
        _check(max(xs1) - min(xs1) <= 4, f"随机裁剪窗口逐帧变化 {xs1}")
        mean1 = sum(xs1) / len(xs1)
        mean2 = sum(xs2) / len(xs2)
        _check(abs(mean1 - mean2) > 5, f"不同种子裁到了同一位置 {mean1} vs {mean2}")
    except Exception:
        print(f"smoke 中间文件保留在: {root}")
        raise
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        smoke_test()
        print("smoke ok")
    else:
        run()
