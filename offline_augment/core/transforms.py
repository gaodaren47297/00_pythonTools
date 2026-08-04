"""Image augmentation transforms (standalone, aligned with Ultralytics YOLO logic)."""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from .labels import Box, box_area, box_short_side, clip_box, copy_boxes, filter_boxes, intersect_box

Sample = tuple[np.ndarray, list[Box]]

# Filename prefix tags for each augmentation type
AUG_PREFIX = {
    "mosaic": "mosa",
    "mixup": "mixu",
    "cutmix": "cutm",
    "single": "orig",
    "affine": "affn",
    "hsv": "hsv",
    "fliplr": "hflp",
    "flipud": "vflp",
}


def pick_grid(grid_cfg: int | list | tuple, allow_two: bool = False) -> int:
    """Pick mosaic/mix grid size from config. Call once per generated sample."""
    n = int(random.choice(grid_cfg)) if isinstance(grid_cfg, (list, tuple)) else int(grid_cfg)
    if allow_two and n == 2:
        return 2
    k = int(round(math.sqrt(n)))
    if k * k != n:
        raise ValueError(f"grid must be a perfect square (4, 9, 16, 25) or 2 for pair-mix, got {n}")
    return n


def resolve_mix_count(desired: int, available: int, allow_two: bool = False) -> int:
    """Cap desired grid to unused images; return 0 if none left."""
    if available <= 0:
        return 0
    return min(desired, available)


def letterbox(img: np.ndarray, boxes: list[Box], new_shape: int = 640, color: tuple[int, int, int] = (114, 114, 114)) -> Sample:
    """Resize with aspect ratio preserved and pad to square."""
    h, w = img.shape[:2]
    r = min(new_shape / w, new_shape / h)
    new_unpad_w, new_unpad_h = int(round(w * r)), int(round(h * r))
    dw, dh = new_shape - new_unpad_w, new_shape - new_unpad_h
    dw /= 2
    dh /= 2

    if (w, h) != (new_unpad_w, new_unpad_h):
        img = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    out_boxes = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy
        xyxy = np.array([x1 * r + left, y1 * r + top, x2 * r + left, y2 * r + top], dtype=np.float32)
        xyxy = clip_box(xyxy, new_shape, new_shape)
        if box_area(xyxy) >= 1.0:
            out_boxes.append(Box(b.cls, xyxy))
    return img, out_boxes


def random_hsv(img: np.ndarray, hgain: float = 0.015, sgain: float = 0.7, vgain: float = 0.4) -> np.ndarray:
    """Random HSV augmentation using LUT (same idea as ultralytics RandomHSV)."""
    if not (hgain or sgain or vgain) or img.shape[-1] != 3:
        return img
    img = img.copy()
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain]
    x = np.arange(256, dtype=r.dtype)
    lut_hue = ((x + r[0] * 180) % 180).astype(img.dtype)
    lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(img.dtype)
    lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(img.dtype)
    lut_sat[0] = 0
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR)


def random_flip(img: np.ndarray, boxes: list[Box], p: float = 0.5, direction: str = "horizontal") -> Sample:
    """Random horizontal or vertical flip."""
    if random.random() > p:
        return img, boxes
    h, w = img.shape[:2]
    out_boxes = copy_boxes(boxes)
    if direction == "horizontal":
        img = np.fliplr(img).copy()
        for b in out_boxes:
            x1, y1, x2, y2 = b.xyxy
            b.xyxy = np.array([w - x2, y1, w - x1, y2], dtype=np.float32)
    else:
        img = np.flipud(img).copy()
        for b in out_boxes:
            x1, y1, x2, y2 = b.xyxy
            b.xyxy = np.array([x1, h - y2, x2, h - y1], dtype=np.float32)
    return img, out_boxes


def random_affine(
    img: np.ndarray,
    boxes: list[Box],
    degrees: float = 0.0,
    translate: float = 0.1,
    scale: float | tuple[float, float] = 0.5,
    shear: float = 0.0,
) -> Sample:
    """Random rotation, translation, scale, and shear (similar to RandomPerspective without perspective)."""
    h, w = img.shape[:2]
    if not (degrees or translate or scale or shear):
        return img, copy_boxes(boxes)

    center = np.eye(3, dtype=np.float32)
    center[0, 2] = -w / 2
    center[1, 2] = -h / 2

    angle = random.uniform(-degrees, degrees)
    if isinstance(scale, (tuple, list)):
        s = random.uniform(scale[0], scale[1])
    else:
        s = random.uniform(1 - scale, 1 + scale)
    R = cv2.getRotationMatrix2D((0, 0), angle, s)
    R = np.vstack([R, [0, 0, 1]])

    T = np.eye(3, dtype=np.float32)
    T[0, 2] = random.uniform(-translate, translate) * w
    T[1, 2] = random.uniform(-translate, translate) * h

    S = np.eye(3, dtype=np.float32)
    S[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180)

    M = (T @ R @ S @ center)[:2]
    img_out = cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))

    new_boxes = []
    for b in boxes:
        pts = np.array(
            [
                [b.xyxy[0], b.xyxy[1], 1],
                [b.xyxy[2], b.xyxy[1], 1],
                [b.xyxy[2], b.xyxy[3], 1],
                [b.xyxy[0], b.xyxy[3], 1],
            ],
            dtype=np.float32,
        ).T
        pts = M @ pts
        xyxy = clip_box(np.array([pts[0].min(), pts[1].min(), pts[0].max(), pts[1].max()], dtype=np.float32), w, h)
        if box_area(xyxy) >= 4.0:
            new_boxes.append(Box(b.cls, xyxy))
    return img_out, new_boxes


def _paste_boxes(
    boxes: list[Box],
    dx: float,
    dy: float,
    sx: float,
    sy: float,
    region: tuple[float, float, float, float],
) -> list[Box]:
    """Transform boxes when pasting a patch; clip to visible paste region on canvas."""
    rx1, ry1, rx2, ry2 = region
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy
        xyxy = intersect_box(
            np.array([x1 * sx + dx, y1 * sy + dy, x2 * sx + dx, y2 * sy + dy], dtype=np.float32),
            rx1,
            ry1,
            rx2,
            ry2,
        )
        if xyxy is not None and box_area(xyxy) >= 1.0:
            out.append(Box(b.cls, xyxy))
    return out


def _map_boxes_from_crop(
    boxes: list[Box],
    src_x1: float,
    src_y1: float,
    src_x2: float,
    src_y2: float,
    dst_x1: float,
    dst_y1: float,
    dst_x2: float,
    dst_y2: float,
) -> list[Box]:
    """Map boxes through a source crop window to the matching canvas paste region."""
    out = []
    for b in boxes:
        xyxy = intersect_box(b.xyxy, src_x1, src_y1, src_x2, src_y2)
        if xyxy is None:
            continue
        x1, y1, x2, y2 = xyxy
        mapped = np.array(
            [x1 - src_x1 + dst_x1, y1 - src_y1 + dst_y1, x2 - src_x1 + dst_x1, y2 - src_y1 + dst_y1],
            dtype=np.float32,
        )
        mapped = intersect_box(mapped, dst_x1, dst_y1, dst_x2, dst_y2)
        if mapped is not None and box_area(mapped) >= 1.0:
            out.append(Box(b.cls, mapped))
    return out


def mosaic_grid(samples: list[Sample], imgsz: int, n: int | None = None) -> Sample:
    """Combine n images on imgsz canvas. Supports partial grids when n is not a perfect square."""
    samples = samples[: n if n is not None else len(samples)]
    n = len(samples)
    if n == 0:
        raise ValueError("mosaic requires at least one sample")
    if n == 1:
        return samples[0]
    if n == 4:
        return _mosaic4_ultralytics(samples, imgsz)

    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    cell_w = imgsz // cols
    cell_h = imgsz // rows
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    out_boxes: list[Box] = []
    for i, (img, boxes) in enumerate(samples):
        row, col = divmod(i, cols)
        h, w = img.shape[:2]
        resized = cv2.resize(img, (cell_w, cell_h))
        ox, oy = col * cell_w, row * cell_h
        canvas[oy : oy + cell_h, ox : ox + cell_w] = resized
        sx, sy = cell_w / w, cell_h / h
        out_boxes.extend(_paste_boxes(boxes, ox, oy, sx, sy, (ox, oy, ox + cell_w, oy + cell_h)))
    return canvas, out_boxes


def _mosaic4_ultralytics(samples: list[Sample], imgsz: int) -> Sample:
    """4-image mosaic with random center (Ultralytics-style on imgsz canvas)."""
    assert len(samples) >= 4
    samples = samples[:4]
    xc = random.randint(0, imgsz)
    yc = random.randint(0, imgsz)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    out_boxes: list[Box] = []

    for i, (img, boxes) in enumerate(samples):
        h, w = img.shape[:2]
        if i == 0:
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
        elif i == 1:
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, imgsz), yc
        elif i == 2:
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(yc + h, imgsz)
        else:
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, imgsz), min(yc + h, imgsz)

        x1b, y1b = w - (x2a - x1a), h - (y2a - y1a)
        x2b, y2b = x1b + (x2a - x1a), y1b + (y2a - y1a)
        canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        out_boxes.extend(
            _map_boxes_from_crop(boxes, x1b, y1b, x2b, y2b, x1a, y1a, x2a, y2a)
        )
    return canvas, out_boxes


def mixup_n(samples: list[Sample], n: int, r: float | None = None) -> Sample:
    """MixUp: blend n images; for n=2 uses Beta(32,32), else Dirichlet weights."""
    n = min(n, len(samples))
    if n <= 0:
        raise ValueError("mixup requires at least one sample")
    if n == 1:
        return samples[0]
    samples = samples[:n]
    h, w = samples[0][0].shape[:2]
    imgs = []
    all_boxes = []
    for img, boxes in samples:
        orig_h, orig_w = img.shape[:2]
        if (orig_h, orig_w) != (h, w):
            sx, sy = w / orig_w, h / orig_h
            img = cv2.resize(img, (w, h))
        else:
            sx, sy = 1.0, 1.0
        imgs.append(img.astype(np.float32))
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy
            all_boxes.append(Box(b.cls, clip_box(np.array([x1 * sx, y1 * sy, x2 * sx, y2 * sy], dtype=np.float32), w, h)))

    if n == 2 and r is None:
        r = random.betavariate(32.0, 32.0)
        blended = imgs[0] * r + imgs[1] * (1 - r)
    elif n == 2:
        blended = imgs[0] * r + imgs[1] * (1 - r)
    else:
        weights = np.random.dirichlet([32.0] * n)
        blended = sum(imgs[i] * weights[i] for i in range(n))
    return blended.astype(np.uint8), all_boxes


def cutmix_n(samples: list[Sample], n: int, beta: float = 1.0) -> Sample:
    """CutMix: n=2 classic patch mix; n>2 grid collage (one image per cell)."""
    n = min(n, len(samples))
    if n <= 0:
        raise ValueError("cutmix requires at least one sample")
    if n == 1:
        return samples[0]
    if n == 2:
        return cutmix(samples[0], samples[1], beta=beta)
    return mosaic_grid(samples, samples[0][0].shape[0], n)


def cutmix(sample1: Sample, sample2: Sample, beta: float = 1.0) -> Sample:
    """CutMix: paste a random patch from sample2 onto sample1."""
    img1, boxes1 = sample1
    img2, boxes2 = sample2
    h, w = img1.shape[:2]
    img2 = cv2.resize(img2, (w, h))

    lam = np.random.beta(beta, beta)
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = max(1, int(w * cut_ratio))
    cut_h = max(1, int(h * cut_ratio))
    cx = random.randint(0, w - 1)
    cy = random.randint(0, h - 1)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)

    img = img1.copy()
    img[y1:y2, x1:x2] = img2[y1:y2, x1:x2]

    out_boxes = copy_boxes(boxes1)
    for b in boxes2:
        bx1, by1, bx2, by2 = b.xyxy
        xyxy = intersect_box(np.array([bx1, by1, bx2, by2], dtype=np.float32), x1, y1, x2, y2)
        if xyxy is not None and box_area(xyxy) >= 4.0:
            out_boxes.append(Box(b.cls, xyxy))
    return img, out_boxes


# backward compatibility
def mosaic4(samples: list[Sample], imgsz: int) -> Sample:
    return mosaic_grid(samples, imgsz, 4)


def mixup(sample1: Sample, sample2: Sample, r: float | None = None) -> Sample:
    return mixup_n([sample1, sample2], 2, r=r)
