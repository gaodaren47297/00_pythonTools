"""Label I/O for YOLO txt and Pascal VOC xml formats."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Box:
    """Axis-aligned bounding box in pixel coordinates."""

    cls: int
    xyxy: np.ndarray  # x1, y1, x2, y2


def clip_box(xyxy: np.ndarray, w: int, h: int) -> np.ndarray:
    """Clip box to image bounds."""
    x1, y1, x2, y2 = xyxy
    return np.array(
        [np.clip(x1, 0, w), np.clip(y1, 0, h), np.clip(x2, 0, w), np.clip(y2, 0, h)],
        dtype=np.float32,
    )


def intersect_box(xyxy: np.ndarray, rx1: float, ry1: float, rx2: float, ry2: float) -> np.ndarray | None:
    """Intersect box with region [rx1, ry1, rx2, ry2] (rx2/ry2 are exclusive, like slice end)."""
    x1, y1, x2, y2 = xyxy
    ix1 = max(float(x1), rx1)
    iy1 = max(float(y1), ry1)
    ix2 = min(float(x2), rx2)
    iy2 = min(float(y2), ry2)
    if ix2 - ix1 < 1.0 or iy2 - iy1 < 1.0:
        return None
    return np.array([ix1, iy1, ix2, iy2], dtype=np.float32)


def box_area(xyxy: np.ndarray) -> float:
    """Return box area in pixels."""
    return max(0.0, float(xyxy[2] - xyxy[0])) * max(0.0, float(xyxy[3] - xyxy[1]))


def box_short_side(xyxy: np.ndarray) -> float:
    """Return shortest side length of box in pixels."""
    return min(max(0.0, float(xyxy[2] - xyxy[0])), max(0.0, float(xyxy[3] - xyxy[1])))


def filter_boxes(boxes: list[Box], min_area: float = 0.0, min_side: float = 0.0) -> list[Box]:
    """Drop boxes below minimum area and/or shortest-side thresholds."""
    if min_area <= 0 and min_side <= 0:
        return boxes
    out = []
    for b in boxes:
        xyxy = clip_box(b.xyxy, 10_000, 10_000)
        if box_area(xyxy) < min_area or box_short_side(xyxy) < min_side:
            continue
        out.append(Box(b.cls, xyxy))
    return out


def read_yolo_txt(path: Path, w: int, h: int) -> list[Box]:
    """Read YOLO normalized labels and convert to pixel xyxy."""
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        c, xc, yc, bw, bh = map(float, parts[:5])
        x1 = (xc - bw / 2) * w
        y1 = (yc - bh / 2) * h
        x2 = (xc + bw / 2) * w
        y2 = (yc + bh / 2) * h
        boxes.append(Box(int(c), np.array([x1, y1, x2, y2], dtype=np.float32)))
    return boxes


def write_yolo_txt(path: Path, boxes: list[Box], w: int, h: int) -> None:
    """Write YOLO normalized labels from pixel xyxy boxes."""
    lines = []
    for b in boxes:
        xyxy = clip_box(b.xyxy, w, h)
        if box_area(xyxy) < 1.0:
            continue
        x1, y1, x2, y2 = xyxy
        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{b.cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_voc_xml(path: Path, class_map: dict[str, int]) -> tuple[int, int, list[Box]]:
    """Read Pascal VOC xml annotation."""
    root = ET.parse(path).getroot()
    w = int(float(root.findtext("size/width", "0")))
    h = int(float(root.findtext("size/height", "0")))
    boxes = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in class_map:
            raise KeyError(f"class '{name}' not in class_map: {list(class_map.keys())}")
        cls = class_map[name]
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = map(float, [bb.findtext(k) for k in ("xmin", "ymin", "xmax", "ymax")])
        boxes.append(Box(cls, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return w, h, boxes


def write_voc_xml(path: Path, boxes: list[Box], w: int, h: int, filename: str, class_names: dict[int, str]) -> None:
    """Write Pascal VOC xml annotation."""
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(w)
    ET.SubElement(size, "height").text = str(h)
    ET.SubElement(size, "depth").text = "3"
    for b in boxes:
        xyxy = clip_box(b.xyxy, w, h)
        if box_area(xyxy) < 1.0:
            continue
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = class_names.get(b.cls, str(b.cls))
        bb = ET.SubElement(obj, "bndbox")
        ET.SubElement(bb, "xmin").text = str(int(round(xyxy[0])))
        ET.SubElement(bb, "ymin").text = str(int(round(xyxy[1])))
        ET.SubElement(bb, "xmax").text = str(int(round(xyxy[2])))
        ET.SubElement(bb, "ymax").text = str(int(round(xyxy[3])))
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def find_label_path(img_path: Path, label_type: str) -> Path | None:
    """Resolve label file path for an image."""
    stem = img_path.stem
    suffix = ".txt" if label_type == "yolo" else ".xml"
    candidates = [
        img_path.with_suffix(suffix),
        img_path.parent / f"{stem}{suffix}",
    ]
    if img_path.parent.name == "images":
        sibling = img_path.parent.parent / ("labels" if label_type == "yolo" else "Annotations") / f"{stem}{suffix}"
        candidates.append(sibling)
    for p in candidates:
        if p.exists():
            return p
    return None


def discover_images(input_dir: Path) -> list[Path]:
    """Find all image files under input directory."""
    images_dir = input_dir / "images" if (input_dir / "images").is_dir() else input_dir
    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_SUFFIXES)
    return paths


def load_sample(img_path: Path, label_type: str = "yolo", class_map: dict[str, int] | None = None) -> tuple[np.ndarray, list[Box]]:
    """Load image and bounding boxes."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    h, w = img.shape[:2]
    label_path = find_label_path(img_path, label_type)
    if label_type == "yolo":
        boxes = read_yolo_txt(label_path, w, h) if label_path else []
    elif label_type == "voc":
        if not label_path:
            raise FileNotFoundError(f"VOC xml not found for {img_path}")
        if not class_map:
            raise ValueError("class_map is required for VOC labels")
        _, _, boxes = read_voc_xml(label_path, class_map)
    else:
        raise ValueError("label_type must be 'yolo' or 'voc'")
    return img, boxes


def copy_boxes(boxes: list[Box]) -> list[Box]:
    """Deep-copy box list."""
    return [Box(b.cls, b.xyxy.copy()) for b in boxes]
