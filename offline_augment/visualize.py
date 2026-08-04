#!/usr/bin/env python3
"""Visualize augmented samples with bounding boxes for quality check."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.labels import read_voc_xml, read_yolo_txt  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Visualize offline augmented dataset samples")
    ap.add_argument("--data", "-d", type=Path, required=True, help="Augmented dataset root")
    ap.add_argument("--num", "-n", type=int, default=20, help="Number of samples to visualize")
    ap.add_argument("--out", "-o", type=Path, default=None, help="Output dir (default: data/vis)")
    ap.add_argument("--label-type", choices=["yolo", "voc"], default="yolo")
    ap.add_argument("--class-map", type=Path, default=None, help="YAML with class_map for VOC names")
    return ap.parse_args()


def load_boxes(label_path: Path, w: int, h: int, label_type: str, class_map: dict | None):
    if label_type == "yolo":
        return read_yolo_txt(label_path, w, h)
    return read_voc_xml(label_path, class_map or {})[2]


def main():
    args = parse_args()
    class_map = None
    if args.class_map and args.class_map.exists():
        import yaml

        class_map = yaml.safe_load(args.class_map.read_text(encoding="utf-8")).get("class_map")

    img_dir = args.data / "images"
    lbl_dir = args.data / ("labels" if args.label_type == "yolo" else "Annotations")
    out_dir = args.out or (args.data / "vis")
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not images:
        raise SystemExit(f"No images in {img_dir}")

    for img_path in random.sample(images, min(args.num, len(images))):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        ext = ".txt" if args.label_type == "yolo" else ".xml"
        lbl_path = lbl_dir / f"{img_path.stem}{ext}"
        boxes = load_boxes(lbl_path, w, h, args.label_type, class_map)
        for b in boxes:
            x1, y1, x2, y2 = map(int, b.xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, str(b.cls), (x1, max(y1 - 4, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(str(out_dir / img_path.name), img)

    print(f"Saved {min(args.num, len(images))} visualizations to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
