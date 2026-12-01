#!/usr/bin/env python3
"""CLI entry for standalone offline data augmentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.pipeline import OfflineAugmentor, run_dataset  # noqa: E402


DEFAULT_CFG = {
    "label_type": "yolo",
    "output_format": "yolo",
    "imgsz": 640,
    "augment_ratio": 0.2,
    "write_dataset_yaml": True,
    "class_map": None,
    "mix_filter": {"min_box_area": 0.0, "min_box_side": 0.0},
    "augments": {
        "mosaic": {"enable": True, "grid": [4, 9]},
        "mixup": {"enable": False, "grid": [2, 4, 9]},
        "cutmix": {"enable": False, "grid": [2, 4, 9]},
        "affine": {"enable": True, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "shear": 0.0},
        "hsv": {"enable": True, "h": 0.015, "s": 0.7, "v": 0.4},
        "fliplr": {"enable": True, "p": 0.5},
        "flipud": {"enable": False, "p": 0.0},
    },
}


def parse_args():
    ap = argparse.ArgumentParser(
        description="Offline object-detection data augmentation (YOLO txt / VOC xml input)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input", "-i", required=True, type=Path, help="Input dataset root (images/ [+ labels/])")
    ap.add_argument("--output", "-o", required=True, type=Path, help="Output directory for augmented data")
    ap.add_argument(
        "--ratio",
        "-r",
        type=float,
        default=None,
        help="Augment ratio: generated_count = round(source_count * ratio), e.g. 100 * 0.2 -> 20",
    )
    ap.add_argument(
        "--num",
        "-n",
        type=int,
        default=None,
        help="(Legacy) Absolute number of augmented samples; overrides --ratio if set",
    )
    ap.add_argument("--label-type", choices=["yolo", "voc"], default="yolo", help="Input label format")
    ap.add_argument(
        "--output-format",
        choices=["yolo", "voc"],
        default=None,
        help="Output label format (default: same as --label-type)",
    )
    ap.add_argument("--config", "-c", type=Path, default=None, help="YAML config overriding defaults")
    ap.add_argument("--imgsz", type=int, default=None, help="Output image size (square)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    return ap.parse_args()


def load_config(args) -> dict:
    cfg = DEFAULT_CFG.copy()
    if args.config and args.config.exists():
        with open(args.config, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        cfg.update(user)
        if "augments" in user and user["augments"]:
            cfg["augments"] = {**DEFAULT_CFG["augments"], **user["augments"]}
    cfg["label_type"] = args.label_type
    if args.output_format:
        cfg["output_format"] = args.output_format
    elif cfg.get("output_format") is None:
        cfg["output_format"] = args.label_type
    if args.ratio is not None:
        cfg["augment_ratio"] = args.ratio
        cfg["num"] = None
    if args.num is not None:
        cfg["num"] = args.num
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    return cfg


def main():
    args = parse_args()
    if args.seed is not None:
        import random

        import numpy as np

        random.seed(args.seed)
        np.random.seed(args.seed)

    cfg = load_config(args)
    if cfg["label_type"] == "voc" and not cfg.get("class_map"):
        raise SystemExit("VOC input requires class_map in config.yaml, e.g. class_map: {person: 0, car: 1}")

    args.output.mkdir(parents=True, exist_ok=True)
    aug_preview = OfflineAugmentor(cfg)
    n_sources, n_generated = run_dataset(args.input, args.output, cfg, num=cfg.get("num"))
    ratio = cfg.get("augment_ratio", 0.2)
    print(
        f"Done. Source: {n_sources} images, "
        f"ratio: {ratio}, generated: {n_generated}, "
        f"augments: [{aug_preview.enabled_summary()}] -> {args.output.resolve()}"
    )


'''
python augment_offline.py \
  --input /home/gaoping/桌面/test \
  --output /home/gaoping/桌面/test_out \
  --ratio 0.3 \
  --config config.example.yaml

'''

if __name__ == "__main__":
    main()
