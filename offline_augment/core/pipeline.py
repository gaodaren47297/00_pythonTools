"""Offline augmentation pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import yaml

from .config import compute_generate_count, parse_augment_config
from .labels import filter_boxes, load_sample, write_voc_xml, write_yolo_txt
from .transforms import (
    AUG_PREFIX,
    cutmix_n,
    letterbox,
    mixup_n,
    mosaic_grid,
    pick_grid,
    random_affine,
    random_flip,
    random_hsv,
    resolve_mix_count,
)


@dataclass
class AugmentResult:
    """Output of one augmentation pass."""

    img: object
    boxes: list
    source_stem: str
    mix_type: str = "single"
    mix_grid: int | None = None
    post_tags: list[str] = field(default_factory=list)


class OfflineAugmentor:
    """Generate augmented detection samples from a source dataset."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.imgsz = int(cfg.get("imgsz", 640))
        self.label_type = cfg.get("label_type", "yolo")
        self.class_map = cfg.get("class_map") or {}
        self.aug = parse_augment_config(cfg)

    def _load_letterboxed(self, img_path: Path):
        img, boxes = load_sample(img_path, self.label_type, self.class_map)
        return letterbox(img, boxes, self.imgsz)

    def _take_paths_from_pool(self, pool: list[Path], n: int) -> list[Path]:
        """Take n distinct paths from pool (mutates pool). Primary path is first (for naming)."""
        n = min(n, len(pool))
        if n <= 0:
            return []
        primary = random.choice(pool)
        pool.remove(primary)
        others = random.sample(pool, n - 1) if n > 1 else []
        for p in others:
            pool.remove(p)
        return [primary] + others

    def _apply_mix(self, pool: list[Path]) -> tuple | None:
        """Apply one enabled mix transform; return (img, boxes, mix_type, grid, source_path) or None."""
        if not pool:
            return None

        mix_pool = self.aug.mix_enabled
        if not mix_pool:
            paths = self._take_paths_from_pool(pool, 1)
            if not paths:
                return None
            source_path = paths[0]
            img, boxes = self._load_letterboxed(source_path)
            return img, boxes, "single", None, source_path

        mix_type = random.choice(mix_pool)
        opts = getattr(self.aug, mix_type)
        allow_two = mix_type in {"mixup", "cutmix"}
        desired_grid = pick_grid(opts.grid, allow_two=allow_two)
        actual_n = resolve_mix_count(desired_grid, len(pool), allow_two=allow_two)
        if actual_n <= 0:
            return None

        paths = self._take_paths_from_pool(pool, actual_n)
        source_path = paths[0]
        samples = [self._load_letterboxed(p) for p in paths]
        grid = len(paths)

        if mix_type == "mosaic":
            img, boxes = mosaic_grid(samples, self.imgsz, grid)
        elif mix_type == "mixup":
            img, boxes = mixup_n(samples, grid)
        elif mix_type == "cutmix":
            img, boxes = cutmix_n(samples, grid)
        else:
            img, boxes = self._load_letterboxed(source_path)
            mix_type, grid = "single", None

        if mix_type in {"mosaic", "mixup", "cutmix"}:
            boxes = filter_boxes(boxes, self.aug.min_box_area, self.aug.min_box_side)
        return img, boxes, mix_type, grid, source_path

    def _apply_post(self, img, boxes) -> tuple:
        """Apply enabled post transforms; return (img, boxes, post_tags)."""
        a = self.aug
        tags = []
        if a.affine_enabled:
            img, boxes = random_affine(
                img, boxes, degrees=a.degrees, translate=a.translate, scale=a.scale, shear=a.shear
            )
            tags.append(AUG_PREFIX["affine"])
        if a.hsv_enabled:
            img = random_hsv(img, hgain=a.hsv_h, sgain=a.hsv_s, vgain=a.hsv_v)
            tags.append(AUG_PREFIX["hsv"])
        if a.fliplr_enabled:
            img, boxes = random_flip(img, boxes, a.fliplr_p, "horizontal")
            tags.append(AUG_PREFIX["fliplr"])
        if a.flipud_enabled:
            img, boxes = random_flip(img, boxes, a.flipud_p, "vertical")
            tags.append(AUG_PREFIX["flipud"])
        return img, boxes, tags

    def generate_one(self, pool: list[Path]) -> AugmentResult | None:
        """Generate one augmented sample from unused pool images (mutates pool)."""
        mix_result = self._apply_mix(pool)
        if mix_result is None:
            return None
        img, boxes, mix_type, grid, source_path = mix_result
        img, boxes, post_tags = self._apply_post(img, boxes)
        return AugmentResult(
            img=img,
            boxes=boxes,
            source_stem=source_path.stem,
            mix_type=mix_type,
            mix_grid=grid,
            post_tags=post_tags,
        )

    def enabled_summary(self) -> str:
        """Human-readable list of enabled augmentations."""
        parts = list(self.aug.mix_enabled) if self.aug.mix_enabled else ["single"]
        if self.aug.affine_enabled:
            parts.append("affine")
        if self.aug.hsv_enabled:
            parts.append("hsv")
        if self.aug.fliplr_enabled:
            parts.append("fliplr")
        if self.aug.flipud_enabled:
            parts.append("flipud")
        return ", ".join(parts)


def build_output_stem(result: AugmentResult, seq: int) -> str:
    """Build filename stem: source_stem + augment prefix tags (+ grid for mix)."""
    tags = []
    if result.mix_type in {"mosaic", "mixup", "cutmix"}:
        mix_tag = AUG_PREFIX[result.mix_type]
        if result.mix_grid:
            tags.append(f"{mix_tag}{result.mix_grid}")
        else:
            tags.append(mix_tag)
    elif not result.post_tags:
        tags.append(AUG_PREFIX["single"])
    tags.extend(result.post_tags)
    tag_str = "_".join(tags)
    return f"{result.source_stem}_{tag_str}_{seq:04d}"


def _class_names_from_map(class_map: dict) -> dict[int, str]:
    if not class_map:
        return {}
    return {v: k for k, v in class_map.items()}


def write_dataset_yaml(output_dir: Path, class_names: dict[int, str], cfg: dict) -> None:
    """Write a minimal YOLO dataset yaml for training."""
    names = class_names or {i: str(i) for i in range(int(cfg.get("nc", 80)))}
    data = {
        "path": str(output_dir.resolve()),
        "train": "images",
        "val": "images",
        "names": names,
    }
    (output_dir / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def run_dataset(input_dir: Path, output_dir: Path, cfg: dict, num: int | None = None) -> tuple[int, int]:
    """Run offline augmentation and save images + labels.

    Returns:
        (n_sources, n_generated)
    """
    from .labels import discover_images

    image_paths = discover_images(input_dir)
    if not image_paths:
        raise RuntimeError(f"No images found under {input_dir} (expected images/ or image files directly)")

    n_sources = len(image_paths)
    n_generate = max(0, int(num)) if num is not None else compute_generate_count(n_sources, cfg)
    if n_generate == 0:
        return n_sources, 0

    output_format = cfg.get("output_format", cfg.get("label_type", "yolo"))
    out_img_dir = output_dir / "images"
    out_lbl_dir = output_dir / ("labels" if output_format == "yolo" else "Annotations")
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    aug = OfflineAugmentor(cfg)
    class_names = _class_names_from_map(cfg.get("class_map") or {})

    pool = list(image_paths)
    random.shuffle(pool)
    seq = 0
    while seq < n_generate and pool:
        result = aug.generate_one(pool)
        if result is None:
            break
        img, boxes = result.img, result.boxes
        h, w = img.shape[:2]
        name = build_output_stem(result, seq)
        img_name = f"{name}.jpg"
        cv2.imwrite(str(out_img_dir / img_name), img)
        if output_format == "voc":
            write_voc_xml(out_lbl_dir / f"{name}.xml", boxes, w, h, img_name, class_names)
        else:
            write_yolo_txt(out_lbl_dir / f"{name}.txt", boxes, w, h)
        seq += 1

    if cfg.get("write_dataset_yaml", True):
        write_dataset_yaml(output_dir, class_names, cfg)

    return n_sources, seq
