"""Parse and normalize augmentation configuration."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class MixAugmentOptions:
    """Per mix-type options (grid size, etc.)."""

    grid: int | list = 4


@dataclass
class AugmentConfig:
    """Normalized augmentation settings."""

    augment_ratio: float = 0.2
    mix_enabled: list[str] = field(default_factory=list)
    mosaic: MixAugmentOptions = field(default_factory=MixAugmentOptions)
    mixup: MixAugmentOptions = field(default_factory=lambda: MixAugmentOptions(grid=[2, 4, 9]))
    cutmix: MixAugmentOptions = field(default_factory=lambda: MixAugmentOptions(grid=[2, 4, 9]))
    min_box_area: float = 0.0
    min_box_side: float = 0.0
    affine_enabled: bool = False
    hsv_enabled: bool = False
    fliplr_enabled: bool = False
    flipud_enabled: bool = False
    degrees: float = 0.0
    translate: float = 0.1
    scale: float | tuple[float, float] = 0.5
    shear: float = 0.0
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    fliplr_p: float = 0.5
    flipud_p: float = 0.0


def _is_enabled(node) -> bool:
    if node is None:
        return False
    if isinstance(node, bool):
        return node
    if isinstance(node, (int, float)):
        return node > 0
    if isinstance(node, dict):
        if "enable" in node:
            return bool(node["enable"])
        return True
    return bool(node)


def _sub(node, key, default):
    if isinstance(node, dict):
        return node.get(key, default)
    return default


def _split_grid_tokens(value: str) -> list[int]:
    """Split grid string like '4,9,16' or '4，9，16' into integers."""
    s = value.strip().strip("[]()")
    parts = re.split(r"[,，;\s]+", s)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(int(p))
    if not out:
        raise ValueError(f"grid string has no valid integers: {value!r}")
    return out


def normalize_grid(grid) -> int | list[int]:
    """Normalize grid to int or list[int] for random.choice per sample."""
    if isinstance(grid, bool):
        raise ValueError("grid must be int, list, or comma-separated string")
    if isinstance(grid, (int, float)):
        return int(grid)
    if isinstance(grid, str):
        tokens = _split_grid_tokens(grid)
        return tokens[0] if len(tokens) == 1 else tokens
    if isinstance(grid, (list, tuple)):
        out: list[int] = []
        for item in grid:
            if isinstance(item, str):
                out.extend(_split_grid_tokens(item))
            elif isinstance(item, (int, float)):
                out.append(int(item))
            else:
                raise ValueError(f"invalid grid list element: {item!r}")
        if not out:
            raise ValueError("grid list is empty")
        return out[0] if len(out) == 1 else out
    raise ValueError(f"invalid grid type: {type(grid).__name__}")


def _parse_grid(node, default) -> int | list[int]:
    grid = _sub(node, "grid", default) if isinstance(node, dict) else default
    return normalize_grid(grid)


def parse_augment_config(cfg: dict) -> AugmentConfig:
    """Build AugmentConfig from yaml/dict (supports `augments` block and legacy flat keys)."""
    augments = cfg.get("augments") or {}
    out = AugmentConfig()
    out.augment_ratio = float(cfg.get("augment_ratio", 0.2))

    mix_filter = cfg.get("mix_filter") or {}
    out.min_box_area = float(_sub(mix_filter, "min_box_area", cfg.get("min_box_area", 0.0)))
    out.min_box_side = float(_sub(mix_filter, "min_box_side", cfg.get("min_box_side", 0.0)))

    mix_names = []
    for name in ("mosaic", "mixup", "cutmix"):
        node = augments.get(name, cfg.get(name))
        if _is_enabled(node):
            mix_names.append(name)
            opts = MixAugmentOptions(grid=_parse_grid(node, [4] if name == "mosaic" else [2, 4, 9]))
            setattr(out, name, opts)
    out.mix_enabled = mix_names

    affine_node = augments.get("affine", {})
    if augments:
        out.affine_enabled = _is_enabled(affine_node)
        out.degrees = float(_sub(affine_node, "degrees", cfg.get("degrees", 0.0)))
        out.translate = float(_sub(affine_node, "translate", cfg.get("translate", 0.1)))
        out.scale = _sub(affine_node, "scale", cfg.get("scale", 0.5))
        out.shear = float(_sub(affine_node, "shear", cfg.get("shear", 0.0)))
    else:
        out.affine_enabled = any(float(cfg.get(k, 0)) != 0 for k in ("degrees", "translate", "shear")) or bool(
            cfg.get("scale")
        )
        out.degrees = float(cfg.get("degrees", 0.0))
        out.translate = float(cfg.get("translate", 0.1))
        out.scale = cfg.get("scale", 0.5)
        out.shear = float(cfg.get("shear", 0.0))

    hsv_node = augments.get("hsv", {})
    if augments:
        out.hsv_enabled = _is_enabled(hsv_node)
        out.hsv_h = float(_sub(hsv_node, "h", cfg.get("hsv_h", 0.015)))
        out.hsv_s = float(_sub(hsv_node, "s", cfg.get("hsv_s", 0.7)))
        out.hsv_v = float(_sub(hsv_node, "v", cfg.get("hsv_v", 0.4)))
    else:
        out.hsv_enabled = any(float(cfg.get(k, 0)) > 0 for k in ("hsv_h", "hsv_s", "hsv_v"))
        out.hsv_h = float(cfg.get("hsv_h", 0.015))
        out.hsv_s = float(cfg.get("hsv_s", 0.7))
        out.hsv_v = float(cfg.get("hsv_v", 0.4))

    fliplr_node = augments.get("fliplr", augments.get("flip", {}))
    flipud_node = augments.get("flipud", {})
    if augments:
        out.fliplr_enabled = _is_enabled(fliplr_node)
        out.flipud_enabled = _is_enabled(flipud_node)
        out.fliplr_p = float(_sub(fliplr_node, "p", cfg.get("fliplr", 0.5)))
        out.flipud_p = float(_sub(flipud_node, "p", cfg.get("flipud", 0.0)))
    else:
        out.fliplr_enabled = float(cfg.get("fliplr", 0.0)) > 0
        out.flipud_enabled = float(cfg.get("flipud", 0.0)) > 0
        out.fliplr_p = float(cfg.get("fliplr", 0.5))
        out.flipud_p = float(cfg.get("flipud", 0.0))

    return out


def compute_generate_count(n_sources: int, cfg: dict) -> int:
    """Return number of augmented pairs: round(n_sources * augment_ratio), or legacy absolute num."""
    if cfg.get("num") is not None:
        return max(0, int(cfg["num"]))
    ratio = float(cfg.get("augment_ratio", 0.2))
    return max(0, int(round(n_sources * ratio)))
