# Offline Data Augmentation

Standalone offline augmentation tool for object detection. **Does not import or modify `ultralytics`.**

## Features

- Input: images + **YOLO txt** or **Pascal VOC xml** labels
- Output: augmented images + labels (YOLO or VOC)
- **Ratio-based generation**: `augment_ratio: 0.2` with 100 source pairs → ~20 new pairs
- **Flexible augment selection** via `augments` block (`enable: true/false`)
- **Configurable grid** for mosaic / mixup / cutmix: `4`, `9`, or `[4, 9, 16, 25]` (random per sample)
- **Box filtering** after mix augmentations (`min_box_area`, `min_box_side`)
- **Semantic filenames**: `{source_stem}_{aug_tags}_{seq}.jpg` (mixup/cutmix use first source image stem)
- Optional `dataset.yaml` for direct YOLO training

## Input layout

**YOLO (recommended):**

```text
dataset/
  images/
    a.jpg
    b.jpg
  labels/
    a.txt
    b.txt
```

## Install

```bash
cd offline_augment
pip install -r requirements.txt
```

## Generate augmented data

```bash
python augment_offline.py \
  --input /path/to/dataset \
  --output /path/to/aug_out \
  --ratio 0.2 \
  --config config.example.yaml
```

Example: 100 image-label pairs × `augment_ratio: 0.2` → **20** augmented pairs.

## Output naming

| Augmentation | Filename example |
|--------------|------------------|
| Mosaic 4-grid + HSV | `cat001_mosa4_hsv_0000.jpg` |
| MixUp 2-image | `cat001_mixu2_0001.jpg` |
| CutMix + flip | `cat001_cutm2_hflp_0002.jpg` |
| Single + affine only | `cat001_affn_0003.jpg` |

MixUp / CutMix always use the **first source image** stem for naming.

## Grid configuration

```yaml
augments:
  mosaic:
    enable: true
    grid: [4, 9, 16, 25]   # random pick each sample
  mixup:
    enable: true
    grid: [2, 4, 9]        # 2=classic 2-image; 4/9/16/25=multi-image blend
  cutmix:
    enable: true
    grid: [2, 4, 9]        # 2=classic patch; >2=grid collage
```

## Box filtering (mix augmentations only)

```yaml
mix_filter:
  min_box_area: 16   # pixels², 0=disable
  min_box_side: 4    # pixels, 0=disable
```

Applied after mosaic / mixup / cutmix when boxes are merged from multiple images.

## Flexible augment selection

See `config.example.yaml` for full options. Combination rules:

| Type | Behavior |
|------|----------|
| `mosaic` / `mixup` / `cutmix` | One chosen at random per sample from enabled |
| `affine` / `hsv` / `fliplr` / `flipud` | Applied in sequence if enabled |

## Visualize

```bash
python visualize.py --data /path/to/aug_out --num 20
```

## Config reference

| Key | Description |
|-----|-------------|
| `augment_ratio` | `round(source_count × ratio)` output pairs |
| `augments.*.grid` | Puzzle count: int, YAML list `[4,9,16]`, or string `"4,9,16"`; **each sample randomly picks one** |
| `mix_filter.min_box_area` | Min box area in pixels² after mix |
| `mix_filter.min_box_side` | Min box shortest side in pixels after mix |

## Notes

- Only `offline_augment/` is modified; `ultralytics/` is untouched.
- Use `visualize.py` to verify labels after augmentation.
