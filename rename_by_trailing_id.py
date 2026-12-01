#!/usr/bin/env python3
"""
按「文件名最后一个下划线后的数字」对齐两个文件夹的文件名。

用途（与工程其它脚本解耦，可单独运行）:
  把 SRC_DIR 中每个文件，改名为 REF_DIR 中「尾号相同」的那个完整文件名。

示例:
  images_960/IMG_8*8_202909.jpg
  ima_960_LINEAR/IMG_20261022_202909.jpg
  → 尾号都是 202909，则 LINEAR 侧改名为 IMG_8*8_202909.jpg

默认 DRY_RUN=True 只打印计划；确认无误后设 APPLY=True，或:
  python rename_by_trailing_id.py --apply
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path



# True: 只打印 旧名 -> 新名；False: 真正 rename
DRY_RUN = True

# 精确尾号对不上时，若「一侧尾号是另一侧的后缀」且唯一，是否采用（处理 84053 vs 184053）
ALLOW_UNIQUE_SUFFIX_MATCH = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# ===========================================================

_TRAIL_ID = re.compile(r"_(\d+)$")


def trailing_id(name: str) -> str | None:
    """取 stem 中最后一个 _ 后的纯数字；没有则 None。"""
    m = _TRAIL_ID.search(Path(name).stem)
    return m.group(1) if m else None


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"目录不存在: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def index_by_id(files: list[Path]) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = defaultdict(list)
    for p in files:
        k = trailing_id(p.name)
        if k is None:
            idx["__NO_ID__"].append(p)
        else:
            idx[k].append(p)
    return idx


def resolve_ref_name(
    src_id: str,
    ref_idx: dict[str, list[Path]],
    allow_suffix: bool,
) -> tuple[str | None, str]:
    """
    返回 (目标文件名, 匹配方式说明)。
    匹配失败返回 (None, reason)。
    """
    if src_id in ref_idx and src_id != "__NO_ID__":
        refs = ref_idx[src_id]
        if len(refs) == 1:
            return refs[0].name, "exact"
        return None, f"参照侧尾号 {src_id} 有 {len(refs)} 个文件: {[p.name for p in refs]}"

    if allow_suffix:
        # src 尾号是 ref 尾号的后缀，或反之；且候选唯一
        cands = []
        for rid, rfiles in ref_idx.items():
            if rid == "__NO_ID__":
                continue
            if rid.endswith(src_id) or src_id.endswith(rid):
                for rf in rfiles:
                    cands.append((rid, rf))
        if len(cands) == 1:
            rid, rf = cands[0]
            return rf.name, f"suffix({src_id}~{rid})"
        if len(cands) > 1:
            return None, (
                f"后缀模糊匹配不唯一: {[f'{rid}:{rf.name}' for rid, rf in cands]}"
            )

    return None, f"参照目录无尾号 {src_id}"


def plan_renames(
    src_dir: Path,
    ref_dir: Path,
    allow_suffix: bool,
) -> tuple[list[tuple[Path, Path, str]], list[str]]:
    """返回 ([(src_path, dst_path, how), ...], [warn/error, ...])。"""
    src_files = list_images(src_dir)
    ref_files = list_images(ref_dir)
    ref_idx = index_by_id(ref_files)

    plans: list[tuple[Path, Path, str]] = []
    issues: list[str] = []

    # 参照侧重复尾号
    for k, ps in ref_idx.items():
        if k != "__NO_ID__" and len(ps) > 1:
            issues.append(f"[ref-dup] 尾号 {k}: {[p.name for p in ps]}")

    used_targets: dict[str, Path] = {}

    for src in src_files:
        sid = trailing_id(src.name)
        if sid is None:
            issues.append(f"[skip] 无尾号数字: {src.name}")
            continue

        target_name, how = resolve_ref_name(sid, ref_idx, allow_suffix)
        if target_name is None:
            issues.append(f"[unmatched] {src.name}  ({how})")
            continue

        dst = src_dir / target_name
        if src.name == target_name:
            issues.append(f"[same] 已是目标名，跳过: {src.name}")
            continue

        if dst.exists() and dst.resolve() != src.resolve():
            issues.append(
                f"[conflict] 目标已存在，跳过: {src.name} -> {target_name}"
            )
            continue

        if target_name in used_targets:
            issues.append(
                f"[collision] 多个源对应同一目标名 {target_name}: "
                f"{used_targets[target_name].name} 与 {src.name}"
            )
            continue

        used_targets[target_name] = src
        plans.append((src, dst, how))

    return plans, issues


def main(argv: list[str] | None = None) -> int:
    src=FR"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/images/"      #需要修改的目录
    ref=FR"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/960_area/images/"        #参考文件目录

    parser = argparse.ArgumentParser(
        description="按尾号数字，将 SRC_DIR 文件名改为 REF_DIR 中的对应名字"
    )
    parser.add_argument("--src", type=Path, default=src, help="要改名的目录")
    parser.add_argument("--ref", type=Path, default=ref, help="名字参照目录")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="真正执行 rename（默认只 dry-run）",
    )
    parser.add_argument(
        "--no-suffix",
        action="store_true",
        help="禁用唯一后缀模糊匹配",
    )
    args = parser.parse_args(argv)

    do_apply = bool(args.apply) or (not DRY_RUN)
    allow_suffix = ALLOW_UNIQUE_SUFFIX_MATCH and (not args.no_suffix)

    plans, issues = plan_renames(args.src, args.ref, allow_suffix)

    print(f"SRC: {args.src}")
    print(f"REF: {args.ref}")
    print(f"模式: {'APPLY' if do_apply else 'DRY-RUN'}  "
          f"suffix_match={allow_suffix}")
    print(f"计划改名: {len(plans)}  问题/跳过: {len(issues)}")
    print("-" * 60)

    for src, dst, how in plans:
        tag = f"[{how}]"
        print(f"{src.name}\n  -> {dst.name}  {tag}")

    if issues:
        print("-" * 60)
        print("问题 / 跳过:")
        for line in issues:
            print(f"  {line}")

    if not plans:
        print("无可执行改名。")
        return 0 if not any(x.startswith("[unmatched]") or x.startswith("[conflict]")
                            or x.startswith("[collision]") or x.startswith("[ref-dup]")
                            for x in issues) else 1

    if not do_apply:
        print("-" * 60)
        print("当前为 DRY-RUN，未改任何文件。确认后执行:")
        print(f"  python {Path(__file__).name} --apply")
        return 0

    ok, fail = 0, 0
    for src, dst, _how in plans:
        try:
            src.rename(dst)
            ok += 1
        except OSError as e:
            print(f"[error] {src.name} -> {dst.name}: {e}")
            fail += 1

    print("-" * 60)
    print(f"完成: 成功 {ok}, 失败 {fail}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
