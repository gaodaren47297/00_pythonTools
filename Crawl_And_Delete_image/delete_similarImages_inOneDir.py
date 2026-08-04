import os
from pathlib import Path
from PIL import Image
import imagehash


def find_and_deduplicate_images(
        folder_path: str,
        threshold: int = 5,
        dry_run: bool = True
):
    """
    基于 pHash 对文件夹内的图片进行去重处理。

    :param folder_path: 目标图片文件夹路径
    :param threshold: 汉明距离阈值。
                      0: 几乎完全一致；
                      1-5: 高度相似（轻微压缩/缩放/改色）；
                      >10: 差异较大。
    :param dry_run: 如果为 True，仅打印拟删除文件，不实际删除/移动；为 False 时实际删除。
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"错误: 路径 '{folder_path}' 不存在。")
        return

    # 1. 支持的图像格式后缀
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    image_paths = [
        p for p in folder.rglob("*")
        if p.suffix.lower() in valid_extensions and p.is_file()
    ]

    print(f"扫描到 {len(image_paths)} 张图片，开始计算 pHash...")

    # 2. 提取每张图片的 pHash 及元数据
    image_records = []
    for path in image_paths:
        try:
            with Image.open(path) as img:
                # 计算感知哈希 (pHash)
                h = imagehash.phash(img)
                # 获取图片尺寸（像素总量），用于后续保留最高画质图片
                width, height = img.size
                resolution = width * height
                # 获取文件大小
                file_size = path.stat().st_size

                image_records.append({
                    "path": path,
                    "hash": h,
                    "resolution": resolution,
                    "file_size": file_size
                })
        except Exception as e:
            print(f"无法读取图片 {path.name}: {e}")

    # 3. 聚类分组：根据阈值将相似图片归为同组
    # groups 结构: [[rec1, rec2], [rec3, rec4, rec5]]
    groups = []

    for record in image_records:
        matched_group = None
        for group in groups:
            # 与当前组的代表图片（通常是第一张）比对汉明距离
            distance = record["hash"] - group[0]["hash"]
            if distance <= threshold:
                matched_group = group
                break

        if matched_group is not None:
            matched_group.append(record)
        else:
            groups.append([record])

    # 4. 执行去重与保留策略
    total_duplicates = 0

    print("\n" + "=" * 50)
    print(f"去重分析完成 (当前设置阈值 Threshold = {threshold})")
    print("=" * 50)

    for i, group in enumerate(groups, 1):
        if len(group) > 1:
            total_duplicates += (len(group) - 1)

            # 排序策略：优先保留【分辨率最大】的；若分辨率相同，保留【文件体积最大】的
            group.sort(key=lambda x: (x["resolution"], x["file_size"]), reverse=True)

            keep = group[0]
            remove_list = group[1:]

            print(f"\n[相似组 #{i}] 找到 {len(group)} 张相似图片:")
            print(f"  [保留] -> {keep['path'].name} ({keep['resolution']}px, {keep['file_size'] / 1024:.1f}KB)")

            for item in remove_list:
                dist = item["hash"] - keep["hash"]
                print(f"  [删除] -> {item['path'].name} (与保留图距离: {dist})")

                if not dry_run:
                    try:
                        os.remove(item["path"])
                    except Exception as e:
                        print(f"    └─ 删除失败: {e}")

    print("\n" + "=" * 50)
    if dry_run:
        print(f"模拟运行结束：共发现 {total_duplicates} 张重复/相似图片。")
        print("提示：若确认要实际删除文件，请将参数设为 `dry_run=False`。")
    else:
        print(f"去重完成：成功清理 {total_duplicates} 张图片。")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 替换为你本地的图片文件夹路径
    TARGET_FOLDER = "/home/gp/桌面/2472_target/0720/4k/VID_4K_20260720_181436"

    # 阈值建议：
    # 0: 精确匹配
    # 1-4: 高度相似（允许轻微压缩/水印/尺寸变化）
    # 5-8: 较宽松相似
    THRESHOLD_VALUE = 0

    # 建议先以 dry_run=True 运行，确认无误后再改为 False 实际删除
    find_and_deduplicate_images(
        folder_path=TARGET_FOLDER,
        threshold=THRESHOLD_VALUE,
        dry_run=False
    )