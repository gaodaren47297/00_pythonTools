import cv2
import os
from pathlib import Path
from typing import Tuple, Union, List
from concurrent.futures import ThreadPoolExecutor, as_completed

# 支持的视频格式
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}


def is_video_file(file_path: Path) -> bool:
    return file_path.suffix.lower() in VIDEO_EXTENSIONS


def safe_path_str(path: Union[str, Path]) -> str:
    """
    兼容中文路径
    """
    return os.fsdecode(os.fsencode(str(path)))


def crop_frame(frame, crop: Tuple[int, int, int, int]):
    """
    裁剪单帧
    crop: (top, bottom, left, right)
    """
    h, w = frame.shape[:2]
    top, bottom, left, right = crop

    y1 = top
    y2 = h - bottom
    x1 = left
    x2 = w - right

    return frame[y1:y2, x1:x2]


def process_single_video(
    input_path: Path,
    output_path: Path,
    crop: Tuple[int, int, int, int]
):
    """
    处理单个视频
    """
    try:
        input_str = safe_path_str(input_path)
        output_str = safe_path_str(output_path)

        cap = cv2.VideoCapture(input_str)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {input_path}")

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        top, bottom, left, right = crop

        new_w = width - left - right
        new_h = height - top - bottom

        if new_w <= 0 or new_h <= 0:
            raise ValueError(f"裁剪尺寸非法: {input_path}")

        # 编码器（mp4 推荐）
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(output_str, fourcc, fps, (new_w, new_h))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cropped = crop_frame(frame, crop)
            writer.write(cropped)

        cap.release()
        writer.release()

        print(f"✅ 完成: {input_path}")

    except Exception as e:
        print(f"❌ 失败: {input_path}, 错误: {e}")


def collect_videos(input_path: Path, recursive=True) -> List[Path]:
    """
    收集视频文件
    """
    videos = []

    if input_path.is_file():
        if is_video_file(input_path):
            videos.append(input_path)
        return videos

    if recursive:
        for root, _, files in os.walk(input_path):
            for f in files:
                p = Path(root) / f
                if is_video_file(p):
                    videos.append(p)
    else:
        for f in input_path.iterdir():
            if f.is_file() and is_video_file(f):
                videos.append(f)

    return videos


def process_videos(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    crop: Tuple[int, int, int, int],
    recursive: bool = False,
    max_workers: int = 4
):
    """
    主API

    参数：
        input_path: 文件或目录
        output_dir: 输出目录
        crop: (top, bottom, left, right)
        recursive: 是否递归
        max_workers: 并发线程数
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    videos = collect_videos(input_path, recursive)

    if not videos:
        print("⚠️ 没有找到视频文件")
        return

    print(f"🎬 共找到 {len(videos)} 个视频，开始处理...")

    futures = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for video_path in videos:
            # 构建输出路径（保持目录结构）
            relative = video_path.relative_to(input_path) if input_path.is_dir() else video_path.name
            output_path = output_dir / relative

            futures.append(
                executor.submit(
                    process_single_video,
                    video_path,
                    output_path,
                    crop
                )
            )

        for future in as_completed(futures):
            future.result()

    print("🎉 全部处理完成")

if __name__ == "__main__":
    # 示例用法
    input_path = fr"F:\2472\第二次实射采集\data_test\1"  # 替换为实际路径
    output_dir = fr"F:\2472\第二次实射采集\data_test\2"   # 替换为实际路径
    crop = (40, 40, 300, 300)  # 上、下、左、右裁剪像素数

    process_videos(input_path, output_dir, crop,recursive=False,max_workers=4)
