import os
import shutil
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed


# 支持的图像后缀
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _create_hog():
    """创建一次 HOG 检测器（线程内复用）"""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def _lap_var(gray):
    """拉普拉斯方差，值越小通常越模糊"""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _person_boxes_hog(image_bgr, hog, detect_scale=1.05):
    """
    使用 HOG 行人检测获取人物框
    返回: [(x1, y1, x2, y2), ...]
    """
    rects, _ = hog.detectMultiScale(
        image_bgr,
        winStride=(8, 8),
        padding=(8, 8),
        scale=detect_scale
    )

    boxes = []
    h, w = image_bgr.shape[:2]
    for (x, y, rw, rh) in rects:
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + rw)
        y2 = min(h, y + rh)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def _resize_for_detect(image_bgr, max_side=960):
    """
    检测前缩放：减少 HOG 耗时。
    返回: resized_img, scale_x, scale_y
    """
    h, w = image_bgr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return image_bgr, 1.0, 1.0

    scale = max_side / float(long_side)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, w / float(new_w), h / float(new_h)


def _scale_boxes_back(boxes, sx, sy, orig_w, orig_h):
    """把缩放图上的框映射回原图"""
    out = []
    for (x1, y1, x2, y2) in boxes:
        ox1 = max(0, min(orig_w, int(round(x1 * sx))))
        oy1 = max(0, min(orig_h, int(round(y1 * sy))))
        ox2 = max(0, min(orig_w, int(round(x2 * sx))))
        oy2 = max(0, min(orig_h, int(round(y2 * sy))))
        if ox2 > ox1 and oy2 > oy1:
            out.append((ox1, oy1, ox2, oy2))
    return out


def _check_one_image(
    image_path,
    person_blur_threshold=80.0,
    dark_threshold=40.0,
    whole_image_fallback_blur=50.0,
    detect_resize_max_side=960,
    detect_scale=1.05
):
    """
    检查单张图像：是否人物模糊/过暗
    返回: (image_path, should_move, reason)
    """
    image = cv2.imread(image_path)
    if image is None:
        return image_path, False, "无效图像"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark_value = gray.mean()
    is_dark = dark_value < dark_threshold

    h, w = image.shape[:2]
    detect_img, sx, sy = _resize_for_detect(image, max_side=detect_resize_max_side)

    # 线程内创建并复用 HOG（避免全局共享对象并发风险）
    hog = _create_hog()
    boxes_small = _person_boxes_hog(detect_img, hog=hog, detect_scale=detect_scale)
    boxes = _scale_boxes_back(boxes_small, sx, sy, w, h)

    person_blur_values = []
    if boxes:
        for (x1, y1, x2, y2) in boxes:
            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            person_blur_values.append(_lap_var(roi))

        blur_value = max(person_blur_values) if person_blur_values else _lap_var(gray)
        is_blurry = blur_value < person_blur_threshold
        reason = f"人物清晰度: {blur_value:.2f}, 亮度: {dark_value:.2f}, 人物数: {len(person_blur_values)}"
    else:
        blur_value = _lap_var(gray)
        is_blurry = blur_value < whole_image_fallback_blur
        reason = f"未检测到人, 整图清晰度: {blur_value:.2f}, 亮度: {dark_value:.2f}"

    return image_path, (is_blurry or is_dark), reason


def _safe_move(src_path, dst_dir):
    """移动文件并避免重名覆盖"""
    filename = os.path.basename(src_path)
    target_path = os.path.join(dst_dir, filename)

    if os.path.exists(target_path):
        name, ext = os.path.splitext(filename)
        idx = 1
        while True:
            new_name = f"{name}_{idx}{ext}"
            new_target = os.path.join(dst_dir, new_name)
            if not os.path.exists(new_target):
                target_path = new_target
                break
            idx += 1

    shutil.move(src_path, target_path)
    return target_path


def filter_images(
    src_dir,
    dest_dir,
    person_blur_threshold=80.0,
    dark_threshold=40.0,
    whole_image_fallback_blur=50.0,
    workers=None,
    detect_resize_max_side=960,
    detect_scale=1.05
):
    """
    并行筛选目录下图片，将人物模糊或过暗图片移动到目标目录
    """
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir, exist_ok=True)

    if workers is None:
        cpu = os.cpu_count() or 4
        workers = min(8, max(2, cpu))

    # 预收集图片路径（减少循环中多次判断）
    image_paths = []
    for filename in os.listdir(src_dir):
        if filename.lower().endswith(VALID_EXTENSIONS):
            file_path = os.path.join(src_dir, filename)
            if os.path.isfile(file_path):
                image_paths.append(file_path)

    total = len(image_paths)
    if total == 0:
        print("未找到可处理图片。")
        return

    print(f"开始处理: 共 {total} 张, 线程数: {workers}")

    moved_count = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _check_one_image,
                image_path,
                person_blur_threshold,
                dark_threshold,
                whole_image_fallback_blur,
                detect_resize_max_side,
                detect_scale
            )
            for image_path in image_paths
        ]

        for i, fut in enumerate(as_completed(futures), 1):
            image_path, should_move, info = fut.result()

            if should_move:
                _safe_move(image_path, dest_dir)
                moved_count += 1
                print(f"[{i}/{total}] 移动: {os.path.basename(image_path)} [{info}]")
            else:
                if i % 50 == 0 or i == total:
                    print(f"[{i}/{total}] 已检查")

    print(f"处理完成: 总计 {total} 张, 移动 {moved_count} 张, 保留 {total - moved_count} 张")


if __name__ == "__main__":
    # 改成你的实际路径
    source_directory = r"C:\Users\13777\Desktop\record_20250401_111202_fixed_640_conf0.2\img_nolabel"
    destination_directory = source_directory + r"\filtered_blur_dark"

    # 参数说明：
    # person_blur_threshold 越大 => 越容易判定“人物模糊”
    # dark_threshold 越大 => 越容易判定“过暗”
    # detect_resize_max_side 越小 => 更快但人物检测可能更不稳定
    filter_images(
        src_dir=source_directory,
        dest_dir=destination_directory,
        person_blur_threshold=90.0,
        dark_threshold=25.0,
        whole_image_fallback_blur=25.0,
        workers=None,                # 自动
        detect_resize_max_side=1280,  # 速度/精度折中，可尝试 720 提速
        detect_scale=1.05
    )
