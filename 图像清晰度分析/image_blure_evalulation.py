import cv2
import argparse
import numpy as np
import os
from pathlib import Path

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def cv_imread(file_path, flags=cv2.IMREAD_COLOR):
    """读取中文路径的图像文件。"""
    try:
        file_bytes = np.fromfile(file_path, dtype=np.uint8)
        return cv2.imdecode(file_bytes, flags)
    except Exception as e:
        print(f"读取图像 {file_path} 时发生错误: {e}")
        return None


def cv_imwrite(save_path, img, params=None):
    """保存图像到中文路径。"""
    if params is None:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    try:
        ext = os.path.splitext(save_path)[1] or ".jpg"
        success, encoded = cv2.imencode(ext, img, params)
        if success:
            encoded.tofile(save_path)
            return True
        print("图像编码失败。")
        return False
    except Exception as e:
        print(f"保存图像到 {save_path} 时发生错误: {e}")
        return False


def variance_of_laplacian(image):
    # 计算图像的拉普拉斯变换并返回其方差
    return cv2.Laplacian(image, cv2.CV_64F).var()


def draw_text_top_right(image, text, font_scale=0.8, thickness=2,
                         text_color=(0, 0, 255), bg_color=(0, 0, 0), margin=10):
    """在图像右上角绘制带背景的文字，返回绘制后的图像。"""
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    h, w = image.shape[:2]
    x1 = w - tw - margin
    y1 = margin
    x2 = w - margin
    y2 = y1 + th + baseline

    # 半透明背景框
    # overlay = image.copy()
    # cv2.rectangle(overlay, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), bg_color, -1)
    # alpha = 0.55
    # image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    # 文字（右对齐）
    org = (x1, y1 + th)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                text_color, thickness, cv2.LINE_AA)
    return image


# 构建命令行参数解析器
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--images", required=True, help="path to input directory of images")
ap.add_argument("-o", "--output", default=None,
                help="path to output directory for annotated images (default: <input>_blurry_eval")
ap.add_argument("-t", "--threshold", type=float, default=100.0,
                help="focus measures that fall below this value will be considered 'blurry'")
args = vars(ap.parse_args())

# 遍历输入图像（使用标准库递归遍历，不依赖 imutils）
images_root = Path(args["images"])
if images_root.is_dir():
    image_paths = [str(p) for p in sorted(images_root.rglob("*")) if p.suffix.lower() in IMG_EXTS]
elif images_root.is_file() and images_root.suffix.lower() in IMG_EXTS:
    image_paths = [str(images_root)]
else:
    image_paths = []

if not image_paths:
    print(f"未在 {args['images']} 中找到任何图片。")
else:
    print(f"共找到 {len(image_paths)} 张图片，开始评估模糊度...\n")

# 输出目录
output_dir = args["output"]
if output_dir is None:
    if images_root.is_dir():
        output_dir = str(images_root) + "_blurry_eval"
    else:
        output_dir = os.path.join(os.path.dirname(str(images_root)), "blurry_eval")
os.makedirs(output_dir, exist_ok=True)

blurry_count = 0
saved_count = 0
for imagePath in image_paths:
    # 加载图像并转换为灰度图（支持中文路径）
    image = cv_imread(imagePath)
    if image is None:
        print(f"跳过无法读取的图片: {imagePath}")
        continue
    #如果是多通道彩色图，转换为单通道灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    # 计算拉普拉斯方差
    fm = variance_of_laplacian(gray)

    text = "Clear"
    # 如果方差小于阈值，则认为图像是模糊的
    if fm < args["threshold"]:
        text = "Blurry"
        blurry_count += 1

    # 在右上角绘制方差与判定结果
    # label = f"{text}: {fm:.2f}"
    label = f"Laplacian: {fm:.2f}"
    image_anno = draw_text_top_right(image, label)

    # 保持原子目录结构，保存到输出目录
    rel = os.path.relpath(imagePath, str(images_root) if images_root.is_dir() else os.path.dirname(str(images_root)))
    save_path = os.path.join(output_dir, rel)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ok = cv_imwrite(save_path, image_anno)
    if ok:
        saved_count += 1

    print(f"{imagePath}: {text} ({fm:.2f}) -> {save_path}")

print(f"\n评估完成：共 {len(image_paths)} 张，其中模糊 {blurry_count} 张，已保存 {saved_count} 张标注图到 {output_dir}")


'''
# # 默认输出到 <输入目录>_blurry_eval
# python image_blure_evalulation.py --images /your/image/dir

# # 指定输出目录
python 图像清晰度分析/image_blure_evalulation.py --images r"/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/test_balloon_onBG12031/images/" --output r"/home/gaoping/桌面/B/ --threshold 10"

# # 调整阈值
# python image_blure_evalulation.py --images /your/image/dir --threshold 80
'''
