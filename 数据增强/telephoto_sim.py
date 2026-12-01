# -*- coding: utf-8 -*-
"""
长焦镜头成像风格模拟
====================
基于对 长焦镜头图像 vs 普通图像 的量化统计分析（analyze_diff.py）设计，
不是凭主观感觉调参。

数据驱动的核心结论（长焦相对普通图）：
  - 暗部黑电平 18 -> 41  (×2.24, 最显著特征, 发灰/雾感)
  - 饱和度       70 -> 38  (×0.54, 降一半)
  - 彩色噪声     1.04->0.41(×0.39, 彩噪极少)
  - 亮度/彩噪比  9.2 ->13.3(×1.44, 以亮度噪为主)
  - 整体对比度   61  ->45  (×0.74, 动态范围压缩)
  - 高频细节     4.97->3.93(×0.79, 细碎纹理衰减)
  - 边缘锐利度   1.53->1.30(×0.85, 边缘过渡变宽)
  - 边缘强度     60  ->58  (×0.98, 大轮廓几乎不丢!)
  - 亮度噪声     7.48->5.48(×0.73, 反而更少, 不要加噪!)

=> 处理链（按贡献度排序）:
  1. 暗部抬升 + 对比度压缩  (模拟空气透视/雾感, 贡献最大)
  2. 饱和度降低 ~40%
  3. 高频纹理抑制 (双边滤波保边抹细节, 不用高斯)
  4. 彩噪抑制 + 亮度噪声微降 (不要加噪!)
  5. 边缘过渡柔化 (轻微, 不破坏轮廓)

用法:
  python3 telephoto_sim.py <输入图或目录> [输出目录] [--strength 0.8]

    # 处理整个目录
    python3 telephoto_sim.py 其他图像 telephoto_out --strength 1.0

    # 处理单张
    python3 telephoto_sim.py 某图.jpg 输出目录 --strength 1.0

    # strength 可调: 0.5 轻微, 1.0 标准, 1.3 强烈


"""
import cv2
import numpy as np
import os
import glob
import argparse


def apply_telephoto_style(img_bgr, strength=1.0):
    """
    将普通图像转换为长焦镜头风格。
    strength: 0.0~1.5, 1.0 为标准长焦效果, 越大越强烈。
    """
    img = img_bgr.astype(np.float32)
    H, W = img.shape[:2]
    s = float(strength)

    # ============================================================
    # 1. 暗部抬升 + 对比度压缩  (最核心, 模拟空气透视/雾感)
    #    数据: black_level 18->41, gray_range 222->182, gray_std 61->45
    #    做法: 把暗部往上抬, 同时压缩整体动态范围, 制造发灰雾感
    # ============================================================
    # 1a. 暗部抬升: 用 gamma<1 + 黑电平偏移
    #     数据验证: black_lift=6 仍偏高(p1 49 vs 目标 41), 降到 4
    black_lift = 4.0 * s  # 暗部抬升量(0-255)
    # 按亮度做距离权重: 暗区抬升多, 亮区几乎不动
    gray0 = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    lift_weight = np.clip(1.0 - gray0 / 80.0, 0.0, 1.0)
    img1 = img + black_lift * lift_weight[..., None]

    # 1b. 对比度压缩: 把动态范围从 ~222 压到 ~182
    #     数据验证: 0.18 对比度压缩合适(gray_std 0.96 OK)
    gray_mean = img1.mean()
    contrast_factor = 1.0 - 0.18 * s   # 对比度降到 0.82
    img1 = (img1 - gray_mean) * contrast_factor + gray_mean

    # 1c. 轻微全局雾: 叠加一层很淡的白雾 (空气散射)
    #     雾浓度随 strength, 暗区雾更明显
    haze_amount = 0.06 * s
    img1 = img1 * (1.0 - haze_amount) + 200.0 * haze_amount

    img1 = np.clip(img1, 0, 255)

    # ============================================================
    # 2. 饱和度降低  (第二显著: sat 70->38, ×0.54)
    #    数据验证: 0.40 降过头(sat 28 vs 目标 38), 降到 0.28
    # ============================================================
    sat_factor = 1.0 - 0.28 * s   # 饱和度降到 0.72
    hsv = cv2.cvtColor(img1.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= sat_factor
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    img2 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # ============================================================
    # 3. 高频纹理抑制 (双边滤波, 保边抹细节)
    #    数据: dog_high_freq 4.97->3.93 (×0.79, 仅降21%), edge_strength 几乎不变(58->58)
    #    => 高频衰减很轻微, 不是大幅模糊! 主要特征是对比度/饱和度/暗部
    #    数据验证: 双边滤波削太多(edge_strength 40 vs 58), 必须大幅减弱
    #    正解: 用边缘 mask 让双边只在平坦区生效, 且混入比例很小
    # ============================================================
    # 双边滤波: d=5~9, sigma_color 控制抹纹理强度, sigma_space 控制空间范围
    d = 7
    sigma_color = 20.0 * s
    sigma_space = 4.0
    bilateral = cv2.bilateralFilter(img2.astype(np.uint8), d, sigma_color, sigma_space)
    bilateral = bilateral.astype(np.float32)
    # 计算边缘 mask: 边缘区保持原图, 平坦区用双边结果
    gray2 = cv2.cvtColor(img2.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray2, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray2, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx ** 2 + gy ** 2)
    # 平滑 mask 避免边界突兀
    edge_mag = cv2.GaussianBlur(edge_mag, (7, 7), 2.0)
    # flat_weight: 平坦区=1(用双边), 边缘区=0(用原图)
    # 阈值 15: 梯度>15 即视为边缘, 保护范围更宽
    flat_weight = np.clip(1.0 - edge_mag / 15.0, 0.0, 1.0)
    # 只在平坦区抹纹理, 混入比例小 (高频只降~20%)
    flat_mix = flat_weight * 0.20 * s   # 平坦区最多混入 20% 双边结果
    img3 = img2 * (1.0 - flat_mix[..., None]) + bilateral * flat_mix[..., None]
    img3 = np.clip(img3, 0, 255)

    # ============================================================
    # 4. 彩噪抑制 + 亮度噪声微降  (数据: 彩噪 ×0.39, 亮度噪 ×0.73)
    #    注意: 长焦噪声更少, 不要加噪! 只做轻微降噪
    # ============================================================
    # 4a. 彩噪抑制: 在 Lab 的 a/b 通道做轻微模糊
    lab = cv2.cvtColor(img3.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]
    # 轻微中值滤波去彩噪斑点
    a_denoise = cv2.medianBlur(a_ch.astype(np.uint8), 3).astype(np.float32)
    b_denoise = cv2.medianBlur(b_ch.astype(np.uint8), 3).astype(np.float32)
    chroma_denoise_strength = 0.5 * s
    lab[:, :, 1] = a_ch * (1 - chroma_denoise_strength) + a_denoise * chroma_denoise_strength
    lab[:, :, 2] = b_ch * (1 - chroma_denoise_strength) + b_denoise * chroma_denoise_strength
    img4 = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    # 4b. 亮度噪声: 不做降噪!
    #     数据洞察: 长焦 edge_strength(58) 和普通(60) 几乎一样,
    #     平坦区的梯度来自亮度颗粒噪声。降噪会同时降 edge_strength。
    #     长焦 noise_std=5.48 只比普通 7.48 略少, 不需要主动降噪,
    #     前面的对比度压缩已自然让噪声略降。保持原图噪声即可。

    # ============================================================
    # 5. 边缘过渡柔化 (轻微, 数据: edge_sharp_ratio 1.53->1.30)
    #    边缘强度不变但过渡变宽 => 用很轻的边缘扩散
    #    注意: 这步会削 edge_strength, 必须很轻
    # ============================================================
    gray = cv2.cvtColor(img4.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 用一次很轻的高斯(σ小)做边缘过渡柔化, 再和原图按边缘mask混合
    # 只在边缘附近柔化, 平坦区不动
    soft = cv2.GaussianBlur(img4, (3, 3), 0.8)
    # 边缘检测: 用 Sobel 找边缘
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx ** 2 + gy ** 2)
    edge_mag = cv2.GaussianBlur(edge_mag, (5, 5), 1.5)
    edge_norm = np.clip(edge_mag / 50.0, 0, 1)
    # 在边缘处混入柔化结果 (很轻, 0.12)
    edge_soft_amount = 0.12 * s
    img5 = img4 * (1 - edge_norm[..., None] * edge_soft_amount) + \
           soft * (edge_norm[..., None] * edge_soft_amount)
    img5 = np.clip(img5, 0, 255)

    return img5.astype(np.uint8)


def process_one(in_path, out_path, strength=1.0):
    img = cv2.imread(in_path)
    if img is None:
        print(f"  [跳过] 无法读取: {in_path}")
        return False
    out = apply_telephoto_style(img, strength=strength)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def main():
    #  python3 ./数据增强/telephoto_sim.py '/home/gaoping/桌面/test/123' '/home/gaoping/桌面/test/123——tele' --strength 1.5
    input='/home/gaoping/桌面/test/123'
    output=input+'telephoto'
    strength=1.2
    ap = argparse.ArgumentParser(description='长焦镜头成像风格模拟')
    ap.add_argument('input', default=input,help='输入图片或目录')
    ap.add_argument('output', default=output,nargs='?', help='输出目录 (默认 telephoto_out)')
    ap.add_argument('--strength', type=float, default=strength,
                    help='效果强度 0.0~1.5, 默认 1.0')
    args = ap.parse_args()

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, '*.jpg')) +
                       glob.glob(os.path.join(args.input, '*.png')) +
                       glob.glob(os.path.join(args.input, '*.jpeg')))
        print(f"处理 {len(files)} 张图, strength={args.strength}, 输出到 {args.output}")
        ok = 0
        for i, f in enumerate(files):
            name = os.path.basename(f)
            outp = os.path.join(args.output, name)
            if process_one(f, outp, args.strength):
                ok += 1
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(files)} ...")
        print(f"完成: {ok}/{len(files)}")
    else:
        name = os.path.basename(args.input)
        outp = os.path.join(args.output, name)
        if process_one(args.input, outp, args.strength):
            print(f"完成: {outp}")


if __name__ == '__main__':
    main()
