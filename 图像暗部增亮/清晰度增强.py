import cv2
import numpy as np


def enhance_image_quality(image_path, denoise_strength=10, clahe_clip=2.0, sharpness_amount=1.5):
    """
    综合去噪、对比度增强和锐化处理以提升图像清晰度

    参数:
        image_path: 输入图像路径
        denoise_strength: 去噪强度 (非负整数，越大去噪越强但可能损失细节)
        clahe_clip: CLAHE 对比度限制阈值 (通常 2.0-4.0)
        sharpness_amount: 锐化强度系数 (大于 1.0 表示锐化)
    """
    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print("无法加载图像，请检查路径。")
        return None

    # 2. 去噪 (使用快速非局部均值去噪)
    # h 参数决定滤波器强度，较高的值会去除更多噪声，但也会去除图像细节
    img_denoised = cv2.fastNlMeansDenoisingColored(img, None, denoise_strength, denoise_strength, 7, 21)

    # 3. 转换为 LAB 色彩空间，只处理亮度通道 (L) 以避免色彩失真
    lab = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 4. 应用 CLAHE (限制对比度的自适应直方图均衡化)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)

    # 合并通道并转回 BGR
    lab_enhanced = cv2.merge((l_enhanced, a, b))
    img_clahe = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 5. 应用 Unsharp Masking (反锐化掩模) 提升锐度
    # 生成高斯模糊图像
    gaussian_blur = cv2.GaussianBlur(img_clahe, (0, 0), 3)

    # 计算锐化结果: Output = Input + amount * (Input - Blurred)
    # 使用 addWeighted 实现: dst = src1*alpha + src2*beta + gamma
    img_final = cv2.addWeighted(img_clahe, sharpness_amount, gaussian_blur, -(sharpness_amount - 1), 0)

    return img_final


# 使用示例
if __name__ == "__main__":
    image_path = r'/home/gaoping/0workspace/01project/CSY2472/project_person_target_balloon/video20260320_images/182801/18280103245.jpg'

    result = enhance_image_quality(
        image_path,
        denoise_strength=3,  # 根据噪声情况调整，噪声大可适当调大
        clahe_clip=1.5,  # 适当提高对比度
        sharpness_amount=1.3  # 增强锐化程度
    )

    if result is not None:
        # 显示原图和处理后图像对比 (需要手动调整窗口大小查看细节)
        original = cv2.imread(image_path)

        # 简单的横向拼接展示
        h, w = original.shape[:2]
        # 缩放处理后图像以匹配原图高度（如果尺寸因去噪有微小变化可忽略，通常一致）
        display_original = cv2.resize(original, (w, h))
        display_result = cv2.resize(result, (w, h))

        comparison = np.hstack((display_original, display_result))

        cv2.imshow('Original (Left) vs Enhanced (Right)', comparison)
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # 可选：保存结果
        # cv2.imwrite('enhanced_result.jpg', result)

