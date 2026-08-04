import cv2
import numpy as np

# 加载图像
image = cv2.imread('input_image.jpg')

# 添加高斯噪音
def add_gaussian_noise(image, mean=0, sigma=25):
    h, w, c = image.shape
    gaussian = np.random.normal(mean, sigma, (h, w, c))
    noisy_image = image + gaussian
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

noisy_image = add_gaussian_noise(image)

# 添加盐和胡椒噪音
def add_salt_pepper_noise(image, salt_prob=0.05, pepper_prob=0.05):
    noisy_image = np.copy(image)
    salt = np.random.rand(*image.shape[:2]) < salt_prob
    pepper = np.random.rand(*image.shape[:2]) < pepper_prob
    noisy_image[salt] = 255
    noisy_image[pepper] = 0
    return noisy_image

noisy_image = add_salt_pepper_noise(image)

# 添加高斯模糊
blurred_image = cv2.GaussianBlur(image, (5, 5), 0)

# 添加均值模糊
blurred_image = cv2.blur(image, (5, 5))

# 添加中值模糊
blurred_image = cv2.medianBlur(image, 5)

# 添加运动模糊
kernel_size = 15
direction = np.random.rand() * np.pi
kernel = np.zeros((kernel_size, kernel_size))
kernel[int(kernel_size / 2), :] = np.sin(direction)
kernel[:, int(kernel_size / 2)] = np.cos(direction)
kernel /= np.sum(kernel)
blurred_image = cv2.filter2D(image, -1, kernel)

# 显示图像
cv2.imshow('Original Image', image)
cv2.imshow('Noisy Image', noisy_image)
cv2.imshow('Blurred Image', blurred_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
