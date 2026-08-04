import cv2
import numpy as np

# 加载图像和标签
image = cv2.imread('input_image.jpg')
label = cv2.imread('input_label.jpg', cv2.IMREAD_GRAYSCALE)

# 随机生成缩放比例
scale_factor = np.random.uniform(0.8, 1.2)  # 随机缩放到 80% - 120% 之间

# 随机生成缩放后的图像和标签大小
scaled_height = int(image.shape[0] * scale_factor)
scaled_width = int(image.shape[1] * scale_factor)

# 随机缩放图像
scaled_image = cv2.resize(image, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)

# 随机缩放标签
scaled_label = cv2.resize(label, (scaled_width, scaled_height), interpolation=cv2.INTER_NEAREST)

# 计算坐标缩放比例
x_scale = scaled_width / image.shape[1]
y_scale = scaled_height / image.shape[0]

# 对标签坐标进行相应的变换
# 假设标签中包含矩形框的坐标（左上角和右下角）
# 这里只是示例，实际应用中可能会根据标签的具体格式进行相应的处理
# 这里假设标签是一个包含矩形框坐标的列表，每个矩形框由左上角和右下角坐标组成
# 坐标的变换公式为：scaled_x = x * x_scale, scaled_y = y * y_scale
# 这里使用了列表推导式来简化代码

scaled_boxes = [(int(box[0] * x_scale), int(box[1] * y_scale), int(box[2] * x_scale), int(box[3] * y_scale))
                for box in label_boxes]

# 显示随机缩放后的图像和标签
cv2.imshow('Scaled Image', scaled_image)
cv2.imshow('Scaled Label', scaled_label)
cv2.waitKey(0)
cv2.destroyAllWindows()
