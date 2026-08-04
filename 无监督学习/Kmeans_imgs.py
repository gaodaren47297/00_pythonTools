import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from skimage.io import imread

# 加载图像并转换为灰度
img_path=fr'C:\Users\13777\Desktop\temp\d500e2b318f28bb94c5bd7893fa844dc.jpg'
image = imread(img_path)[:, :, 0]
gray_image = np.dot(image[..., :3], [0.299, 0.587, 0.114])
# 将图像转换为特征向量
pixels = gray_image.reshape((-1, 1))
# 使用K-means聚类
kmeans = KMeans(n_clusters=3, random_state=0).fit(pixels)
segmented = kmeans.labels_.reshape(gray_image.shape)
# 显示结果
plt.imshow(segmented, cmap='viridis')
plt.show()
