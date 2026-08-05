import cv2
import numpy as np

# 读取视频文件
cap = cv2.VideoCapture(r'E:\02 datasets\31011500991320005870_history_1730484454_1730484515.mp4')

# 读取第一帧图像
ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 当前帧转换为灰度图
    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 计算光流（Farnebäck方法）
    '''
    calcOpticalFlowPyrLK（）提取稀疏光流函数
    参数：
    calcOpticalFlowFarneback() 提取稠密光流函数
    '''
    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    # 可视化光流（显示光流的方向）
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros_like(frame)
    hsv[..., 1] = 255
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    # 转换为BGR显示
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.imshow('Optical Flow', bgr)

    # 更新上一帧
    prev_gray = curr_gray

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
