import torch
import torchvision.transforms as T
from torch.autograd import Variable
import cv2
import numpy as np
from networks import FlowNetS  # FlowNetS 是 FlowNet 的一个变种

# 加载预训练模型
model = FlowNetS()
model.load_state_dict(torch.load('flownetS_weights.pth'))
model.eval()

# 读取视频帧
cap = cv2.VideoCapture('video.mp4')

# 读取两帧图像
ret, frame1 = cap.read()
ret, frame2 = cap.read()

# 转换为 RGB
frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)

# 将图像转换为 tensor
transform = T.ToTensor()
img1 = transform(frame1).unsqueeze(0).float()
img2 = transform(frame2).unsqueeze(0).float()

# 将图像转为变量并传入模型
img1 = Variable(img1)
img2 = Variable(img2)

# 将模型输入到 GPU（如果可用）
if torch.cuda.is_available():
    img1 = img1.cuda()
    img2 = img2.cuda()
    model.cuda()

# 获取光流预测
with torch.no_grad():
    flow = model(img1, img2)

# 处理并显示光流
flow = flow.squeeze().cpu().numpy()
flow_image = np.concatenate([flow[0], flow[1]], axis=-1)  # 合并光流的水平和垂直分量
cv2.imshow('Optical Flow', flow_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

cap.release()
