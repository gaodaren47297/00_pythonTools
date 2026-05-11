import cv2
from PIL import Image


new_width=640
new_height=640

# OpenCV方法 - 推荐使用LANCZOS4或CUBIC插值
img_cv = cv2.imread('input.jpg')
resized_cv = cv2.resize(img_cv, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

# PIL/Pillow方法 - 推荐使用LANCZOS
img_pil = Image.open('input.jpg')
resized_pil = img_pil.resize((new_width, new_height), Image.LANCZOS)