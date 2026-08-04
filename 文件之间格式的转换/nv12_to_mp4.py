import numpy as np
import cv2

width = 640
height = 480
fps = 30

# 打开 NV12 文件
source_file =fr"D:\video\20250325_163447.nv12"
with open(source_file, "rb") as f:
    raw = f.read()

frame_size = int(width * height * 3 / 2)
num_frames = len(raw) // frame_size

# 视频写入
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # 或 'X264' 如果有 x264
out_path = source_file.replace(".nv12", ".mp4")
out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

for i in range(num_frames):
    frame_raw = raw[i * frame_size:(i + 1) * frame_size]
    y = np.frombuffer(frame_raw[:width * height], dtype=np.uint8).reshape((height, width))
    uv = np.frombuffer(frame_raw[width * height:], dtype=np.uint8).reshape((height // 2, width))

    # NV12 -> BGR
    nv12_frame = np.vstack((y, uv))
    bgr = cv2.cvtColor(nv12_frame, cv2.COLOR_YUV2BGR_NV12)

    out.write(bgr)

out.release()
