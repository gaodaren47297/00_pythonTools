# python
import cv2
import numpy as np
import os

# -----------------------------
# 参数配置（可以调优）
# -----------------------------
MIN_AREA = 1
MAX_AREA = 10
THRESH = 25
TRACK_DIST = 15
MIN_TRACK_LEN = 3

# -----------------------------
# Windows 短路径辅助（支持中文路径兼容）
# -----------------------------
def to_short_path(path):
    """
    在 Windows 上尝试将路径转换为短路径（8.3），以提高 OpenCV 打开含中文路径文件的成功率。
    非 Windows 平台或转换失败时返回原始路径。
    """
    if os.name != 'nt':
        return path
    try:
        import ctypes
        GetShortPathNameW = ctypes.windll.kernel32.GetShortPathNameW
        GetShortPathNameW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        GetShortPathNameW.restype = ctypes.c_uint
        buffer_size = 260
        while True:
            output_buf = ctypes.create_unicode_buffer(buffer_size)
            needed = GetShortPathNameW(path, output_buf, buffer_size)
            if needed == 0:
                return path
            if needed > buffer_size:
                buffer_size = needed
                continue
            return output_buf.value
    except Exception:
        return path

# -----------------------------
# 工具函数
# -----------------------------
def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return gray


def three_frame_diff(f1, f2, f3):
    d1 = cv2.absdiff(f2, f1)
    d2 = cv2.absdiff(f3, f2)
    return cv2.bitwise_and(d1, d2)


def tophat_enhance(img):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)


def detect_candidates(diff_img):
    _, th = cv2.threshold(diff_img, THRESH, 255, cv2.THRESH_BINARY)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(th)

    points = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if MIN_AREA <= area <= MAX_AREA:
            cx, cy = centroids[i]
            points.append((int(cx), int(cy)))
    return points, th


# -----------------------------
# 简单多目标跟踪
# -----------------------------
class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, detections):
        new_tracks = []

        for det in detections:
            matched = False
            for track in self.tracks:
                last = track[-1]
                dist = np.linalg.norm(np.array(det) - np.array(last))

                if dist < TRACK_DIST:
                    track.append(det)
                    new_tracks.append(track)
                    matched = True
                    break

            if not matched:
                new_tracks.append([det])

        self.tracks = new_tracks

    def get_valid_tracks(self):
        return [t for t in self.tracks if len(t) >= MIN_TRACK_LEN]


# -----------------------------
# 主流程
# -----------------------------
def run(video_path):
    # 尝试使用短路径打开（提高 Windows 对中文路径的兼容性），失败则回退到原始路径
    cap_path = to_short_path(video_path)
    cap = cv2.VideoCapture(cap_path)
    if not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

    ret, f1 = cap.read()
    ret, f2 = cap.read()

    f1 = preprocess(f1)
    f2 = preprocess(f2)

    tracker = Tracker()

    while True:
        ret, f3 = cap.read()
        if not ret:
            break

        f3_gray = preprocess(f3)

        # 三帧差分
        diff = three_frame_diff(f1, f2, f3_gray)

        # Top-hat增强
        enhanced = tophat_enhance(diff)

        # 检测候选点
        points, binary = detect_candidates(enhanced)

        # 更新轨迹
        tracker.update(points)
        tracks = tracker.get_valid_tracks()

        # 可视化
        vis = cv2.cvtColor(f3_gray, cv2.COLOR_GRAY2BGR)

        # 画检测点
        for p in points:
            cv2.circle(vis, p, 2, (0, 255, 0), -1)

        # 画轨迹
        for t in tracks:
            for i in range(1, len(t)):
                cv2.line(vis, t[i-1], t[i], (0, 0, 255), 1)

        cv2.imshow("binary", binary)
        cv2.imshow("result", vis)

        key = cv2.waitKey(5)
        if key == 27:
            break

        f1, f2 = f2, f3_gray
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    path=fr'F:\ZLHW2026-04-16_17-16-51.mp4'
    run(path)
