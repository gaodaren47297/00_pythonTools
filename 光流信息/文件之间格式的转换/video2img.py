# python
import cv2
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def has_chinese_char(path):
    for char in path:
        if '\u4e00' <= char <= '\u9fff':
            return True
    return False

def to_short_path(path):
    """
    在 Windows 上把长/含有中文的路径转换为短路径（8.3），
    可提高 OpenCV 打开含中文路径文件的成功率。
    在非 Windows 平台直接返回原路径。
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
                # 无法获取短路径，返回原始路径
                return path
            if needed > buffer_size:
                buffer_size = needed
                continue
            return output_buf.value
    except Exception:
        return path

def write_image_unicode(path, frame, params=None):
    """
    使用 cv2.imencode 将图像编码为字节，然后用 Python 文件写入，
    避免 cv2.imwrite 在中文路径上可能失败的问题。
    """
    ext = os.path.splitext(path)[1]
    if not ext:
        ext = '.jpg'
    if params is None:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    ok, enc = cv2.imencode(ext, frame, params)
    if not ok:
        # 回退：尝试直接 imwrite（如果能处理）
        return cv2.imwrite(path, frame)
    try:
        with open(path, 'wb') as f:
            f.write(enc.tobytes())
        return True
    except Exception as e:
        # 如果仍然失败，尝试使用 cv2.imwrite 作为最后手段
        print(f"Warning: Failed to write image using unicode method, trying imwrite: {e}")
        return cv2.imwrite(path, frame)

def process_single_video(file, path, savedir, stride, prefix, suffix):
    # 对传入的 path 使用短路径（Windows），以提升兼容性
    cap_path = to_short_path(path)
    cap = cv2.VideoCapture(cap_path)
    if not cap.isOpened():
        # 如果短路径也失败，尝试使用原始 path 再次打开
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

    num = 1
    imgdir = os.path.join(savedir, file.split('.')[0])
    os.makedirs(imgdir, exist_ok=True)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    framecount = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if framecount % stride == 0:
            imgname = prefix + os.path.basename(file).split('.')[0] +'_'+str(num).zfill(5) + suffix + '.jpg'
            imgpath = os.path.join(imgdir, imgname)
            # 使用支持中文路径的保存方式
            try:
                write_image_unicode(imgpath, frame)
            except Exception as e:
                print(f"Warning: Failed to save image {imgpath}: {e}")
                # 尝试使用备用方法保存
                try:
                    cv2.imwrite(imgpath, frame)
                except Exception as e2:
                    print(f"Error: Both methods failed to save image {imgpath}: {e2}")
            num += 1
        framecount += 1

    cap.release()
    return file

def video2img(dir, savedir, stride=1, prefix=None, suffix=None, max_workers=4):
    VID_FORMATS = ('asf', 'avi', 'gif', 'm4v', 'mkv', 'mov', 'mp4', 'mpeg', 'mpg', 'ts', 'wmv', 'webm')
    prefix = '' if prefix is None else str(prefix)
    suffix = '' if suffix is None else str(suffix)

    # 处理输入路径，确保能正确处理中文路径
    if os.path.isdir(dir):
        try:
            files = [i for i in os.listdir(dir) if i.lower().endswith(VID_FORMATS)]
        except Exception as e:
            print(f"Error listing directory {dir}: {e}")
            return
    else:
        if dir.lower().strip().endswith(VID_FORMATS):
            files = [os.path.basename(dir)]
            dir = os.path.dirname(dir)
        else:
            files = []

    paths = [os.path.join(dir, file) for file in files]

    # 使用线程池进行多线程处理
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {executor.submit(process_single_video, file, path, savedir, stride, prefix, suffix): file for
                   file, path in zip(files, paths)}

        # 使用tqdm显示文件处理层级的进度
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing Videos"):
            file = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error processing {file}: {e}")

def main():
    videodir = r"F:\2472\第二次实射采集\data_test\35mm"
    videodir = r"F:\2472\第二次实射采集\output\result__127mm_400m_first_long_2026-04-16 17-16-51_20260514_094404.mp4"
    videodir = r"F:\project_avoid\testCamera_30fps.avi"
    # 设置保存目录为视频所在目录，或者指定其他目录
    savedir = os.path.dirname(videodir) if os.path.isfile(videodir) else videodir
    # max_workers 可以根据你的CPU核心数或磁盘IO性能进行调整
    video2img(videodir, savedir, stride=100, max_workers=6)

if __name__ == '__main__':
    main()
