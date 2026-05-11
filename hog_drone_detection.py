"""
使用 HOG 特征检测无人机
包含训练检测器和实际检测两个部分
"""

import cv2
import numpy as np
from skimage.feature import hog
from sklearn import svm
from sklearn.model_selection import train_test_split
import os
import glob


class DroneHOGDetector:
    """基于 HOG 特征的无人机检测器"""
    
    def __init__(self, cell_size=(8, 8), cells_per_block=(2, 2), 
                 orientations=9, visualize=False):
        """
        初始化 HOG 检测器
        
        Args:
            cell_size: 细胞单元大小 (像素)
            cells_per_block: 块中细胞单元数量
            orientations: 梯度方向 bin 的数量
            visualize: 是否可视化 HOG 特征
        """
        self.cell_size = cell_size
        self.cells_per_block = cells_per_block
        self.orientations = orientations
        self.visualize = visualize
        self.classifier = None
        self.hog_features = None
        
    def extract_hog_features(self, image, resize_size=(64, 64)):
        """
        提取图像的 HOG 特征
        
        Args:
            image: 输入图像 (numpy array)
            resize_size: 调整后的尺寸
            
        Returns:
            features: HOG 特征向量
            hog_image: HOG 可视化图像 (如果 visualize=True)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 调整图像大小到固定尺寸
        resized = cv2.resize(gray, resize_size)
        
        # 应用 Gamma 校正，减少光照影响
        gamma = 1.0 / 1.5
        invGamma = 1.0 / gamma
        resized = np.array([((v / 255.0) ** (1.0 / invGamma) * 255)
                            for v in resized.flatten()], dtype=np.uint8)
        resized = resized.reshape(resized.shape)
        
        # 提取 HOG 特征
        features, hog_image = hog(resized, 
                                  orientations=self.orientations,
                                  pixels_per_cell=self.cell_size,
                                  cells_per_block=self.cells_per_block,
                                  visualize=self.visualize,
                                  feature_vector=True,
                                  transform_sqrt=True)  # block 归一化
        
        if self.visualize:
            return features, hog_image
        return features
    
    def prepare_training_data(self, positive_dir, negative_dir, img_size=(64, 64)):
        """
        准备训练数据
        
        Args:
            positive_dir: 正样本（无人机）文件夹路径
            negative_dir: 负样本（背景）文件夹路径
            img_size: 图像尺寸
            
        Returns:
            X: 特征矩阵
            y: 标签向量
        """
        print("正在加载正样本...")
        positive_images = self.load_images_from_directory(positive_dir, img_size)
        print(f"加载了 {len(positive_images)} 张正样本图像")
        
        print("正在加载负样本...")
        negative_images = self.load_images_from_directory(negative_dir, img_size)
        print(f"加载了 {len(negative_images)} 张负样本图像")
        
        # 提取正样本的 HOG 特征
        print("提取正样本 HOG 特征...")
        positive_features = []
        for img in positive_images:
            try:
                features = self.extract_hog_features(img, resize_size=img_size)
                positive_features.append(features)
            except Exception as e:
                print(f"警告：跳过一张图像 - {str(e)}")
        
        # 提取负样本的 HOG 特征
        print("提取负样本 HOG 特征...")
        negative_features = []
        for img in negative_images:
            try:
                features = self.extract_hog_features(img, resize_size=img_size)
                negative_features.append(features)
            except Exception as e:
                print(f"警告：跳过一张图像 - {str(e)}")
        
        # 合并数据和标签
        X = np.vstack((positive_features, negative_features))
        y = np.hstack((np.ones(len(positive_features)), 
                       np.zeros(len(negative_features))))
        
        return X, y
    
    def load_images_from_directory(self, directory, size=(64, 64)):
        """从文件夹加载图像"""
        images = []
        image_paths = glob.glob(os.path.join(directory, '*.jpg')) + \
                     glob.glob(os.path.join(directory, '*.png')) + \
                     glob.glob(os.path.join(directory, '*.jpeg'))
        
        for path in image_paths:
            try:
                img = cv2.imread(path)
                if img is not None:
                    img_resized = cv2.resize(img, size)
                    images.append(img_resized)
            except Exception as e:
                print(f"无法加载图像 {path}: {e}")
        
        return images
    
    def train(self, X, y, kernel='linear', C=1.0, class_weight='balanced'):
        """
        训练 SVM 分类器
        
        Args:
            X: 特征矩阵
            y: 标签向量
            kernel: SVM 核函数类型
            C: 正则化参数
            class_weight: 类别权重
        """
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集大小：{len(X_train)}, 测试集大小：{len(X_test)}")
        
        # 创建并训练 SVM 分类器
        print("正在训练 SVM 分类器...")
        self.classifier = svm.SVC(kernel=kernel, C=C, 
                                  class_weight=class_weight,
                                  probability=True)
        self.classifier.fit(X_train, y_train)
        
        # 评估模型
        train_accuracy = self.classifier.score(X_train, y_train)
        test_accuracy = self.classifier.score(X_test, y_test)
        
        print(f"训练集准确率：{train_accuracy:.4f}")
        print(f"测试集准确率：{test_accuracy:.4f}")
        
        return self.classifier
    
    def save_model(self, model_path='drone_hog_svm.pkl'):
        """保存训练好的模型"""
        import pickle
        with open(model_path, 'wb') as f:
            pickle.dump(self.classifier, f)
        print(f"模型已保存到：{model_path}")
    
    def load_model(self, model_path='drone_hog_svm.pkl'):
        """加载训练好的模型"""
        import pickle
        with open(model_path, 'rb') as f:
            self.classifier = pickle.load(f)
        print(f"模型已从 {model_path} 加载")
    
    def detect_multi_scale(self, image, scale_factor=1.1, min_neighbors=2,
                           win_size=(64, 64), stride=(8, 8), min_size=(30, 30)):
        """
        多尺度滑动窗口检测
        
        Args:
            image: 输入图像
            scale_factor: 图像金字塔缩放因子
            min_neighbors: 最小邻居数（过滤阈值）
            win_size: 检测窗口大小
            stride: 滑动步长
            min_size: 最小检测目标尺寸
            
        Returns:
            detections: 检测结果列表 [(x, y, w, h, confidence), ...]
        """
        if self.classifier is None:
            raise ValueError("请先训练或加载模型")
        
        detections = []
        height, width = image.shape[:2]
        win_w, win_h = win_size
        
        # 构建图像金字塔
        scale = 1.0
        while True:
            # 计算当前尺度的图像大小
            new_width = int(width / scale)
            new_height = int(height / scale)
            
            if new_width < win_w or new_height < win_h:
                break
            
            # 缩放图像
            scaled_img = cv2.resize(image, (new_width, new_height))
            
            # 滑动窗口检测
            for y in range(0, new_height - win_h + 1, stride[1]):
                for x in range(0, new_width - win_w + 1, stride[0]):
                    # 提取窗口图像
                    window = scaled_img[y:y+win_h, x:x+win_w]
                    
                    # 提取 HOG 特征
                    features = self.extract_hog_features(window, resize_size=win_size)
                    
                    # 预测
                    pred = self.classifier.predict([features])[0]
                    prob = self.classifier.predict_proba([features])[0][1]
                    
                    if pred == 1:  # 检测到无人机
                        # 映射回原图坐标
                        orig_x = int(x * scale)
                        orig_y = int(y * scale)
                        orig_w = int(win_w * scale)
                        orig_h = int(win_h * scale)
                        
                        detections.append((orig_x, orig_y, orig_w, orig_h, prob))
            
            scale *= scale_factor
        
        # 非极大值抑制 (NMS) 去除重叠框
        if len(detections) > 0:
            detections = self.non_max_suppression(detections, overlap_thresh=0.4)
        
        return detections
    
    def non_max_suppression(self, boxes, overlap_thresh=0.4):
        """
        非极大值抑制
        
        Args:
            boxes: 检测框列表 [(x, y, w, h, conf), ...]
            overlap_thresh: 重叠阈值
            
        Returns:
            selected_boxes: NMS 后的检测框
        """
        if len(boxes) == 0:
            return []
        
        boxes = np.array(boxes)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        scores = boxes[:, 4]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            inter_w = np.maximum(0, xx2 - xx1)
            inter_h = np.maximum(0, yy2 - yy1)
            inter_area = inter_w * inter_h
            
            ovr = inter_area / (areas[i] + areas[order[1:]] - inter_area)
            
            inds = np.where(ovr <= overlap_thresh)[0]
            order = order[inds + 1]
        
        return [boxes[i] for i in keep]


def train_drone_detector():
    """训练无人机检测器示例"""
    # 创建检测器实例
    detector = DroneHOGDetector(
        cell_size=(8, 8),
        cells_per_block=(2, 2),
        orientations=9,
        visualize=False
    )
    
    # 准备训练数据
    # 请替换为您的实际数据路径
    positive_dir = './data/drones'  # 无人机图像文件夹
    negative_dir = './data/background'  # 背景图像文件夹
    
    if not os.path.exists(positive_dir) or not os.path.exists(negative_dir):
        print("错误：请创建训练数据文件夹并放入图像")
        print(f"正样本路径：{positive_dir}")
        print(f"负样本路径：{negative_dir}")
        return None
    
    X, y = detector.prepare_training_data(positive_dir, negative_dir)
    
    # 训练模型
    detector.train(X, y, kernel='linear', C=1.0)
    
    # 保存模型
    detector.save_model('drone_detector.pkl')
    
    return detector


def detect_drone_in_image(image_path, model_path='drone_detector.pkl'):
    """
    在图像中检测无人机
    
    Args:
        image_path: 输入图像路径
        model_path: 模型文件路径
    """
    # 创建检测器并加载模型
    detector = DroneHOGDetector()
    detector.load_model(model_path)
    
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像：{image_path}")
        return
    
    # 执行检测
    print("正在检测无人机...")
    detections = detector.detect_multi_scale(
        image,
        scale_factor=1.1,
        min_neighbors=2,
        win_size=(64, 64),
        stride=(16, 16)
    )
    
    # 绘制检测结果
    result = image.copy()
    for (x, y, w, h, conf) in detections:
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f'Drone: {conf:.2f}'
        cv2.putText(result, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        print(f"检测到无人机：位置 ({x}, {y}), 尺寸 {w}x{h}, 置信度 {conf:.2f}")
    
    # 显示结果
    cv2.imshow('Drone Detection Result', result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # 保存结果
    output_path = 'drone_detection_result.jpg'
    cv2.imwrite(output_path, result)
    print(f"检测结果已保存到：{output_path}")


def detect_drone_in_video(video_path, model_path='drone_detector.pkl', 
                         output_path='drone_detection_output.avi'):
    """
    在视频中检测无人机
    
    Args:
        video_path: 输入视频路径
        model_path: 模型文件路径
        output_path: 输出视频路径
    """
    # 创建检测器并加载模型
    detector = DroneHOGDetector()
    detector.load_model(model_path)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        return
    
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    print("开始处理视频...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        if frame_count % 10 == 0:  # 每 10 帧打印一次进度
            print(f"已处理 {frame_count} 帧")
        
        # 每隔几帧检测一次（提高性能）
        if frame_count % 3 == 0:
            detections = detector.detect_multi_scale(
                frame,
                scale_factor=1.15,
                min_neighbors=2,
                win_size=(64, 64),
                stride=(16, 16)
            )
        else:
            detections = []
        
        # 绘制检测结果
        result = frame.copy()
        for (x, y, w, h, conf) in detections:
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f'Drone: {conf:.2f}'
            cv2.putText(result, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 写入输出视频
        out.write(result)
        
        # 实时显示（可选）
        # cv2.imshow('Drone Detection', result)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"视频处理完成，结果保存到：{output_path}")


if __name__ == '__main__':
    # 示例 1: 训练检测器
    # detector = train_drone_detector()
    
    # 示例 2: 检测单张图像
    # detect_drone_in_image('test_drone_image.jpg')
    
    # 示例 3: 检测视频
    # detect_drone_in_video('drone_video.mp4')
    
    print("请选择要执行的操作:")
    print("1. 训练无人机检测器")
    print("2. 检测图像中的无人机")
    print("3. 检测视频中的无人机")
    
    choice = input("请输入选项 (1/2/3): ")
    
    if choice == '1':
        train_drone_detector()
    elif choice == '2':
        img_path = input("请输入图像路径：")
        detect_drone_in_image(img_path)
    elif choice == '3':
        vid_path = input("请输入视频路径：")
        detect_drone_in_video(vid_path)
    else:
        print("无效的选项")
