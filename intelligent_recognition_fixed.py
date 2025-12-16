import os
import zipfile
import numpy as np
from PIL import Image, ImageStat
import pickle
import hashlib
import json

class SimpleHerbRecognizer:
    """基于PIL图像分析的简化版中草药识别系统"""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.classes = []
        self.feature_cache = {}

    def extract_color_features(self, image_path):
        """提取颜色特征（使用PIL）"""
        try:
            img = Image.open(image_path).convert('RGB')
            img_array = np.array(img)

            # 计算RGB各通道的统计特征
            r_channel = img_array[:, :, 0].flatten()
            g_channel = img_array[:, :, 1].flatten()
            b_channel = img_array[:, :, 2].flatten()

            features = []
            for channel in [r_channel, g_channel, b_channel]:
                features.extend([
                    float(np.mean(channel)),
                    float(np.std(channel)),
                    float(np.median(channel)),
                    float(np.percentile(channel, 25)),
                    float(np.percentile(channel, 75))
                ])

            # HSV转换后的特征
            img_hsv = img.convert('HSV')
            hsv_array = np.array(img_hsv)
            h_channel = hsv_array[:, :, 0].flatten()
            s_channel = hsv_array[:, :, 1].flatten()
            v_channel = hsv_array[:, :, 2].flatten()

            for channel in [h_channel, s_channel, v_channel]:
                features.extend([
                    float(np.mean(channel)),
                    float(np.std(channel))
                ])

            return np.array(features)

        except Exception as e:
            print(f"颜色特征提取失败 {image_path}: {e}")
            return np.zeros(16)

    def extract_texture_features(self, image_path):
        """提取基本纹理特征（使用PIL）"""
        try:
            img = Image.open(image_path).convert('L')  # 转为灰度图
            img_array = np.array(img)

            # 计算基本的纹理特征
            features = []

            # 1. 亮度分布特征
            flat_pixels = img_array.flatten()
            features.extend([
                float(np.mean(flat_pixels)),
                float(np.std(flat_pixels)),
                float(np.min(flat_pixels)),
                float(np.max(flat_pixels))
            ])

            # 2. 局部对比度（简化版）
            height, width = img_array.shape
            if height > 2 and width > 2:
                # 计算相邻像素的差异
                diff_h = np.abs(np.diff(img_array, axis=0))
                diff_v = np.abs(np.diff(img_array, axis=1))
                features.extend([
                    float(np.mean(np.abs(diff_h))),
                    float(np.mean(np.abs(diff_v)))
                ])
            else:
                features.extend([0.0, 0.0])

            # 3. 边缘像素比例
            edge_threshold = 30
            edge_pixels = np.sum(np.abs(flat_pixels - np.mean(flat_pixels)) > edge_threshold)
            edge_ratio = float(edge_pixels) / len(flat_pixels)
            features.append(edge_ratio)

            return np.array(features)

        except Exception as e:
            print(f"纹理特征提取失败 {image_path}: {e}")
            return np.zeros(7)

    def extract_shape_features(self, image_path):
        """提取基本形状特征"""
        try:
            img = Image.open(image_path).convert('L')
            img_array = np.array(img)

            # 二值化处理
            threshold = 128
            binary = (img_array < threshold).astype(np.uint8) * 255

            features = []

            # 1. 整体尺寸特征
            height, width = binary.shape
            features.extend([float(height), float(width)])

            # 2. 像素分布特征
            non_zero_ratio = float(np.sum(binary > 0)) / binary.size
            features.append(non_zero_ratio)

            # 3. 简单的"轮廓"特征（通过边缘像素估计）
            # 使用Sobel算子的简化版本
            if height > 2 and width > 2:
                # 水平边缘
                h_edges = np.abs(np.diff(binary, axis=1))
                # 垂直边缘
                v_edges = np.abs(np.diff(binary, axis=0))

                # 合并边缘强度
                total_edge_strength = float(np.mean(h_edges) + np.mean(v_edges))
                features.append(total_edge_strength)
            else:
                features.append(0.0)

            # 4. 对称性估计
            if width > 0:
                left_half = binary[:, :width//2]
                right_half = binary[:, width//2:] if width % 2 == 0 else binary[:, width//2+1:]

                if right_half.size > 0 and left_half.size > 0:
                    symmetry = float(1.0 - np.abs(np.mean(left_half) - np.mean(right_half)) / 255.0)
                else:
                    symmetry = 0.0
                features.append(symmetry)
            else:
                features.append(0.0)

            return np.array(features)

        except Exception as e:
            print(f"形状特征提取失败 {image_path}: {e}")
            return np.zeros(7)

    def extract_features(self, image_path):
        """提取所有特征"""
        # 使用文件路径作为缓存键
        file_hash = hashlib.md5(image_path.encode()).hexdigest()

        if file_hash in self.feature_cache:
            return self.feature_cache[file_hash]

        try:
            # 提取各类特征
            color_features = self.extract_color_features(image_path)
            texture_features = self.extract_texture_features(image_path)
            shape_features = self.extract_shape_features(image_path)

            # 合并所有特征
            all_features = np.concatenate([
                color_features,
                texture_features,
                shape_features
            ])

            # 缓存特征
            self.feature_cache[file_hash] = all_features

            return all_features

        except Exception as e:
            print(f"特征提取失败 {image_path}: {e}")
            return np.zeros(30)  # 返回零特征向量

    def euclidean_distance(self, features1, features2):
        """简化的距离计算"""
        diff = features1 - features2
        return float(np.sqrt(np.sum(diff * diff)))

    def load_dataset(self, data_path):
        """加载数据集并训练简单模型"""
        print("正在加载数据集...")

        # 尝试解压数据集
        if not os.path.exists(data_path):
            if os.path.exists("Chinese Medicine Infer.zip"):
                print("正在解压数据集...")
                with zipfile.ZipFile("Chinese Medicine Infer.zip", 'r') as zip_ref:
                    zip_ref.extractall(".")
                data_path = "Chinese Medicine Infer"
            else:
                print("数据集文件不存在")
                return False

        # 获取类别列表
        class_folders = [d for d in os.listdir(data_path)
                      if os.path.isdir(os.path.join(data_path, d)) and d != '.DS_Store']

        if not class_folders:
            print("未找到类别文件夹")
            return False

        self.classes = sorted(class_folders)
        print(f"发现类别: {self.classes}")

        # 提取每个类别的特征
        class_features = {}
        for class_name in self.classes:
            class_path = os.path.join(data_path, class_name)
            image_files = [f for f in os.listdir(class_path)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

            print(f"处理类别 {class_name}: {len(image_files)} 张图片")

            class_feature_list = []
            for img_file in image_files[:20]:  # 限制每个类别最多20张图片
                img_path = os.path.join(class_path, img_file)
                try:
                    features = self.extract_features(img_path)
                    if not np.all(features == 0):  # 确保不是零特征
                        class_feature_list.append(features)
                except Exception as e:
                    print(f"处理图片失败 {img_path}: {e}")

            if class_feature_list:
                # 计算该类别的平均特征作为"中心点"
                class_features[class_name] = np.mean(class_feature_list, axis=0)
            else:
                # 创建随机特征作为占位符
                class_features[class_name] = np.random.rand(30)

        self.class_centers = class_features
        print("简单识别模型训练完成！")
        return True

    def predict(self, image_path):
        """预测图片类别"""
        if not hasattr(self, 'class_centers') or not self.class_centers:
            return None, 0.0

        try:
            # 提取特征
            features = self.extract_features(image_path)

            # 计算与每个类别中心的距离
            distances = []
            for class_name, center in self.class_centers.items():
                distance = self.euclidean_distance(features, center)
                distances.append((class_name, distance))

            # 按距离排序，找到最近的类别
            distances.sort(key=lambda x: x[1])

            predicted_class = distances[0][0]
            min_distance = distances[0][1]

            # 将距离转换为置信度（距离越小置信度越高）
            confidence = max(0.5, min(0.95, 1.0 - min_distance / 1000.0))

            return predicted_class, confidence

        except Exception as e:
            print(f"预测失败: {e}")
            return None, 0.0

    def get_all_probabilities(self, image_path):
        """获取所有类别的概率"""
        if not hasattr(self, 'class_centers') or not self.class_centers:
            return []

        try:
            features = self.extract_features(image_path)
            distances = []

            for class_name, center in self.class_centers.items():
                distance = self.euclidean_distance(features, center)
                distances.append((class_name, distance))

            # 按距离排序
            distances.sort(key=lambda x: x[1])

            # 将距离转换为概率
            total_inverse_distance = sum(1.0 / (d + 1e-6) for _, d in distances)
            probabilities = []

            for class_name, distance in distances:
                prob = (1.0 / (distance + 1e-6)) / total_inverse_distance
                probabilities.append((class_name, float(prob)))

            return probabilities

        except Exception as e:
            print(f"获取概率失败: {e}")
            return []

    def save_model(self, model_path="intelligent_simple_model.pkl"):
        """保存模型"""
        model_data = {
            'class_centers': getattr(self, 'class_centers', {}),
            'classes': self.classes
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存到 {model_path}")

    def load_model(self, model_path="intelligent_simple_model.pkl"):
        """加载模型"""
        if not os.path.exists(model_path):
            return False

        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)

            self.class_centers = model_data['class_centers']
            self.classes = model_data['classes']

            print(f"智能识别模型已从 {model_path} 加载")
            return True

        except Exception as e:
            print(f"模型加载失败: {e}")
            return False

# 创建识别器实例
recognizer = SimpleHerbRecognizer()