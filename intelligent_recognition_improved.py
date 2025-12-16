import os
import zipfile
import numpy as np
from PIL import Image, ImageStat, ImageFilter
import pickle
import hashlib
import json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class ImprovedHerbRecognizer:
    """改进版中草药识别系统 - 使用更好的特征和分类算法"""

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=20)  # 降维
        self.classes = []
        self.feature_cache = {}
        self.class_prototypes = {}

    def extract_enhanced_color_features(self, image_path):
        """提取增强的颜色特征"""
        try:
            img = Image.open(image_path).convert('RGB')
            img_array = np.array(img)

            # 转换为不同色彩空间
            img_hsv = img.convert('HSV')
            img_lab = img.convert('LAB')

            features = []

            # RGB特征
            for channel in range(3):
                channel_data = img_array[:, :, channel].flatten()
                features.extend([
                    float(np.mean(channel_data)),
                    float(np.std(channel_data)),
                    float(np.median(channel_data)),
                    float(np.percentile(channel_data, 25)),
                    float(np.percentile(channel_data, 75))
                ])

            # HSV特征
            hsv_array = np.array(img_hsv)
            for channel in range(3):
                channel_data = hsv_array[:, :, channel].flatten()
                features.extend([
                    float(np.mean(channel_data)),
                    float(np.std(channel_data))
                ])

            # LAB特征（更好的感知色彩空间）
            lab_array = np.array(img_lab)
            for channel in range(3):
                channel_data = lab_array[:, :, channel].flatten()
                features.extend([
                    float(np.mean(channel_data)),
                    float(np.std(channel_data))
                ])

            # 颜色直方图特征
            hist_r = np.histogram(img_array[:, :, 0], bins=32, range=(0, 256))[0]
            hist_g = np.histogram(img_array[:, :, 1], bins=32, range=(0, 256))[0]
            hist_b = np.histogram(img_array[:, :, 2], bins=32, range=(0, 256))[0]

            # 归一化直方图
            hist_r = hist_r / (np.sum(hist_r) + 1e-8)
            hist_g = hist_g / (np.sum(hist_g) + 1e-8)
            hist_b = hist_b / (np.sum(hist_b) + 1e-8)

            features.extend(hist_r[:10])  # 只取前10个bin
            features.extend(hist_g[:10])
            features.extend(hist_b[:10])

            return np.array(features)

        except Exception as e:
            print(f"增强颜色特征提取失败 {image_path}: {e}")
            return np.zeros(65)

    def extract_enhanced_texture_features(self, image_path):
        """提取增强的纹理特征"""
        try:
            img = Image.open(image_path).convert('L')  # 灰度图
            img_array = np.array(img)

            features = []

            # 基础统计特征
            flat_pixels = img_array.flatten()
            features.extend([
                float(np.mean(flat_pixels)),
                float(np.std(flat_pixels)),
                float(np.min(flat_pixels)),
                float(np.max(flat_pixels)),
                float(np.median(flat_pixels))
            ])

            # 梯度特征（边缘强度）
            grad_x = np.abs(np.diff(img_array, axis=1))
            grad_y = np.abs(np.diff(img_array, axis=0))

            features.extend([
                float(np.mean(grad_x)),
                float(np.std(grad_x)),
                float(np.mean(grad_y)),
                float(np.std(grad_y)),
                float(np.mean(np.sqrt(grad_x**2 + grad_y**2)))
            ])

            # 局部二值模式特征（简化版）
            def calculate_lbp_simple(img, radius=1):
                height, width = img.shape
                lbp = np.zeros_like(img)

                for i in range(radius, height - radius):
                    for j in range(radius, width - radius):
                        center = img[i, j]
                        code = 0
                        for k in range(8):
                            angle = k * np.pi / 4
                            x = i + int(radius * np.cos(angle))
                            y = j + int(radius * np.sin(angle))
                            if img[x, y] >= center:
                                code |= (1 << k)
                        lbp[i, j] = code

                return lbp

            lbp = calculate_lbp_simple(img_array)
            lbp_hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
            lbp_hist = lbp_hist / (np.sum(lbp_hist) + 1e-8)

            # LBP统计特征
            features.extend([
                float(np.mean(lbp_hist)),
                float(np.std(lbp_hist)),
                float(np.max(lbp_hist)),
                float(np.sum(lbp_hist[:50]))  # 低频模式
            ])

            return np.array(features)

        except Exception as e:
            print(f"增强纹理特征提取失败 {image_path}: {e}")
            return np.zeros(20)

    def extract_shape_features(self, image_path):
        """提取形状特征"""
        try:
            img = Image.open(image_path).convert('L')
            img_array = np.array(img)

            # 二值化
            threshold = np.mean(img_array) + np.std(img_array) * 0.5
            binary = img_array > threshold

            features = []

            # 几何特征
            height, width = binary.shape
            features.append(float(height))
            features.append(float(width))
            features.append(float(width / height))  # 长宽比

            # 区域特征
            total_pixels = height * width
            object_pixels = np.sum(binary)
            background_pixels = total_pixels - object_pixels

            features.append(float(object_pixels / total_pixels))  # 填充率

            # 重心位置
            y_coords, x_coords = np.where(binary)
            if len(x_coords) > 0:
                centroid_y = np.mean(y_coords) / height
                centroid_x = np.mean(x_coords) / width
                features.append(centroid_y)
                features.append(centroid_x)
            else:
                features.extend([0.5, 0.5])

            # 轮廓复杂度（简化版）
            from scipy import ndimage
            if np.any(binary):
                edges = ndimage.sobel(binary.astype(float))
                edge_pixels = np.sum(np.abs(edges) > 0.1)
                perimeter = edge_pixels
                area = object_pixels

                if area > 0:
                    complexity = perimeter / (2 * np.sqrt(np.pi * area))
                    features.append(complexity)
                else:
                    features.append(0.0)
            else:
                features.append(0.0)

            return np.array(features)

        except Exception as e:
            print(f"形状特征提取失败 {image_path}: {e}")
            return np.zeros(8)

    def extract_features(self, image_path):
        """提取所有特征"""
        # 使用文件路径和修改时间作为缓存键
        try:
            file_stat = os.stat(image_path)
            cache_key = f"{image_path}_{file_stat.st_mtime}"
        except:
            cache_key = image_path

        if cache_key in self.feature_cache:
            return self.feature_cache[cache_key]

        try:
            # 提取各类特征
            color_features = self.extract_enhanced_color_features(image_path)
            texture_features = self.extract_enhanced_texture_features(image_path)
            shape_features = self.extract_shape_features(image_path)

            # 合并所有特征
            all_features = np.concatenate([
                color_features,
                texture_features,
                shape_features
            ])

            # 确保特征向量长度正确
            if len(all_features) != 93:  # 65 + 20 + 8 = 93
                print(f"Warning: 特征向量长度不正确，期望93，实际{len(all_features)}")

            # 缓存特征
            self.feature_cache[cache_key] = all_features

            return all_features

        except Exception as e:
            print(f"特征提取失败 {image_path}: {e}")
            return np.zeros(93)  # 返回标准长度的零特征向量

    def cosine_similarity(self, features1, features2):
        """计算余弦相似度"""
        try:
            norm1 = np.linalg.norm(features1)
            norm2 = np.linalg.norm(features2)

            if norm1 == 0 or norm2 == 0:
                return 0.0

            return float(np.dot(features1, features2) / (norm1 * norm2))
        except:
            return 0.0

    def improved_distance(self, features1, features2, alpha=0.7):
        """改进的距离度量：结合欧几里得距离和余弦相似度"""
        # 欧几里得距离
        euclidean_dist = np.linalg.norm(features1 - features2)

        # 余弦相似度（转换为距离）
        cosine_sim = self.cosine_similarity(features1, features2)
        cosine_dist = 1.0 - cosine_sim

        # 加权组合
        combined_dist = alpha * euclidean_dist + (1 - alpha) * cosine_dist * 1000

        return float(combined_dist)

    def load_dataset(self, data_path):
        """加载数据集并训练模型"""
        print("正在加载改进版数据集...")

        # 优先使用完整数据集
        if os.path.exists("Complete Herbal Dataset"):
            data_path = "Complete Herbal Dataset"
        elif not os.path.exists(data_path):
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
        all_features = []
        all_labels = []

        for i, class_name in enumerate(self.classes):
            class_path = os.path.join(data_path, class_name)
            image_files = [f for f in os.listdir(class_path)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

            print(f"处理类别 {class_name}: {len(image_files)} 张图片")

            class_feature_list = []
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                try:
                    features = self.extract_features(img_path)
                    if not np.all(features == 0):  # 确保不是零特征
                        all_features.append(features)
                        all_labels.append(i)
                        class_feature_list.append(features)
                except Exception as e:
                    print(f"处理图片失败 {img_path}: {e}")

            # 为每个类别计算原型（质心）
            if class_feature_list:
                class_features = np.array(class_feature_list)
                self.class_prototypes[class_name] = np.mean(class_features, axis=0)
            else:
                # 创建随机特征作为占位符
                self.class_prototypes[class_name] = np.random.randn(93) * 0.1

        if len(all_features) < 2:
            print("错误：有效特征数量不足")
            return False

        # 标准化特征
        all_features_array = np.array(all_features)
        self.scaler.fit(all_features_array)

        # 降维
        scaled_features = self.scaler.transform(all_features_array)
        if len(all_features) > 20:  # 只有当样本足够时才使用PCA
            self.pca.fit(scaled_features)
        else:
            self.pca = PCA(n_components=min(20, len(all_features) - 1))
            self.pca.fit(scaled_features)

        # 转换原型特征
        for class_name in self.class_prototypes:
            prototype = self.class_prototypes[class_name].reshape(1, -1)
            scaled_prototype = self.scaler.transform(prototype)
            if hasattr(self.pca, 'components_'):
                self.class_prototypes[class_name] = self.pca.transform(scaled_prototype)[0]
            else:
                self.class_prototypes[class_name] = scaled_prototype[0]

        print("改进版识别模型训练完成！")
        return True

    def predict(self, image_path):
        """预测图片类别"""
        if not hasattr(self, 'class_prototypes') or not self.class_prototypes:
            return None, 0.0

        try:
            # 提取特征
            features = self.extract_features(image_path)

            # 标准化和降维
            features = features.reshape(1, -1)
            scaled_features = self.scaler.transform(features)
            if hasattr(self.pca, 'components_'):
                features = self.pca.transform(scaled_features)[0]
            else:
                features = scaled_features[0]

            # 计算与每个类别原型的相似度
            similarities = []
            for class_name, prototype in self.class_prototypes.items():
                similarity = self.cosine_similarity(features, prototype)
                similarities.append((class_name, similarity))

            # 按相似度排序
            similarities.sort(key=lambda x: x[1], reverse=True)

            if similarities[0][1] > 0.1:  # 设置一个最低相似度阈值
                predicted_class = similarities[0][0]
                confidence = min(0.95, similarities[0][1] * 1.5)  # 放大置信度
                return predicted_class, confidence
            else:
                return None, 0.0

        except Exception as e:
            print(f"预测失败: {e}")
            return None, 0.0

    def get_all_probabilities(self, image_path):
        """获取所有类别的概率"""
        if not hasattr(self, 'class_prototypes') or not self.class_prototypes:
            return []

        try:
            features = self.extract_features(image_path)
            features = features.reshape(1, -1)
            scaled_features = self.scaler.transform(features)
            if hasattr(self.pca, 'components_'):
                features = self.pca.transform(scaled_features)[0]
            else:
                features = scaled_features[0]

            # 计算相似度
            similarities = []
            for class_name, prototype in self.class_prototypes.items():
                similarity = self.cosine_similarity(features, prototype)
                similarities.append((class_name, similarity))

            # 转换为概率
            total_similarity = sum(max(0, sim) for _, sim in similarities)

            if total_similarity > 0:
                probabilities = []
                for class_name, similarity in similarities:
                    prob = max(0, similarity) / total_similarity
                    probabilities.append((class_name, float(prob)))

                # 归一化确保总和为1
                total_prob = sum(prob for _, prob in probabilities)
                if total_prob > 0:
                    probabilities = [(name, prob/total_prob) for name, prob in probabilities]

                return sorted(probabilities, key=lambda x: x[1], reverse=True)
            else:
                # 如果所有相似度都很低，返回均匀分布
                uniform_prob = 1.0 / len(self.classes)
                return [(class_name, uniform_prob) for class_name in self.classes]

        except Exception as e:
            print(f"获取概率失败: {e}")
            return []

    def save_model(self, model_path="intelligent_improved_model.pkl"):
        """保存模型"""
        model_data = {
            'class_prototypes': getattr(self, 'class_prototypes', {}),
            'classes': self.classes,
            'scaler': self.scaler,
            'pca': self.pca
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"改进版模型已保存到 {model_path}")

    def load_model(self, model_path="intelligent_improved_model.pkl"):
        """加载模型"""
        if not os.path.exists(model_path):
            return False

        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)

            self.class_prototypes = model_data['class_prototypes']
            self.classes = model_data['classes']
            self.scaler = model_data['scaler']
            self.pca = model_data['pca']

            print(f"改进版智能识别模型已从 {model_path} 加载")
            return True

        except Exception as e:
            print(f"改进版模型加载失败: {e}")
            return False

# 创建改进版识别器实例
improved_recognizer = ImprovedHerbRecognizer()