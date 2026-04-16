"""
简化版真实数据集集成 - 无需class_mapping.json
"""

import os
import json
from PIL import Image
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

class SimpleRealDataset(Dataset):
    """简化版真实照片数据集 - 直接从labels.json工作"""

    def __init__(self, data_root='real_test_data', transform=None):
        self.data_root = data_root
        self.image_dir = os.path.join(data_root, 'images')

        # 加载labels.json
        labels_path = os.path.join(data_root, 'labels.json')
        with open(labels_path, 'r', encoding='utf-8') as f:
            self.labels_data = json.load(f)

        # 自动构建类别映射
        self.class_to_idx = {}
        self.idx_to_class = {}
        unique_classes = sorted(set([item['class_id'] for item in self.labels_data]))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        # 设置变换
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.labels_data)

    def __getitem__(self, idx):
        item = self.labels_data[idx]
        image_path = os.path.join(self.image_dir, item['image_path'])

        try:
            # 加载并处理图片
            image = Image.open(image_path).convert('RGB')

            # 高质量上采样
            image = image.resize((224, 224), Image.Resampling.LANCZOS)

            # 应用变换
            image_tensor = self.transform(image)

            return {
                'image': image_tensor,
                'class_id': item['class_id'],
                'class_name': item['class_name'],
                'image_path': item['image_path'],
                'class_idx': self.class_to_idx[item['class_id']]
            }
        except Exception as e:
            print(f"错误加载图片 {image_path}: {e}")
            return {
                'image': torch.zeros(3, 224, 224),
                'class_id': 'unknown',
                'class_name': '未知',
                'image_path': '',
                'class_idx': -1
            }

    def show_info(self):
        """显示数据集信息"""
        print("📊 数据集信息")
        print("=" * 60)
        print(f"总样本数: {len(self)}")
        print(f"类别数: {len(self.class_to_idx)}")

        # 统计每个类别的样本数
        class_counts = {}
        for item in self.labels_data:
            class_id = item['class_id']
            class_counts[class_id] = class_counts.get(class_id, 0) + 1

        print("\n📈 类别分布:")
        for class_id, count in list(class_counts.items())[:15]:  # 显示前15个
            class_name = next((item['class_name'] for item in self.labels_data 
                             if item['class_id'] == class_id), class_id)
            print(f"  {class_id}: {class_name[:40]}... - {count}张")

        if len(class_counts) > 15:
            print(f"  ... 和其他 {len(class_counts)-15} 个类别")

def quick_test_with_labels():
    """使用labels.json快速测试"""
    print("🧪 使用labels.json快速测试")
    print("=" * 60)

    # 检查文件
    if not os.path.exists('real_test_data/labels.json'):
        print("❌ 找不到 labels.json")
        return

    # 创建数据集
    dataset = SimpleRealDataset('real_test_data')
    dataset.show_info()

    # 显示样本
    if len(dataset) > 0:
        print(f"\n🎯 测试第一个样本...")
        sample = dataset[0]

        print(f"类别ID: {sample['class_id']}")
        print(f"类别名称: {sample['class_name']}")
        print(f"图片路径: {sample['image_path']}")
        print(f"图片形状: {sample['image'].shape}")

        # 显示图片
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        # 原始图片（反标准化）
        img_tensor = sample['image']
        img = img_tensor.numpy().transpose(1, 2, 0)
        img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
        img = img.clip(0, 1)

        axes[0].imshow(img)
        axes[0].set_title(f"{sample['class_id']}\n{sample['class_name']}")
        axes[0].axis('off')

        # 检查图片文件
        img_path = os.path.join('real_test_data/images', sample['image_path'])
        if os.path.exists(img_path):
            original_img = Image.open(img_path)
            axes[1].imshow(original_img)
            axes[1].set_title(f"原始图片\n{original_img.size}")
            axes[1].axis('off')

        plt.suptitle("真实数据集测试", fontsize=14)
        plt.tight_layout()
        plt.savefig('quick_test_result.jpg', dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\n✅ 测试完成! 结果保存为: quick_test_result.jpg")

def integrate_with_gradcam():
    """与Grad-CAM集成"""
    print("\n🎨 与Grad-CAM集成测试")
    print("=" * 60)

    try:
        # 导入Grad-CAM
        import sys
        sys.path.append('.')

        from cam import GradCAM
        import torchvision.models as models

        # 加载模型
        model = models.resnet50(pretrained=True)
        model.eval()

        # 创建数据集
        dataset = SimpleRealDataset('real_test_data')

        # 获取一个样本
        sample = dataset[0]
        input_tensor = sample['image'].unsqueeze(0)  # 添加batch维度

        # 创建Grad-CAM
        target_layers = [model.layer4[-1]]
        cam = GradCAM(model=model, target_layers=target_layers)

        # 生成热力图
        grayscale_cam = cam(input_tensor=input_tensor)

        # 可视化
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 原始图片
        img = sample['image'].numpy().transpose(1, 2, 0)
        img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
        img = img.clip(0, 1)

        axes[0].imshow(img)
        axes[0].set_title(f"原始: {sample['class_name']}")
        axes[0].axis('off')

        # 热力图
        axes[1].imshow(grayscale_cam[0], cmap='jet')
        axes[1].set_title('Grad-CAM热力图')
        axes[1].axis('off')

        # 叠加效果
        axes[2].imshow(img)
        axes[2].imshow(grayscale_cam[0], cmap='jet', alpha=0.5)
        axes[2].set_title('叠加效果')
        axes[2].axis('off')

        plt.suptitle(f"Grad-CAM测试 - {sample['class_id']}", fontsize=16)
        plt.tight_layout()
        plt.savefig('gradcam_test_result.jpg', dpi=150, bbox_inches='tight')
        plt.show()

        print(f"✅ Grad-CAM测试完成! 结果保存为: gradcam_test_result.jpg")

    except ImportError as e:
        print(f"❌ 导入Grad-CAM失败: {e}")
        print("请确保在pytorch-grad-cam项目目录中运行")
    except Exception as e:
        print(f"❌ 运行失败: {e}")

if __name__ == '__main__':
    quick_test_with_labels()

    # 询问是否运行Grad-CAM测试
    choice = input("\n是否运行Grad-CAM集成测试? (y/n): ").strip().lower()
    if choice in ['y', '是', 'yes']:
        integrate_with_gradcam()
