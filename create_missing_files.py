"""
创建缺失的文件并修复数据集
"""

import os
import json
from pathlib import Path


def create_class_mapping():
    """创建类别映射文件"""
    print("📝 创建类别映射文件...")

    # 读取labels.json获取类别信息
    labels_path = 'real_test_data/labels.json'
    if not os.path.exists(labels_path):
        print(f"❌ 找不到 {labels_path}")
        return False

    with open(labels_path, 'r', encoding='utf-8') as f:
        labels_data = json.load(f)

    # 提取唯一的类别信息
    class_mapping = {}
    for item in labels_data:
        class_id = item['class_id']
        class_name = item['class_name']
        if class_id not in class_mapping:
            class_mapping[class_id] = class_name

    # 保存class_mapping.json
    mapping_path = 'real_test_data/class_mapping.json'
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(class_mapping, f, ensure_ascii=False, indent=2)

    print(f"✅ 创建成功: {mapping_path}")
    print(f"   包含 {len(class_mapping)} 个类别")

    return True


def check_dataset_structure():
    """检查数据集结构"""
    print("\n🔍 检查数据集结构...")

    base_path = 'real_test_data'
    required = {
        '目录': ['images', 'raw'],
        '文件': ['labels.json']
    }

    missing = []

    # 检查目录
    for dir_name in required['目录']:
        dir_path = os.path.join(base_path, dir_name)
        if not os.path.exists(dir_path):
            missing.append(f"目录: {dir_name}")
            print(f"❌ 缺失: {dir_path}")
        else:
            print(f"✅ 存在: {dir_path}")

    # 检查文件
    for file_name in required['文件']:
        file_path = os.path.join(base_path, file_name)
        if not os.path.exists(file_path):
            missing.append(f"文件: {file_name}")
            print(f"❌ 缺失: {file_path}")
        else:
            print(f"✅ 存在: {file_path}")

    # 检查图片子目录
    images_path = os.path.join(base_path, 'images')
    if os.path.exists(images_path):
        subdirs = [d for d in os.listdir(images_path)
                   if os.path.isdir(os.path.join(images_path, d))]
        print(f"\n📁 图片子目录: {len(subdirs)} 个")
        for i, subdir in enumerate(subdirs[:10]):  # 显示前10个
            subdir_path = os.path.join(images_path, subdir)
            files = [f for f in os.listdir(subdir_path) if f.endswith('.JPEG')]
            print(f"  {i + 1}. {subdir}: {len(files)} 张图片")

        if len(subdirs) > 10:
            print(f"  ... 和其他 {len(subdirs) - 10} 个目录")

    return len(missing) == 0


def create_fix_script():
    """创建修复脚本"""
    fix_script = '''"""
数据集修复脚本
运行此脚本修复缺失的文件和结构
"""

import os
import json
import shutil

def fix_dataset():
    print("🔧 修复数据集...")

    # 1. 确保目录存在
    dirs_to_create = [
        'real_test_data',
        'real_test_data/images',
        'real_test_data/raw'
    ]

    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ 确保目录存在: {dir_path}")

    # 2. 检查labels.json
    labels_path = 'real_test_data/labels.json'
    if not os.path.exists(labels_path):
        print(f"❌ {labels_path} 不存在")

        # 尝试从原始数据生成
        raw_path = 'real_test_data/raw/tiny-imagenet-200'
        if os.path.exists(raw_path):
            print("尝试从原始数据生成labels.json...")
            generate_labels_from_raw(raw_path, 'real_test_data')
        else:
            print("无法生成labels.json，请手动创建")
            return False

    # 3. 生成class_mapping.json
    if os.path.exists(labels_path):
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels_data = json.load(f)

        class_mapping = {}
        for item in labels_data:
            class_id = item['class_id']
            class_name = item['class_name']
            if class_id not in class_mapping:
                class_mapping[class_id] = class_name

        mapping_path = 'real_test_data/class_mapping.json'
        with open(mapping_path, 'w', encoding='utf-8') as f:
            json.dump(class_mapping, f, ensure_ascii=False, indent=2)

        print(f"✅ 生成: {mapping_path}")

    # 4. 验证图片文件
    images_dir = 'real_test_data/images'
    if os.path.exists(images_dir):
        valid_images = []
        for class_dir in os.listdir(images_dir):
            class_path = os.path.join(images_dir, class_dir)
            if os.path.isdir(class_path):
                images = [f for f in os.listdir(class_path) 
                         if f.endswith(('.JPEG', '.jpg', '.jpeg', '.png'))]

                if images:
                    print(f"  {class_dir}: {len(images)} 张图片")
                    valid_images.extend([os.path.join(class_dir, img) 
                                        for img in images])
                else:
                    print(f"  ⚠️  {class_dir}: 无图片文件")

        print(f"总计: {len(valid_images)} 张有效图片")

    print("\\n✅ 修复完成!")
    return True

def generate_labels_from_raw(raw_path, output_dir):
    """从原始数据生成labels.json"""
    try:
        # 读取WordNet映射
        wnid_to_words = {}
        words_file = os.path.join(raw_path, 'words.txt')

        if os.path.exists(words_file):
            with open(words_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if '\\t' in line:
                        wnid, words = line.strip().split('\\t', 1)
                        wnid_to_words[wnid] = words

        # 收集图片信息
        labels_data = []
        images_dir = os.path.join(output_dir, 'images')

        for class_dir in os.listdir(images_dir):
            class_path = os.path.join(images_dir, class_dir)
            if os.path.isdir(class_path):
                for img_file in os.listdir(class_path):
                    if img_file.endswith(('.JPEG', '.jpg', '.jpeg', '.png')):
                        labels_data.append({
                            'image_path': f'{class_dir}/{img_file}',
                            'class_id': class_dir,
                            'class_name': wnid_to_words.get(class_dir, class_dir)
                        })

        # 保存labels.json
        labels_path = os.path.join(output_dir, 'labels.json')
        with open(labels_path, 'w', encoding='utf-8') as f:
            json.dump(labels_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 生成: {labels_path} ({len(labels_data)} 条记录)")
        return True

    except Exception as e:
        print(f"❌ 生成labels.json失败: {e}")
        return False

if __name__ == '__main__':
    fix_dataset()
'''

    with open('fix_dataset.py', 'w', encoding='utf-8') as f:
        f.write(fix_script)

    print(f"\n✅ 创建修复脚本: fix_dataset.py")
    print("  运行: python fix_dataset.py")


def create_simple_integration():
    """创建简化的集成方案"""
    simple_integration = '''"""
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

        print("\\n📈 类别分布:")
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
        print(f"\\n🎯 测试第一个样本...")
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
        axes[0].set_title(f"{sample['class_id']}\\n{sample['class_name']}")
        axes[0].axis('off')

        # 检查图片文件
        img_path = os.path.join('real_test_data/images', sample['image_path'])
        if os.path.exists(img_path):
            original_img = Image.open(img_path)
            axes[1].imshow(original_img)
            axes[1].set_title(f"原始图片\\n{original_img.size}")
            axes[1].axis('off')

        plt.suptitle("真实数据集测试", fontsize=14)
        plt.tight_layout()
        plt.savefig('quick_test_result.jpg', dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\\n✅ 测试完成! 结果保存为: quick_test_result.jpg")

def integrate_with_gradcam():
    """与Grad-CAM集成"""
    print("\\n🎨 与Grad-CAM集成测试")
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
    choice = input("\\n是否运行Grad-CAM集成测试? (y/n): ").strip().lower()
    if choice in ['y', '是', 'yes']:
        integrate_with_gradcam()
'''

    with open('simple_real_dataset.py', 'w', encoding='utf-8') as f:
        f.write(simple_integration)

    print(f"\n✅ 创建简化集成: simple_real_dataset.py")
    print("  运行: python simple_real_dataset.py")


def main():
    print("🔧 修复数据集并创建集成文件")
    print("=" * 70)

    # 1. 检查当前结构
    check_dataset_structure()

    # 2. 创建缺失的class_mapping.json
    create_class_mapping()

    # 3. 创建修复脚本
    create_fix_script()

    # 4. 创建简化版集成（不依赖class_mapping.json）
    create_simple_integration()

    print("\n" + "=" * 70)
    print("🎯 下一步:")
    print("1. 运行修复脚本: python fix_dataset.py")
    print("2. 测试数据集: python simple_real_dataset.py")
    print("3. 查看生成的图片: quick_test_result.jpg")
    print("=" * 70)


if __name__ == "__main__":
    main()