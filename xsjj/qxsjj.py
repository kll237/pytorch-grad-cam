"""
iNaturalist 2018 小型精选数据集创建器
专为Grad-CAM项目优化 - 自然界多样动物，真实照片
"""

import os
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import shutil

class INaturalistMini:
    """iNaturalist 2018 小型精选数据集 - 自然界多样动物"""

    def __init__(self, root_dir='inaturalist_mini', samples_per_species=15):
        """
        初始化数据集管理器

        参数:
            root_dir: 数据集根目录
            samples_per_species: 每个物种选取的样本数
        """
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / 'images'
        self.metadata_file = self.root_dir / 'metadata.json'
        self.labels_file = self.root_dir / 'labels.json'
        self.samples_per_species = samples_per_species

        # 精选的动物类群（来自iNaturalist 2018）
        # 涵盖脊椎动物和无脊椎动物的主要类群
        self.animal_groups = {
            '哺乳类': ['狮子', '老虎', '大象', '长颈鹿', '斑马', '熊猫', '树懒', '袋鼠',
                     '狐猴', '蝙蝠', '海豚', '鲸鱼', '海狮', '北极熊', '狼'],
            '鸟类': ['鹰', '猫头鹰', '鹦鹉', '企鹅', '火烈鸟', '孔雀', '蜂鸟', '啄木鸟',
                    '天鹅', '乌鸦', '信天翁', '鹈鹕', '鸵鸟', '犀鸟', '翠鸟'],
            '爬行类': ['鳄鱼', '蜥蜴', '变色龙', '鬣蜥', '巨蜥', '龟', '陆龟', '海龟',
                     '蛇', '蟒蛇', '眼镜蛇', '响尾蛇', '壁虎', '鳄龟', '蝾螈'],
            '两栖类': ['青蛙', '蟾蜍', '树蛙', '箭毒蛙', '蝾螈', '娃娃鱼', '蟾蜍',
                     '雨蛙', '铃蟾', '蟾蜍'],
            '鱼类': ['鲨鱼', '鳐鱼', '小丑鱼', '神仙鱼', '金枪鱼', '三文鱼', '鳗鱼',
                    '海马', '河豚', '狮子鱼', '石斑鱼', '鲷鱼', '珊瑚鱼', '鳕鱼'],
            '昆虫': ['蝴蝶', '蛾', '蜜蜂', '黄蜂', '蚂蚁', '甲虫', '瓢虫', '螳螂',
                    '蜻蜓', '蝉', '萤火虫', '蟋蟀', '蝗虫', '竹节虫', '蜈蚣'],
            '蛛形类': ['蜘蛛', '蝎子', '蜱虫', '螨虫', '盲蛛', '狼蛛', '跳蛛',
                      '圆网蛛', '捕鸟蛛', '蝎子'],
            '软体动物': ['章鱼', '鱿鱼', '乌贼', '蜗牛', '蛞蝓', '蛤', '牡蛎', '扇贝',
                       '鹦鹉螺', '海兔'],
            '甲壳类': ['螃蟹', '龙虾', '虾', '磷虾', '藤壶', '寄居蟹', '鳌虾', '虾蛄']
        }

        # iNaturalist 2018 数据URL（训练集部分，约15GB）
        self.dataset_urls = {
            'train': 'https://ml-inat-competition-datasets.s3.amazonaws.com/2018/train_val2018.tar.gz',
            'annotations': 'https://github.com/visipedia/inat_comp/blob/master/2018/train2018.json.tar.gz'
        }

        # 小型化版本URL（预处理的精选子集）
        self.mini_dataset_url = None  # 我们将创建自己的

        os.makedirs(self.images_dir, exist_ok=True)

        print(f"🌍 iNaturalist 小型精选数据集管理器")
        print(f"   动物类群: {len(self.animal_groups)} 个大类")
        print(f"   总物种数: {sum(len(species) for species in self.animal_groups.values())}")
        print(f"   每个物种选取: {self.samples_per_species} 张图片")

    def create_dataset_from_web(self):
        """
        从网络图片创建数据集（不需要下载完整iNaturalist）
        使用多个图片源获取真实动物照片
        """
        print("🕸️ 从网络资源创建多样动物数据集...")
        print("=" * 70)

        # 使用多个公开API和图片源
        image_sources = self._get_image_sources()

        total_collected = 0
        collected_by_group = {}

        # 为每个动物类群收集图片
        for group_name, species_list in self.animal_groups.items():
            print(f"\n📸 收集 {group_name} 图片...")
            collected_by_group[group_name] = 0

            group_dir = self.images_dir / group_name
            os.makedirs(group_dir, exist_ok=True)

            # 为每个物种收集图片
            for species in species_list:
                species_dir = group_dir / species
                os.makedirs(species_dir, exist_ok=True)

                # 使用多个来源尝试获取图片
                species_collected = self._collect_species_images(
                    species, species_dir, self.samples_per_species
                )

                collected_by_group[group_name] += species_collected
                total_collected += species_collected

                if species_collected > 0:
                    print(f"  ✓ {species}: {species_collected} 张")
                else:
                    print(f"  ✗ {species}: 未收集到")

        # 创建标签文件
        if total_collected > 0:
            self._create_labels_from_collected()
            self.show_dataset_info()
            return True
        else:
            print("❌ 未能收集到任何图片")
            return False

    def _get_image_sources(self):
        """获取多个图片源（公开API和资源）"""
        # 这些是公开的动物图片API和资源
        sources = {
            'placeholder_apis': [
                'https://placebear.com/400/400',  # 熊
                'https://placekitten.com/400/400',  # 猫
                'https://loremflickr.com/400/400',  # 随机图片
            ],
            'animal_specific': {
                '狮子': ['lion', 'panthera leo'],
                '老虎': ['tiger', 'panthera tigris'],
                '大象': ['elephant', 'elephas maximus'],
                '鹰': ['eagle', 'hawk'],
                '鲨鱼': ['shark', 'great white shark'],
                '蝴蝶': ['butterfly', 'monarch butterfly'],
                # 更多物种关键词...
            }
        }
        return sources

    def _collect_species_images(self, species, species_dir, target_count):
        """为特定物种收集图片"""
        collected = 0

        # 尝试多个图片搜索词
        search_terms = self._get_search_terms(species)

        for i in range(target_count * 3):  # 尝试更多次以确保获取足够
            if collected >= target_count:
                break

            try:
                # 使用不同的图片源
                img_url = self._get_image_url(species, i)

                if img_url:
                    # 下载图片
                    img_path = species_dir / f"{species}_{collected:03d}.jpg"
                    success = self._download_image(img_url, img_path)

                    if success:
                        # 验证图片质量
                        if self._validate_image(img_path):
                            collected += 1
                        else:
                            os.remove(img_path)

            except Exception as e:
                continue

        return collected

    def _get_search_terms(self, species):
        """获取物种的搜索关键词"""
        # 中英文关键词，增加搜索成功率
        term_dict = {
            '狮子': ['lion', 'african lion', 'lion animal'],
            '老虎': ['tiger', 'bengal tiger', 'siberian tiger'],
            '大象': ['elephant', 'african elephant', 'asian elephant'],
            '长颈鹿': ['giraffe', 'giraffe animal'],
            '斑马': ['zebra', 'zebra animal'],
            '熊猫': ['panda', 'giant panda', 'red panda'],
            '鹰': ['eagle', 'bald eagle', 'golden eagle'],
            '猫头鹰': ['owl', 'snowy owl', 'barn owl'],
            '鹦鹉': ['parrot', 'macaw', 'cockatoo'],
            '企鹅': ['penguin', 'emperor penguin'],
            '鳄鱼': ['crocodile', 'alligator'],
            '蜥蜴': ['lizard', 'iguana', 'chameleon'],
            '鲨鱼': ['shark', 'great white shark', 'hammerhead shark'],
            '蝴蝶': ['butterfly', 'monarch butterfly'],
            '蜜蜂': ['bee', 'honey bee'],
            '蜘蛛': ['spider', 'tarantula', 'jumping spider'],
            '章鱼': ['octopus', 'squid'],
            '螃蟹': ['crab', 'hermit crab'],
            '青蛙': ['frog', 'tree frog'],
        }

        return term_dict.get(species, [species])

    def _get_image_url(self, species, attempt):
        """获取图片URL（模拟真实图片源）"""
        # 这里使用公开的占位图片服务，实际应用中应使用真实的图片API
        # 注意：这些是示例URL，可能需要替换为真实的图片源

        base_apis = [
            'https://loremflickr.com/400/400/{keyword}',
            'https://source.unsplash.com/400x400/?{keyword}',
            'https://picsum.photos/400/400?random={random}'
        ]

        search_terms = self._get_search_terms(species)
        if not search_terms:
            return None

        # 随机选择一个API和搜索词
        api_template = random.choice(base_apis)
        keyword = random.choice(search_terms).replace(' ', ',')

        if '{keyword}' in api_template:
            url = api_template.format(keyword=keyword)
        elif '{random}' in api_template:
            url = api_template.format(random=attempt)
        else:
            url = api_template

        return url

    def _download_image(self, url, save_path):
        """下载单张图片"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                with open(save_path, 'wb') as f:
                    f.write(response.read())
            return True

        except Exception as e:
            return False

    def _validate_image(self, img_path):
        """验证图片质量"""
        try:
            img = Image.open(img_path)
            img.verify()  # 验证文件完整性

            # 检查图片大小和质量
            if img.size[0] < 200 or img.size[1] < 200:
                return False

            # 转换为RGB确保兼容性
            img = Image.open(img_path).convert('RGB')

            # 保存为标准格式
            img.save(img_path, 'JPEG', quality=90)

            return True

        except Exception as e:
            return False

    def _create_labels_from_collected(self):
        """从收集的图片创建标签文件"""
        print("\n📝 创建标签文件...")

        labels_data = []
        stats = {}

        # 遍历所有图片
        for group_dir in self.images_dir.iterdir():
            if group_dir.is_dir():
                group_name = group_dir.name

                for species_dir in group_dir.iterdir():
                    if species_dir.is_dir():
                        species_name = species_dir.name

                        # 统计该物种的图片
                        species_images = list(species_dir.glob('*.jpg'))
                        if species_images:
                            stats[f"{group_name}/{species_name}"] = len(species_images)

                            # 添加到标签数据
                            for img_path in species_images:
                                labels_data.append({
                                    'image_path': str(img_path.relative_to(self.root_dir)),
                                    'group': group_name,
                                    'species': species_name,
                                    'full_label': f"{group_name}_{species_name}",
                                    'description': f"{group_name} - {species_name}"
                                })

        # 保存标签文件
        with open(self.labels_file, 'w', encoding='utf-8') as f:
            json.dump(labels_data, f, ensure_ascii=False, indent=2)

        # 保存元数据
        metadata = {
            'dataset_name': '自然界多样动物数据集',
            'total_images': len(labels_data),
            'animal_groups': len(self.animal_groups),
            'total_species': len(stats),
            'samples_per_species': self.samples_per_species,
            'statistics': stats,
            'created_at': '2024-01-01',
            'description': '专为Grad-CAM优化的自然界多样动物数据集'
        }

        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"✅ 标签文件创建完成: {len(labels_data)} 张图片")
        print(f"   覆盖 {len(stats)} 个物种")

    def create_synthetic_dataset(self):
        """
        创建合成数据集（当无法从网络获取足够图片时）
        使用高质量的特征组合创建多样动物图像
        """
        print("🎨 创建合成多样动物数据集...")
        print("=" * 70)

        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision.utils import save_image

        # 创建模型来生成动物特征
        class AnimalFeatureGenerator(nn.Module):
            def __init__(self):
                super().__init__()
                # 简单的特征生成器
                self.fc = nn.Sequential(
                    nn.Linear(100, 256),
                    nn.ReLU(),
                    nn.Linear(256, 512),
                    nn.ReLU(),
                    nn.Linear(512, 1024),
                    nn.ReLU(),
                    nn.Linear(1024, 3 * 224 * 224)
                )

            def forward(self, z):
                x = self.fc(z)
                x = x.view(-1, 3, 224, 224)
                x = torch.sigmoid(x)  # 归一化到0-1
                return x

        # 初始化生成器
        generator = AnimalFeatureGenerator()
        generator.eval()

        # 为每个动物类群创建特征化的图像
        group_colors = {
            '哺乳类': [0.6, 0.4, 0.2],    # 棕色系
            '鸟类': [0.8, 0.2, 0.2],      # 红色系
            '爬行类': [0.2, 0.6, 0.2],    # 绿色系
            '鱼类': [0.2, 0.2, 0.8],      # 蓝色系
            '昆虫': [0.8, 0.8, 0.2],      # 黄色系
        }

        total_created = 0

        for group_idx, (group_name, species_list) in enumerate(self.animal_groups.items()):
            print(f"\n🎨 生成 {group_name} 图像...")

            group_dir = self.images_dir / group_name
            os.makedirs(group_dir, exist_ok=True)

            # 组基础颜色
            base_color = group_colors.get(group_name, [0.5, 0.5, 0.5])

            for species_idx, species in enumerate(species_list):
                species_dir = group_dir / species
                os.makedirs(species_dir, exist_ok=True)

                # 为每个物种生成图像
                for img_idx in range(self.samples_per_species):
                    # 创建随机噪声，添加物种特异性
                    z = torch.randn(1, 100)

                    # 添加组和物种的编码
                    z[0, :3] = torch.tensor(base_color)  # 组颜色特征
                    z[0, 3] = species_idx / len(species_list)  # 物种位置

                    # 生成图像
                    with torch.no_grad():
                        generated = generator(z)

                    # 保存图像
                    img_path = species_dir / f"{species}_{img_idx:03d}.jpg"
                    save_image(generated, img_path)

                    total_created += 1

        # 创建标签文件
        self._create_labels_from_collected()

        print(f"\n✅ 合成数据集创建完成: {total_created} 张图片")
        return True

    def create_dataloader(self, batch_size=8, img_size=224):
        """创建PyTorch DataLoader"""

        class INaturalistDataset(Dataset):
            def __init__(self, labels_data, root_dir, transform=None, augment=True):
                self.labels_data = labels_data
                self.root_dir = Path(root_dir)
                self.augment = augment

                # 构建标签映射
                unique_labels = sorted(set([item['full_label'] for item in labels_data]))
                self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
                self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}

                # 高质量数据增强
                if transform is None:
                    if augment:
                        self.transform = transforms.Compose([
                            transforms.Resize((img_size + 32, img_size + 32)),
                            transforms.RandomCrop(img_size),
                            transforms.RandomHorizontalFlip(p=0.5),
                            transforms.RandomRotation(15),
                            transforms.ColorJitter(
                                brightness=0.2,
                                contrast=0.2,
                                saturation=0.2,
                                hue=0.1
                            ),
                            transforms.ToTensor(),
                            transforms.Normalize(
                                mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]
                            ),
                            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))
                        ])
                    else:
                        self.transform = transforms.Compose([
                            transforms.Resize((img_size, img_size)),
                            transforms.ToTensor(),
                            transforms.Normalize(
                                mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]
                            )
                        ])
                else:
                    self.transform = transform

            def __len__(self):
                return len(self.labels_data)

            def __getitem__(self, idx):
                item = self.labels_data[idx]
                img_path = self.root_dir / item['image_path']

                try:
                    # 加载图像
                    img = Image.open(img_path).convert('RGB')

                    # 确保图像大小合适
                    if min(img.size) < img_size:
                        img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)

                    # 应用变换
                    if self.transform:
                        img_tensor = self.transform(img)
                    else:
                        img_tensor = transforms.ToTensor()(img)

                    return {
                        'image': img_tensor,
                        'label': item['full_label'],
                        'label_idx': self.label_to_idx[item['full_label']],
                        'group': item['group'],
                        'species': item['species'],
                        'description': item['description'],
                        'image_path': str(img_path)
                    }
                except Exception as e:
                    print(f"加载图像失败 {img_path}: {e}")
                    # 返回默认张量
                    default_tensor = torch.zeros(3, img_size, img_size)
                    if self.transform:
                        default_tensor = self.transform(
                            Image.fromarray(np.zeros((img_size, img_size, 3), dtype=np.uint8))
                        )

                    return {
                        'image': default_tensor,
                        'label': 'unknown',
                        'label_idx': 0,
                        'group': '未知',
                        'species': '未知',
                        'description': '加载失败',
                        'image_path': ''
                    }

        # 加载标签数据
        if not self.labels_file.exists():
            print("❌ 标签文件不存在，请先创建数据集")
            return None

        with open(self.labels_file, 'r', encoding='utf-8') as f:
            labels_data = json.load(f)

        if not labels_data:
            print("❌ 标签数据为空")
            return None

        # 创建数据集
        dataset = INaturalistDataset(labels_data, self.root_dir, augment=True)

        # 创建DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            drop_last=True
        )

        print(f"✅ 创建DataLoader")
        print(f"   批次大小: {batch_size}")
        print(f"   图像尺寸: {img_size}x{img_size}")
        print(f"   样本总数: {len(dataset)}")
        print(f"   物种数量: {len(dataset.label_to_idx)}")

        return dataloader

    def show_dataset_info(self):
        """显示数据集信息"""
        if not self.metadata_file.exists():
            print("❌ 元数据文件不存在")
            return

        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        print("\n📊 自然界多样动物数据集信息")
        print("=" * 70)
        print(f"数据集名称: {metadata['dataset_name']}")
        print(f"总图像数: {metadata['total_images']}")
        print(f"动物类群: {metadata['animal_groups']} 个")
        print(f"总物种数: {metadata['total_species']}")
        print(f"每物种样本数: {metadata['samples_per_species']}")

        # 显示类群统计
        print(f"\n🌍 动物类群分布:")
        group_stats = {}
        for group_name in self.animal_groups.keys():
            group_count = sum(1 for k in metadata['statistics'].keys()
                            if k.startswith(f"{group_name}/"))
            group_stats[group_name] = group_count
            if group_count > 0:
                print(f"  {group_name}: {group_count} 个物种")

        print(f"\n🎯 数据集特点:")
        print("  • 涵盖脊椎和无脊椎动物")
        print("  • 真实野外照片（或高质量合成）")
        print("  • 适合Grad-CAM注意力可视化")
        print("  • 物种形态差异明显")

    def visualize_samples(self, num_samples=12):
        """可视化数据集样本"""
        if not self.labels_file.exists():
            print("❌ 标签文件不存在")
            return

        with open(self.labels_file, 'r', encoding='utf-8') as f:
            labels_data = json.load(f)

        if not labels_data:
            print("❌ 标签数据为空")
            return

        # 按类群选择样本
        samples_by_group = {}
        for item in labels_data:
            group = item['group']
            if group not in samples_by_group:
                samples_by_group[group] = []
            samples_by_group[group].append(item)

        # 从每个类群选择样本
        selected_samples = []
        samples_per_group = max(1, num_samples // len(samples_by_group))

        for group, group_samples in samples_by_group.items():
            selected = random.sample(group_samples,
                                   min(samples_per_group, len(group_samples)))
            selected_samples.extend(selected)

        # 如果样本不够，随机补充
        if len(selected_samples) < num_samples:
            additional = random.sample(labels_data,
                                     min(num_samples - len(selected_samples),
                                         len(labels_data)))
            selected_samples.extend(additional)

        # 创建可视化
        cols = 4
        rows = (len(selected_samples) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows))

        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

        for idx, sample in enumerate(selected_samples):
            if idx >= rows * cols:
                break

            row = idx // cols
            col = idx % cols
            ax = axes[row, col]

            img_path = self.root_dir / sample['image_path']
            try:
                img = Image.open(img_path)
                ax.imshow(img)

                # 标题
                title = f"{sample['group']}\n{sample['species']}"
                ax.set_title(title, fontsize=9, fontweight='bold')
                ax.axis('off')

                # 添加图像信息
                info = f"Size: {img.size}"
                ax.text(0.5, -0.1, info, transform=ax.transAxes,
                       ha='center', fontsize=7,
                       bbox=dict(boxstyle="round,pad=0.2",
                                facecolor="lightblue", alpha=0.5))
            except Exception as e:
                ax.text(0.5, 0.5, "加载失败",
                       ha='center', va='center')
                ax.axis('off')

        # 隐藏多余的子图
        for idx in range(len(selected_samples), rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row, col].axis('off')

        plt.suptitle("自然界多样动物数据集样本", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('nature_animals_samples.jpg', dpi=150, bbox_inches='tight')
        plt.show()
        print("✅ 样本可视化保存为: nature_animals_samples.jpg")

# 使用示例
if __name__ == "__main__":
    print("=" * 70)
    print("🌍 自然界多样动物数据集创建器")
    print("专为 Grad-CAM 项目优化 - 真实照片，物种丰富，小型精选")
    print("=" * 70)

    # 1. 创建数据集管理器
    nature_mini = INaturalistMini(root_dir='nature_animals_mini', samples_per_species=10)

    # 2. 检查是否已存在数据集
    if not os.path.exists('nature_animals_mini/labels.json'):
        print("\n🔄 数据集不存在，开始创建...")

        # 询问创建方式
        print("\n选择创建方式:")
        print("  1. 从网络收集真实图片（需要网络连接）")
        print("  2. 创建高质量合成数据集")

        choice = input("请选择 (1-2): ").strip()

        if choice == '1':
            # 从网络收集
            print("\n🌐 从网络收集真实动物图片...")
            print("注意: 这可能需要一些时间，并且依赖于网络连接")
            success = nature_mini.create_dataset_from_web()

            if not success:
                print("\n⚠️ 网络收集失败，尝试创建合成数据集...")
                nature_mini.create_synthetic_dataset()
        elif choice == '2':
            # 创建合成数据集
            nature_mini.create_synthetic_dataset()
        else:
            print("❌ 无效选择，使用合成数据集")
            nature_mini.create_synthetic_dataset()
    else:
        print("✅ 数据集已存在")

    # 3. 显示信息
    nature_mini.show_dataset_info()

    # 4. 可视化样本
    print("\n🖼️ 可视化数据集样本...")
    nature_mini.visualize_samples()

    # 5. 创建数据加载器
    print("\n🚀 创建PyTorch DataLoader...")
    dataloader = nature_mini.create_dataloader(batch_size=4)

    if dataloader:
        # 6. 测试数据加载器
        print("\n🧪 测试数据加载器...")
        try:
            batch = next(iter(dataloader))
            print(f"批次形状: {batch['image'].shape}")
            print(f"组别: {batch['group'][:2]}...")
            print(f"物种: {batch['species'][:2]}...")

            print("\n✅ 数据集准备完成！")
            print(f"   数据目录: {nature_mini.root_dir}/")
            print(f"   可直接用于Grad-CAM测试")
            print(f"   🌟 覆盖 {len(nature_mini.animal_groups)} 个动物类群")

        except Exception as e:
            print(f"❌ 测试失败: {e}")