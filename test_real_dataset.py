# test_real_dataset.py
"""
测试真实照片数据集
"""

import torch
import matplotlib.pyplot as plt
import json
import os
from download_real_dataset import 真实测试集下载器
from PIL import Image

# 检查数据集
数据目录 = 'real_test_data'
图片目录 = os.path.join(数据目录, 'images')

if not os.path.exists(图片目录):
    print("❌ 数据集不存在，请先运行 download_real_dataset.py")
    exit(1)

print("📁 数据集结构:")
for 类别ID in os.listdir(图片目录)[:5]:  # 显示前5个类别
    类别路径 = os.path.join(图片目录, 类别ID)
    if os.path.isdir(类别路径):
        图片数量 = len([f for f in os.listdir(类别路径) if f.endswith('.JPEG')])
        print(f"  {类别ID}: {图片数量} 张图片")

# 创建数据加载器
下载器 = 真实测试集下载器(数据目录)
数据加载器 = 下载器.创建数据加载器(batch_size=4)

if 数据加载器 is None:
    print("❌ 无法创建数据加载器")
    exit(1)

# 获取一个批次
print("\n🚀 加载数据批次...")
批次 = next(iter(数据加载器))
图片 = 批次['image']
类别ID = 批次['class_id']
类别名称 = 批次['class_name']

print(f"批次信息:")
print(f"  图片形状: {图片.shape}")
print(f"  批次大小: {len(类别ID)}")

# 显示图片
fig, axes = plt.subplots(2, 2, figsize=(10, 10))

for i in range(min(4, len(图片))):
    row, col = i // 2, i % 2

    # 反标准化显示
    img = 图片[i].numpy().transpose(1, 2, 0)
    img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
    img = img.clip(0, 1)

    axes[row, col].imshow(img)
    axes[row, col].set_title(f"{类别ID[i]}\n{类别名称[i][:30]}...", fontsize=9)
    axes[row, col].axis('off')

plt.suptitle("真实照片测试集样本", fontsize=16)
plt.tight_layout()
plt.savefig('real_dataset_sample.jpg', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ 测试完成!")
print("   样本图片: real_dataset_sample.jpg")
print("   数据集目录: real_test_data/")
print("\n💡 使用说明:")
print("   1. 数据集包含动物、鸟类、爬行动物等真实照片")
print("   2. 图片已调整为224x224大小")
print("   3. 可直接用于Grad-CAM测试")
