# 🐾 pytorch-grad-cam 可解释性AI工具箱

[English](./README_en.md) | 简体中文

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-red.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

一个功能强大的 PyTorch 可解释性 AI (XAI) 工具箱，集成了多种 CAM (Class Activation Mapping) 方法，帮助你理解和可视化深度学习模型的决策过程。

---

## ✨ 功能特点

- 🔬 **16种CAM方法** - 支持 GradCAM、GradCAM++、ScoreCAM、EigenCAM 等主流方法
- 🖼️ **多场景支持** - 图像分类、目标检测、语义分割
- 🤖 **多模型兼容** - ResNet、VGG、ViT、Swin Transformer、DenseNet 等
- 📊 **交互式展示** - 提供友好的交互式演示界面
- 🐾 **真实照片测试** - 内置 Tiny ImageNet 动物数据集测试
- 📈 **平滑处理** - 支持数据增强平滑和特征平滑

---

## 📦 支持的CAM方法

| 方法 | 描述 |
|------|------|
| **GradCAM** | 基于梯度加权的类激活映射 |
| **GradCAM++** | 改进版GradCAM，使用二阶梯度 |
| **HiResCAM** | 高分辨率CAM，保证模型忠实性 |
| **ScoreCAM** | 无梯度方法，基于激活值评分 |
| **AblationCAM** | 消融式CAM，逐通道分析 |
| **XGradCAM** | 梯度归一化加权 |
| **EigenCAM** | 基于主成分分析 |
| **EigenGradCAM** | 梯度主成分分析 |
| **LayerCAM** | 多层空间加权 |
| **FullGrad** | 全梯度表示 |
| **FEM** | 特征均值二值化 |
| **ShapleyCAM** | 基于Shapley值 |
| **KPCA-CAM** | 核主成分分析CAM |

---

## 🚀 快速开始

### 安装

```bash
pip install grad-cam
```

或从源码安装：

```bash
git clone https://github.com/kll237/pytorch-grad-cam.git
cd pytorch-grad-cam
pip install -e .
```

### 依赖

```
torch>=2.0
torchvision>=0.15
opencv-python
numpy
pillow
matplotlib
```

### 基础使用

```python
import torch
from torchvision.models import resnet50
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# 加载模型
model = resnet50(pretrained=True)
model.eval()

# 选择目标层
target_layers = [model.layer4[-1]]

# 创建CAM
with GradCAM(model=model, target_layers=target_layers) as cam:
    # 生成CAM
    grayscale_cam = cam(input_tensor)[0, :]
    visualization = show_cam_on_image(img, grayscale_cam)
```

### 命令行使用

```bash
python cam.py --image-path your_image.jpg --method gradcam --output-dir output/
```

参数说明：
- `--image-path`: 输入图片路径
- `--method`: CAM方法 (gradcam, scorecam, eigencam 等)
- `--output-dir`: 输出目录
- `--aug-smooth`: 启用增强平滑
- `--eigen-smooth`: 启用特征平滑
- `--device`: 设备 (cpu/cuda/cuda:0/mps)

---

## 📁 项目结构

```
pytorch-grad-cam/
├── cam.py                      # 命令行工具
├── interactive_showcase.py     # 交互式展示界面
├── interactive_showcase_fixed.py
├── Showcase_All_Functions.ipynb # Jupyter notebook完整展示
├── pytorch_grad_cam/           # 核心库
│   ├── grad_cam.py            # GradCAM
│   ├── grad_cam_plusplus.py    # GradCAM++
│   ├── score_cam.py           # ScoreCAM
│   ├── ablation_cam.py        # AblationCAM
│   ├── xgrad_cam.py           # XGradCAM
│   ├── eigen_cam.py           # EigenCAM
│   ├── eigen_grad_cam.py      # EigenGradCAM
│   ├── layer_cam.py           # LayerCAM
│   ├── fullgrad_cam.py        # FullGrad
│   ├── hirescam.py            # HiResCAM
│   ├── fem.py                 # FEM
│   ├── shapley_cam.py         # ShapleyCAM
│   ├── finer_cam.py           # FinerCAM
│   ├── kpca_cam.py            # KPCA-CAM
│   └── utils/                 # 工具函数
├── examples/                   # 示例图片
├── real_test_data/            # 真实测试数据集
├── tutorials/                  # 教程Notebook
└── usage_examples/             # 使用示例
```

---

## 🐍 CAM方法选择指南

| 场景 | 推荐方法 |
|------|---------|
| 通用场景 | `GradCAM` |
| 细粒度分类 | `GradCAM++` / `FinerCAM` |
| 无梯度需求 | `ScoreCAM` |
| 边缘检测 | `HiResCAM` |
| 特征可视化 | `EigenCAM` |
| 层次分析 | `LayerCAM` |
| 快速测试 | `EigenCAM` |

---

## 🖼️ 效果展示

### 动物分类可视化
使用 GradCAM++ 对猫头鹰图片进行可视化分析：

![GradCAM++示例](中文结果/GradCAM++_类别285_20260101_153758.jpg)

### 多方法对比
同一图片不同CAM方法的效果对比：

![方法对比](方法对比/方法对比_20260101_154057.jpg)

---

## 🛠️ 高级功能

### 与Guided Backpropagation结合

```python
from pytorch_grad_cam import GuidedBackpropReLUModel

gb_model = GuidedBackpropReLUModel(model=model)
gb = gb_model(input_tensor)
cam_gb = deprocess_image(cam_mask * gb)
```

### 平滑处理

```python
with GradCAM(model=model, target_layers=target_layers) as cam:
    # 增强平滑
    grayscale_cam = cam(input_tensor, aug_smooth=True)[0, :]
    
    # 特征平滑
    grayscale_cam = cam(input_tensor, eigen_smooth=True)[0, :]
    
    # 两者结合
    grayscale_cam = cam(input_tensor, aug_smooth=True, eigen_smooth=True)[0, :]
```

### 多层融合

```python
target_layers = [model.layer4[-1], model.layer3[-1]]
with GradCAM(model=model, target_layers=target_layers) as cam:
    # CAM会在多层上计算并自动融合
    grayscale_cam = cam(input_tensor)[0, :]
```

---

## 📚 教程资源

- [完整功能展示](./Showcase_All_Functions.ipynb) - Jupyter Notebook交互式演示
- [官方文档](https://jacobgil.github.io/pytorch-gradcam-book) - 更详细的教程

---

## 📄 许可证

本项目基于 MIT 许可证开源。

---

## 🙏 致谢

基于 [jacobgil/pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) 开发。

---

**如果对你有帮助，请给个 ⭐ Star！**
