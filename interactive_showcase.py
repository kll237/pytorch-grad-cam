"""
pytorch-grad-cam 动物测试集全功能交互式展示 - 完整版
包含所有演示功能和自定义测试功能
"""

# %% [markdown]
# # 🐾 pytorch-grad-cam 动物测试集全功能展示
#
# 本脚本展示pytorch-grad-cam项目的所有功能，使用你的动物测试集

# %% [code]
# ==================== 1. 基础设置和导入 ====================
import warnings
warnings.filterwarnings('ignore')

import os
import sys
import time
import json
import numpy as np
import cv2
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image, ImageFilter, ImageEnhance
import random

# 设置中文字体
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']

# 环境变量
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

print("=" * 70)
print("🐾 pytorch-grad-cam 动物测试集全功能展示 - 完整版")
print("=" * 70)

# %% [code]
# ==================== 2. 导入依赖库 ====================
try:
    import torch
    import torchvision
    from torch.utils.data import Dataset, DataLoader
    print("✅ PyTorch 导入成功")
    print(f"   PyTorch: {torch.__version__}")
    print(f"   torchvision: {torchvision.__version__}")
except ImportError as e:
    print(f"❌ PyTorch导入失败: {e}")
    sys.exit(1)

try:
    from pytorch_grad_cam import (
        GradCAM, GradCAMPlusPlus, XGradCAM, AblationCAM,
        ScoreCAM, EigenCAM, EigenGradCAM, LayerCAM,
        FullGrad, HiResCAM, FEM, ShapleyCAM, FinerCAM,
        GuidedBackpropReLUModel
    )
    from pytorch_grad_cam.utils.image import (
        show_cam_on_image, deprocess_image, preprocess_image
    )
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    # 所有CAM方法
    CAM_METHODS = {
        "GradCAM": GradCAM,
        "GradCAM++": GradCAMPlusPlus,
        "XGradCAM": XGradCAM,
        "AblationCAM": AblationCAM,
        "ScoreCAM": ScoreCAM,
        "EigenCAM": EigenCAM,
        "EigenGradCAM": EigenGradCAM,
        "LayerCAM": LayerCAM,
        "FullGrad": FullGrad,
        "HiResCAM": HiResCAM,
        "FEM": FEM,
        "ShapleyCAM": ShapleyCAM,
        "FinerCAM": FinerCAM
    }

    print("✅ pytorch-grad-cam 导入成功")
    print(f"   📊 共 {len(CAM_METHODS)} 种CAM方法")

except ImportError as e:
    print(f"❌ grad-cam导入失败: {e}")
    sys.exit(1)

# %% [code]
# ==================== 3. 动物数据集加载器 ====================
class 动物数据集加载器:
    """加载动物测试集"""

    def __init__(self, 根目录="xsjj/nature_animals_mini/images"):
        self.根目录 = Path(根目录)
        self.所有图片 = self._扫描所有图片()
        self.分类统计 = self._统计分类()

    def _扫描所有图片(self):
        """扫描所有动物图片"""
        所有图片 = []

        # 扫描各个类别
        类别列表 = ['哺乳类', '爬行类', '鸟类', '3D医学影像模拟', '视频帧']

        for 类别 in 类别列表:
            类别路径 = self.根目录 / 类别
            if 类别路径.exists():
                if 类别 == '3D医学影像模拟' or 类别 == '视频帧':
                    # 直接扫描图片
                    for 图片文件 in 类别路径.glob("*.jpg"):
                        所有图片.append({
                            '路径': str(图片文件),
                            '类别': 类别,
                            '子类别': 类别,
                            '文件名': 图片文件.name
                        })
                else:
                    # 扫描子类别
                    for 子类别路径 in 类别路径.iterdir():
                        if 子类别路径.is_dir():
                            子类别 = 子类别路径.name
                            for 图片文件 in 子类别路径.glob("*.jpg"):
                                所有图片.append({
                                    '路径': str(图片文件),
                                    '类别': 类别,
                                    '子类别': 子类别,
                                    '文件名': 图片文件.name
                                })

        print(f"📁 扫描到 {len(所有图片)} 张动物图片")
        return 所有图片

    def _统计分类(self):
        """统计分类信息"""
        统计 = {}
        for 图片 in self.所有图片:
            类别 = 图片['类别']
            if 类别 not in 统计:
                统计[类别] = {'总数': 0, '子类别': {}}
            统计[类别]['总数'] += 1

            子类别 = 图片['子类别']
            if 子类别 not in 统计[类别]['子类别']:
                统计[类别]['子类别'][子类别] = 0
            统计[类别]['子类别'][子类别] += 1

        return 统计

    def 显示统计(self):
        """显示数据集统计"""
        print("\n📊 动物测试集统计")
        print("=" * 60)

        for 类别, 数据 in self.分类统计.items():
            print(f"\n{类别}: {数据['总数']} 张")
            for 子类别, 数量 in 数据['子类别'].items():
                if 子类别 != 类别:  # 不重复显示
                    print(f"  ├─ {子类别}: {数量} 张")

    def 获取随机图片(self, 类别=None, 子类别=None):
        """获取随机图片"""
        if 类别:
            候选图片 = [p for p in self.所有图片 if p['类别'] == 类别]
            if 子类别:
                候选图片 = [p for p in 候选图片 if p['子类别'] == 子类别]
        else:
            候选图片 = self.所有图片

        if 候选图片:
            return random.choice(候选图片)
        return None

    def 获取类别图片(self, 类别, 数量=5):
        """获取指定类别的图片"""
        图片列表 = [p for p in self.所有图片 if p['类别'] == 类别][:数量]
        return 图片列表

    def 获取所有路径(self):
        """获取所有图片路径"""
        return [p['路径'] for p in self.所有图片]

# %% [code]
# ==================== 4. 图片处理器 ====================
class 动物图片处理器:
    """处理动物图片"""

    def __init__(self, 目标尺寸=224):
        self.目标尺寸 = 目标尺寸

    def 加载图片(self, 图片路径):
        """加载并预处理图片"""
        try:
            # 加载图片
            img = Image.open(图片路径).convert('RGB')
            原始尺寸 = img.size

            # 调整大小
            调整后 = img.resize((self.目标尺寸, self.目标尺寸), Image.Resampling.LANCZOS)
            rgb数组 = np.array(调整后) / 255.0

            # 预处理张量
            输入张量 = preprocess_image(rgb数组)
            输入张量 = 输入张量.float()

            return {
                '原始图片': img,
                '调整后图片': 调整后,
                'rgb数组': rgb数组,
                '张量': 输入张量,
                '原始尺寸': 原始尺寸,
                '路径': 图片路径
            }
        except Exception as e:
            print(f"❌ 加载图片失败 {图片路径}: {e}")
            return None

    def 批量处理(self, 图片路径列表):
        """批量处理图片"""
        结果列表 = []
        for 路径 in 图片路径列表:
            结果 = self.加载图片(路径)
            if 结果:
                结果列表.append(结果)
        return 结果列表

# %% [code]
# ==================== 5. 模型管理器 ====================
class 模型管理器:
    """管理不同模型"""

    支持模型 = {
        'ResNet50': torchvision.models.resnet50,
        'VGG16': torchvision.models.vgg16,
        'AlexNet': torchvision.models.alexnet,
        'DenseNet121': torchvision.models.densenet121
    }

    def __init__(self):
        self.模型 = None
        self.模型名称 = None
        self.设备 = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"📱 使用设备: {self.设备}")

    def 加载模型(self, 模型名称='ResNet50'):
        """加载预训练模型"""
        print(f"\n🔄 正在加载 {模型名称}...")

        try:
            if 模型名称 == 'ResNet50':
                self.模型 = torchvision.models.resnet50(
                    weights=torchvision.models.ResNet50_Weights.DEFAULT
                )
            elif 模型名称 == 'VGG16':
                self.模型 = torchvision.models.vgg16(
                    weights=torchvision.models.VGG16_Weights.DEFAULT
                )
            elif 模型名称 == 'AlexNet':
                self.模型 = torchvision.models.alexnet(
                    weights=torchvision.models.AlexNet_Weights.DEFAULT
                )
            elif 模型名称 == 'DenseNet121':
                self.模型 = torchvision.models.densenet121(
                    weights=torchvision.models.DenseNet121_Weights.DEFAULT
                )
            else:
                raise ValueError(f"不支持模型: {模型名称}")

            # 移动到指定设备并设为评估模式
            self.模型 = self.模型.to(self.设备).eval()
            self.模型名称 = 模型名称

            # 收集卷积层
            self.卷积层列表 = []
            for 名称, 模块 in self.模型.named_modules():
                if isinstance(模块, torch.nn.Conv2d):
                    self.卷积层列表.append((名称, 模块))

            print(f"✅ {模型名称} 加载成功")
            print(f"   📊 卷积层数: {len(self.卷积层列表)}")

            # 显示推荐层
            self.显示推荐层()

            return self.模型

        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return None

    def 显示推荐层(self):
        """显示推荐的卷积层"""
        if not self.卷积层列表:
            return

        print(f"   💡 推荐层:")

        # ResNet推荐层
        if 'resnet' in self.模型名称.lower():
            推荐层 = []
            for 名称, 模块 in self.卷积层列表:
                if 'layer4' in 名称 and 'conv3' in 名称:
                    推荐层.append((名称, "🌟 最佳 - 高级语义"))
                elif 'layer4' in 名称:
                    推荐层.append((名称, "✅ 优秀 - 高级特征"))
                elif 'layer3' in 名称:
                    推荐层.append((名称, "⚠️ 中等 - 中级特征"))

            for 名称, 说明 in 推荐层[:3]:  # 显示前3个
                print(f"     • {名称} ({说明})")

        elif 'vgg' in self.模型名称.lower():
            # VGG推荐层（最后几个卷积）
            for 名称, 模块 in self.卷积层列表[-3:]:
                print(f"     • {名称} (✅ 后期层)")

    def 获取最佳层(self):
        """获取最佳层"""
        if not self.卷积层列表:
            return None

        # ResNet选择layer4最后一个卷积
        if 'resnet' in self.模型名称.lower():
            for 名称, 模块 in reversed(self.卷积层列表):
                if 'layer4' in 名称:
                    return 名称

        # 默认返回最后一个卷积
        return self.卷积层列表[-1][0]

# %% [code]
# ==================== 6. 全功能CAM生成器 ====================
class 全功能CAM生成器:
    """支持所有CAM功能的生成器"""

    def __init__(self, 模型, 设备=None):
        self.模型 = 模型
        self.设备 = 设备 or next(模型.parameters()).device
        self.当前结果 = None

    def 生成CAM(self, 图片数据, 方法名称, 层名称, 目标类别=None):
        """生成CAM"""
        print(f"\n🎯 生成 {方法名称}...")
        print(f"   目标层: {层名称}")
        print(f"   目标类别: {'自动' if 目标类别 is None else 目标类别}")

        开始时间 = time.time()

        try:
            # 获取CAM类
            cam类 = CAM_METHODS.get(方法名称)
            if cam类 is None:
                print(f"❌ 不支持的方法: {方法名称}")
                return None

            # 获取目标层
            目标层 = None
            for 名称, 模块 in self.模型.named_modules():
                if 名称 == 层名称:
                    目标层 = 模块
                    break

            if 目标层 is None:
                print(f"❌ 找不到层: {层名称}")
                return None

            # 准备输入
            输入张量 = 图片数据['张量'].to(self.设备).float()

            # 预测类别
            with torch.no_grad():
                输出 = self.模型(输入张量)

            if 目标类别 is None:
                # 自动选择最高置信度
                预测类别 = 输出.argmax(dim=1).item()
                置信度 = torch.nn.functional.softmax(输出[0], dim=0)[预测类别].item()
                目标类别 = 预测类别
            else:
                置信度 = torch.nn.functional.softmax(输出[0], dim=0)[目标类别].item()

            print(f"   预测类别: {目标类别}, 置信度: {置信度:.4f}")

            # 创建CAM实例
            cam = cam类(model=self.模型, target_layers=[目标层])

            # 生成热力图
            热力图 = cam(input_tensor=输入张量, targets=[ClassifierOutputTarget(目标类别)])
            热力图 = 热力图[0, :]

            # 可视化
            可视化结果 = show_cam_on_image(图片数据['rgb数组'], 热力图, use_rgb=True)

            耗时 = time.time() - 开始时间

            结果 = {
                '方法': 方法名称,
                '层': 层名称,
                '目标类别': 目标类别,
                '置信度': 置信度,
                '热力图': 热力图,
                '可视化': 可视化结果,
                '原始图片': 图片数据['rgb数组'],
                '耗时': 耗时,
                '图片信息': 图片数据.get('路径', '未知')
            }

            print(f"✅ 生成成功! 耗时: {耗时:.2f}秒")

            self.当前结果 = 结果
            return 结果

        except Exception as e:
            print(f"❌ 生成失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def 批量生成CAM(self, 图片数据列表, 方法名称, 层名称):
        """批量生成CAM"""
        print(f"\n🔄 批量生成 {方法名称}...")
        print(f"   图片数: {len(图片数据列表)}")

        结果列表 = []
        成功数 = 0

        for i, 图片数据 in enumerate(图片数据列表):
            print(f"   处理图片 {i+1}/{len(图片数据列表)}...")
            结果 = self.生成CAM(图片数据, 方法名称, 层名称)
            if 结果:
                结果列表.append(结果)
                成功数 += 1

        print(f"✅ 批量完成: {成功数}/{len(图片数据列表)} 成功")
        return 结果列表

# %% [code]
# ==================== 7. 可视化工具 ====================
class CAM可视化工具:
    """可视化各种CAM结果"""

    @staticmethod
    def 显示单个结果(结果, 标题=None, 保存路径=None):
        """显示单个CAM结果"""
        if 结果 is None:
            print("❌ 无结果可显示")
            return

        fig = plt.figure(figsize=(15, 5))

        # 1. 原始图片
        ax1 = plt.subplot(1, 4, 1)
        ax1.imshow(结果['原始图片'])
        ax1.set_title("原始图片", fontsize=12, fontweight='bold')
        ax1.axis('off')

        # 2. 热力图
        ax2 = plt.subplot(1, 4, 2)
        im = ax2.imshow(结果['热力图'], cmap='jet')
        ax2.set_title(f"{结果['方法']} 热力图", fontsize=12, fontweight='bold')
        ax2.axis('off')
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

        # 3. 叠加效果
        ax3 = plt.subplot(1, 4, 3)
        ax3.imshow(结果['可视化'])
        ax3.set_title("叠加可视化", fontsize=12, fontweight='bold')
        ax3.axis('off')

        # 4. 信息面板
        ax4 = plt.subplot(1, 4, 4)
        ax4.axis('off')

        信息文本 = f"""
        方法: {结果['方法']}
        目标层: {结果['层']}
        目标类别: {结果['目标类别']}
        置信度: {结果['置信度']:.4f}
        生成时间: {结果['耗时']:.2f}秒
        图片: {Path(结果['图片信息']).name}
        """

        ax4.text(0.1, 0.5, 信息文本, fontsize=10, va='center',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7))

        if 标题:
            plt.suptitle(标题, fontsize=14, fontweight='bold')
        else:
            plt.suptitle(f"🐾 {结果['方法']} 可视化结果", fontsize=14, fontweight='bold')

        plt.tight_layout()

        if 保存路径:
            # 确保目录存在
            os.makedirs(os.path.dirname(保存路径), exist_ok=True)
            plt.savefig(保存路径, dpi=150, bbox_inches='tight')
            print(f"💾 保存到: {保存路径}")

        plt.show()

    @staticmethod
    def 显示方法对比(结果字典, 原始图片, 标题=None, 保存路径=None):
        """显示不同方法对比"""
        fig, axes = plt.subplots(2, len(结果字典), figsize=(4*len(结果字典), 8))

        if len(结果字典) == 1:
            axes = axes.reshape(2, 1)

        # 第一行：原始图片
        axes[0, 0].imshow(原始图片)
        axes[0, 0].set_title("原始图片", fontweight='bold')
        axes[0, 0].axis('off')

        # 隐藏其他第一行
        for i in range(1, len(结果字典)):
            axes[0, i].axis('off')

        # 第二行：各方法结果
        for i, (方法名称, 结果) in enumerate(结果字典.items()):
            axes[1, i].imshow(结果['可视化'])

            # 方法说明
            if 方法名称 == "GradCAM":
                说明 = "(基础方法)"
            elif 方法名称 == "GradCAM++":
                说明 = "(改进定位)"
            elif 方法名称 == "XGradCAM":
                说明 = "(平滑结果)"
            elif 方法名称 == "ScoreCAM":
                说明 = "(无梯度)"
            elif 方法名称 == "LayerCAM":
                说明 = "(多层融合)"
            else:
                说明 = ""

            axes[1, i].set_title(f"{方法名称}\n{说明}", fontsize=11)
            axes[1, i].axis('off')

        if 标题:
            plt.suptitle(标题, fontsize=16, fontweight='bold')
        else:
            plt.suptitle("🔬 不同CAM方法对比", fontsize=16, fontweight='bold')

        plt.tight_layout()

        if 保存路径:
            os.makedirs(os.path.dirname(保存路径), exist_ok=True)
            plt.savefig(保存路径, dpi=150, bbox_inches='tight')
            print(f"💾 对比图保存到: {保存路径}")

        plt.show()

# %% [markdown]
# ==================== 8. 所有演示功能 ====================

# %% [code]
def 演示功能1_基础CAM():
    """演示1: 基础CAM方法"""
    print("\n" + "="*60)
    print("演示1: 基础CAM方法展示")
    print("="*60)

    # 加载随机动物图片
    随机图片 = 数据集.获取随机图片('哺乳类')
    if not 随机图片:
        print("❌ 没有找到哺乳类图片")
        return

    图片数据 = 处理器.加载图片(随机图片['路径'])
    if not 图片数据:
        return

    # 获取最佳层
    最佳层 = 模型管理.获取最佳层()

    # 测试基础方法
    基础方法 = ["GradCAM", "GradCAM++", "XGradCAM"]

    print(f"\n测试图片: {随机图片['子类别']}")
    print(f"使用层: {最佳层}")

    结果字典 = {}
    for 方法 in 基础方法:
        print(f"\n🎯 测试 {方法}...")
        结果 = cam生成器.生成CAM(图片数据, 方法, 最佳层)
        if 结果:
            结果字典[方法] = 结果
            保存目录 = "结果/演示1_基础CAM"
            os.makedirs(保存目录, exist_ok=True)
            CAM可视化工具.显示单个结果(
                结果,
                f"演示1: {方法} 方法",
                f"{保存目录}/{方法}_{datetime.now().strftime('%H%M%S')}.jpg"
            )

    # 对比显示
    if len(结果字典) >= 2:
        保存目录 = "结果/演示1_基础CAM"
        os.makedirs(保存目录, exist_ok=True)
        CAM可视化工具.显示方法对比(
            结果字典,
            图片数据['rgb数组'],
            "演示1: 基础CAM方法对比",
            f"{保存目录}/方法对比_{datetime.now().strftime('%H%M%S')}.jpg"
        )

# %% [code]
def 演示功能2_所有方法对比():
    """演示2: 所有CAM方法对比"""
    print("\n" + "="*60)
    print("演示2: CAM方法全面对比")
    print("="*60)

    # 加载清晰动物图片
    测试图片 = 数据集.获取随机图片('鸟类', '孔雀')
    if not 测试图片:
        测试图片 = 数据集.获取随机图片('哺乳类')

    图片数据 = 处理器.加载图片(测试图片['路径'])
    if not 图片数据:
        return

    最佳层 = 模型管理.获取最佳层()

    print(f"\n测试图片: {测试图片['子类别']}")
    print(f"对比多种CAM方法...")

    # 测试主要方法（避免太耗时的）
    主要方法 = ["GradCAM", "GradCAM++", "XGradCAM", "ScoreCAM", "LayerCAM", "EigenCAM"]
    结果字典 = {}

    for i, 方法 in enumerate(主要方法, 1):
        print(f"  [{i:2d}/{len(主要方法)}] {方法:15}", end="")
        结果 = cam生成器.生成CAM(图片数据, 方法, 最佳层)
        if 结果:
            结果字典[方法] = 结果
            print(" ✅")
        else:
            print(" ❌")

    # 显示对比
    if 结果字典:
        print(f"\n✅ 成功生成 {len(结果字典)}/{len(主要方法)} 种方法")

        保存目录 = "结果/演示2_方法对比"
        os.makedirs(保存目录, exist_ok=True)
        CAM可视化工具.显示方法对比(
            结果字典,
            图片数据['rgb数组'],
            "演示2: CAM方法对比",
            f"{保存目录}/方法对比_{datetime.now().strftime('%H%M%S')}.jpg"
        )

# %% [code]
def 演示功能3_不同卷积层对比():
    """演示3: 不同卷积层效果对比"""
    print("\n" + "="*60)
    print("演示3: 不同卷积层效果对比")
    print("="*60)

    测试图片 = 数据集.获取随机图片('爬行类', '鳄鱼')
    if not 测试图片:
        测试图片 = 数据集.获取随机图片()

    图片数据 = 处理器.加载图片(测试图片['路径'])
    if not 图片数据:
        return

    # 选择不同层次的卷积层
    卷积层 = 模型管理.卷积层列表

    # 选择各层的代表性卷积
    层选择 = []
    if 'resnet' in 模型管理.模型名称.lower():
        # ResNet选择各层的代表性卷积
        for 名称, 模块 in 卷积层:
            if 'conv1' in 名称 and 'layer1' in 名称:
                层选择.append(名称)
                break

        for 名称, 模块 in 卷积层:
            if 'conv2' in 名称 and 'layer2' in 名称:
                层选择.append(名称)
                break

        for 名称, 模块 in 卷积层:
            if 'conv3' in 名称 and 'layer3' in 名称:
                层选择.append(名称)
                break

        for 名称, 模块 in 卷积层:
            if 'conv3' in 名称 and 'layer4' in 名称:
                层选择.append(名称)
                break
    else:
        # 其他模型选择早期、中期、晚期层
        总层数 = len(卷积层)
        层选择 = [
            卷积层[0][0],  # 第一层
            卷积层[总层数//3][0],  # 1/3处
            卷积层[总层数//2][0],  # 中间
            卷积层[-1][0]  # 最后一层
        ]

    print(f"\n测试图片: {测试图片['子类别']}")
    print(f"对比 {len(层选择)} 个不同层次的卷积层")

    结果字典 = {}
    for 层 in 层选择:
        print(f"\n🏗️ 测试层: {层}")
        结果 = cam生成器.生成CAM(图片数据, "GradCAM", 层)
        if 结果:
            结果字典[层] = 结果

    if 结果字典:
        # 创建层对比图
        fig, axes = plt.subplots(2, len(结果字典), figsize=(4*len(结果字典), 8))

        if len(结果字典) == 1:
            axes = axes.reshape(2, 1)

        # 第一行：原始图片
        axes[0, 0].imshow(图片数据['rgb数组'])
        axes[0, 0].set_title("原始图片", fontweight='bold')
        axes[0, 0].axis('off')

        # 隐藏其他第一行
        for i in range(1, len(结果字典)):
            axes[0, i].axis('off')

        # 第二行：各层结果
        for i, (层名称, 结果) in enumerate(结果字典.items()):
            axes[1, i].imshow(结果['可视化'])

            # 层说明
            if 'layer1' in 层名称:
                说明 = "(早期层)"
            elif 'layer2' in 层名称:
                说明 = "(中期层)"
            elif 'layer3' in 层名称:
                说明 = "(中后期)"
            elif 'layer4' in 层名称:
                说明 = "(后期层)"
            else:
                说明 = ""

            显示名称 = 层名称.split('.')[-1] if len(层名称) > 20 else 层名称
            axes[1, i].set_title(f"{显示名称}\n{说明}", fontsize=10)
            axes[1, i].axis('off')

        plt.suptitle("演示3: 不同卷积层效果对比", fontsize=16, fontweight='bold')
        plt.tight_layout()

        保存目录 = "结果/演示3_层对比"
        os.makedirs(保存目录, exist_ok=True)
        保存路径 = f"{保存目录}/层对比_{datetime.now().strftime('%H%M%S')}.jpg"
        plt.savefig(保存路径, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"💾 结果保存到: {保存路径}")

# %% [code]
def 演示功能4_不同动物类别对比():
    """演示4: 不同动物类别关注点对比"""
    print("\n" + "="*60)
    print("演示4: 不同动物类别关注点对比")
    print("="*60)

    # 选择不同类别的动物
    测试动物 = [
        ('哺乳类', '老虎'),
        ('爬行类', '鳄鱼'),
        ('鸟类', '鹰')
    ]

    结果列表 = []
    图片数据列表 = []

    for 类别, 子类别 in 测试动物:
        图片信息 = 数据集.获取随机图片(类别, 子类别)
        if 图片信息:
            图片数据 = 处理器.加载图片(图片信息['路径'])
            if 图片数据:
                print(f"\n🐯 处理: {子类别}")
                结果 = cam生成器.生成CAM(图片数据, "GradCAM++", 模型管理.获取最佳层())
                if 结果:
                    结果列表.append(结果)
                    图片数据列表.append(图片数据['rgb数组'])

    if 结果列表:
        # 创建对比图
        fig, axes = plt.subplots(len(结果列表), 4, figsize=(15, 4*len(结果列表)))

        if len(结果列表) == 1:
            axes = axes.reshape(1, -1)

        for i, (结果, 原始图片) in enumerate(zip(结果列表, 图片数据列表)):
            # 原始图片
            axes[i, 0].imshow(原始图片)
            axes[i, 0].set_title(f"原始: {Path(结果['图片信息']).stem}", fontsize=10)
            axes[i, 0].axis('off')

            # 热力图
            axes[i, 1].imshow(结果['热力图'], cmap='jet')
            axes[i, 1].set_title("热力图", fontsize=10)
            axes[i, 1].axis('off')

            # 叠加效果
            axes[i, 2].imshow(结果['可视化'])
            axes[i, 2].set_title("叠加效果", fontsize=10)
            axes[i, 2].axis('off')

            # 信息
            axes[i, 3].axis('off')
            信息 = f"""
            类别: {结果['目标类别']}
            置信度: {结果['置信度']:.3f}
            方法: {结果['方法']}
            耗时: {结果['耗时']:.2f}秒
            """
            axes[i, 3].text(0.1, 0.5, 信息, fontsize=9, va='center')

        标题 = "演示4: 不同动物类别关注点对比"
        plt.suptitle(标题, fontsize=14, fontweight='bold')
        plt.tight_layout()

        保存目录 = "结果/演示4_动物对比"
        os.makedirs(保存目录, exist_ok=True)
        保存路径 = f"{保存目录}/动物对比_{datetime.now().strftime('%H%M%S')}.jpg"
        plt.savefig(保存路径, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"💾 结果保存到: {保存路径}")

# %% [code]
def 演示功能5_特殊场景测试():
    """演示5: 特殊场景测试（视频帧、3D影像）"""
    print("\n" + "="*60)
    print("演示5: 特殊场景测试")
    print("="*60)

    # 测试视频帧
    print("\n📹 测试视频帧...")
    视频帧图片 = 数据集.获取随机图片('视频帧')
    if 视频帧图片:
        图片数据 = 处理器.加载图片(视频帧图片['路径'])
        if 图片数据:
            结果 = cam生成器.生成CAM(图片数据, "GradCAM++", 模型管理.获取最佳层())
            if 结果:
                保存目录 = "结果/演示5_特殊场景"
                os.makedirs(保存目录, exist_ok=True)
                CAM可视化工具.显示单个结果(
                    结果,
                    "演示5: 视频帧CAM分析",
                    f"{保存目录}/视频帧测试_{datetime.now().strftime('%H%M%S')}.jpg"
                )

    # 测试3D医学影像
    print("\n🏥 测试3D医学影像模拟...")
    医学影像图片 = 数据集.获取随机图片('3D医学影像模拟')
    if 医学影像图片:
        图片数据 = 处理器.加载图片(医学影像图片['路径'])
        if 图片数据:
            结果 = cam生成器.生成CAM(图片数据, "GradCAM++", 模型管理.获取最佳层())
            if 结果:
                保存目录 = "结果/演示5_特殊场景"
                os.makedirs(保存目录, exist_ok=True)
                CAM可视化工具.显示单个结果(
                    结果,
                    "演示5: 3D医学影像CAM分析",
                    f"{保存目录}/3D影像测试_{datetime.now().strftime('%H%M%S')}.jpg"
                )

# %% [code]
def 演示功能6_批量处理():
    """演示6: 批量处理演示"""
    print("\n" + "="*60)
    print("演示6: 批量处理演示")
    print("="*60)

    # 选择哺乳类动物进行批量处理
    print("\n🔄 批量处理哺乳类动物...")
    哺乳类图片 = 数据集.获取类别图片('哺乳类', 数量=8)

    if not 哺乳类图片:
        print("❌ 没有找到哺乳类图片")
        return

    图片路径列表 = [p['路径'] for p in 哺乳类图片]
    图片数据列表 = 处理器.批量处理(图片路径列表)

    print(f"📊 成功加载 {len(图片数据列表)} 张图片")

    if 图片数据列表:
        # 使用GradCAM++批量处理
        结果列表 = cam生成器.批量生成CAM(
            图片数据列表,
            "GradCAM++",
            模型管理.获取最佳层()
        )

        if 结果列表:
            # 显示批量结果
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes = axes.flatten()

            for i, 结果 in enumerate(结果列表[:8]):  # 最多显示8张
                axes[i].imshow(结果['可视化'])
                图片名 = Path(结果['图片信息']).stem[:15]
                axes[i].set_title(f"{图片名}\n类:{结果['目标类别']}", fontsize=9)
                axes[i].axis('off')

            # 隐藏多余的子图
            for i in range(len(结果列表), 8):
                axes[i].axis('off')

            plt.suptitle(f"演示6: 批量处理结果 ({len(结果列表)}张)", fontsize=16, fontweight='bold')
            plt.tight_layout()

            保存目录 = "结果/演示6_批量处理"
            os.makedirs(保存目录, exist_ok=True)
            保存路径 = f"{保存目录}/批量结果_{datetime.now().strftime('%H%M%S')}.jpg"
            plt.savefig(保存路径, dpi=150, bbox_inches='tight')
            plt.show()

            print(f"💾 结果保存到: {保存路径}")

            # 显示统计信息
            print(f"\n📈 批量处理统计:")
            print(f"   总图片数: {len(图片数据列表)}")
            print(f"   成功数: {len(结果列表)}")
            print(f"   平均置信度: {np.mean([r['置信度'] for r in 结果列表]):.3f}")
            print(f"   平均耗时: {np.mean([r['耗时'] for r in 结果列表]):.2f}秒")

# %% [code]
def 演示功能7_不同模型对比():
    """演示7: 不同模型对比"""
    print("\n" + "="*60)
    print("演示7: 不同模型对比")
    print("="*60)

    测试图片 = 数据集.获取随机图片('鸟类', '孔雀')
    if not 测试图片:
        测试图片 = 数据集.获取随机图片()

    图片数据 = 处理器.加载图片(测试图片['路径'])
    if not 图片数据:
        return

    # 测试不同模型
    测试模型 = ['ResNet50', 'VGG16', 'DenseNet121']

    fig, axes = plt.subplots(len(测试模型), 4, figsize=(15, 4*len(测试模型)))

    for i, 模型名称 in enumerate(测试模型):
        print(f"\n🧠 测试模型: {模型名称}")

        # 加载模型
        临时模型管理 = 模型管理器()
        模型 = 临时模型管理.加载模型(模型名称)
        if not 模型:
            continue

        临时cam生成器 = 全功能CAM生成器(模型)
        最佳层 = 临时模型管理.获取最佳层()

        # 生成CAM
        结果 = 临时cam生成器.生成CAM(图片数据, "GradCAM++", 最佳层)
        if not 结果:
            continue

        # 显示结果
        axes[i, 0].imshow(结果['原始图片'])
        axes[i, 0].set_title(f"{模型名称}\n原始图片", fontsize=10)
        axes[i, 0].axis('off')

        axes[i, 1].imshow(结果['热力图'], cmap='jet')
        axes[i, 1].set_title("热力图", fontsize=10)
        axes[i, 1].axis('off')

        axes[i, 2].imshow(结果['可视化'])
        axes[i, 2].set_title("叠加效果", fontsize=10)
        axes[i, 2].axis('off')

        axes[i, 3].axis('off')
        信息 = f"""
        模型: {模型名称}
        最佳层: {最佳层.split('.')[-1]}
        类别: {结果['目标类别']}
        置信度: {结果['置信度']:.3f}
        耗时: {结果['耗时']:.2f}秒
        """
        axes[i, 3].text(0.1, 0.5, 信息, fontsize=9, va='center')

    plt.suptitle("演示7: 不同模型CAM效果对比", fontsize=16, fontweight='bold')
    plt.tight_layout()

    保存目录 = "结果/演示7_模型对比"
    os.makedirs(保存目录, exist_ok=True)
    保存路径 = f"{保存目录}/模型对比_{datetime.now().strftime('%H%M%S')}.jpg"
    plt.savefig(保存路径, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"💾 结果保存到: {保存路径}")

# %% [code]
def 演示功能8_交互式探索():
    """演示8: 交互式探索"""
    print("\n" + "="*60)
    print("演示8: 交互式探索")
    print("="*60)

    while True:
        print("\n🔍 交互式探索选项:")
        print("  1. 选择动物图片")
        print("  2. 选择CAM方法")
        print("  3. 选择卷积层")
        print("  4. 执行分析")
        print("  5. 返回主菜单")

        选择 = input("\n请选择 (1-5): ").strip()

        if 选择 == '1':
            print("\n📁 可用类别:")
            类别列表 = list(数据集.分类统计.keys())
            for i, 类别 in enumerate(类别列表, 1):
                print(f"  {i}. {类别} ({数据集.分类统计[类别]['总数']}张)")

            try:
                类别选择 = int(input("选择类别: "))
                if 1 <= 类别选择 <= len(类别列表):
                    选择类别 = 类别列表[类别选择-1]

                    # 显示子类别
                    print(f"\n📂 {选择类别}的子类别:")
                    子类别列表 = list(数据集.分类统计[选择类别]['子类别'].keys())
                    for i, 子类别 in enumerate(子类别列表, 1):
                        数量 = 数据集.分类统计[选择类别]['子类别'][子类别]
                        print(f"  {i}. {子类别} ({数量}张)")

                    子类别选择 = int(input("选择子类别: "))
                    if 1 <= 子类别选择 <= len(子类别列表):
                        选择子类别 = 子类别列表[子类别选择-1]
                        图片信息 = 数据集.获取随机图片(选择类别, 选择子类别)
                        if 图片信息:
                            global 当前图片数据
                            当前图片数据 = 处理器.加载图片(图片信息['路径'])
                            print(f"✅ 已选择: {选择子类别}")
                        else:
                            print("❌ 没有找到图片")
                else:
                    print("❌ 无效选择")
            except:
                print("❌ 输入错误")

        elif 选择 == '2':
            print("\n🎯 可用CAM方法:")
            方法列表 = list(CAM_METHODS.keys())[:10]  # 显示前10个
            for i, 方法 in enumerate(方法列表, 1):
                print(f"  {i}. {方法}")

            try:
                方法选择 = int(input("选择方法: "))
                if 1 <= 方法选择 <= len(方法列表):
                    global 当前方法
                    当前方法 = 方法列表[方法选择-1]
                    print(f"✅ 已选择: {当前方法}")
                else:
                    print("❌ 无效选择")
            except:
                print("❌ 输入错误")

        elif 选择 == '3':
            print("\n🏗️ 推荐卷积层:")
            推荐层 = []
            for i, (名称, 模块) in enumerate(模型管理.卷积层列表[-10:], 1):  # 显示最后10层
                print(f"  {i}. {名称}")
                推荐层.append(名称)

            try:
                层选择 = int(input("选择层 (或0使用最佳层): "))
                if 层选择 == 0:
                    global 当前层
                    当前层 = 模型管理.获取最佳层()
                    print(f"✅ 使用最佳层: {当前层}")
                elif 1 <= 层选择 <= len(推荐层):
                    当前层 = 推荐层[层选择-1]
                    print(f"✅ 已选择: {当前层}")
                else:
                    print("❌ 无效选择")
            except:
                print("❌ 输入错误")

        elif 选择 == '4':
            if '当前图片数据' not in globals() or not 当前图片数据:
                print("❌ 请先选择图片")
                continue

            if '当前方法' not in globals():
                当前方法 = "GradCAM++"

            if '当前层' not in globals():
                当前层 = 模型管理.获取最佳层()

            print(f"\n🚀 开始分析...")
            print(f"   图片: {Path(当前图片数据['路径']).name}")
            print(f"   方法: {当前方法}")
            print(f"   层: {当前层}")

            结果 = cam生成器.生成CAM(当前图片数据, 当前方法, 当前层)
            if 结果:
                CAM可视化工具.显示单个结果(结果, "交互式探索结果")

        elif 选择 == '5':
            break

        else:
            print("❌ 无效选择")

# %% [code]
def 演示功能9_自定义测试():
    """演示9: 自定义测试 - 用户自由选择图片或文件夹"""
    print("\n" + "="*60)
    print("演示9: 自定义测试")
    print("="*60)

    while True:
        print("\n🔧 自定义测试选项:")
        print("  1. 🖼️ 选择单张图片测试")
        print("  2. 📁 选择文件夹批量测试")
        print("  3. 🔙 返回主菜单")

        选择 = input("\n请选择 (1-3): ").strip()

        if 选择 == '1':
            自定义单张图片测试()
        elif 选择 == '2':
            自定义文件夹测试()
        elif 选择 == '3':
            break
        else:
            print("❌ 无效选择")

# %% [code]
def 自定义单张图片测试():
    """自定义单张图片测试"""
    print("\n🖼️ 自定义单张图片测试")
    print("="*50)

    print("\n选择图片来源:")
    print("  1. 从动物测试集选择")
    print("  2. 输入自定义图片路径")

    来源选择 = input("\n请选择 (1-2): ").strip()

    图片数据 = None

    if 来源选择 == '1':
        # 从数据集选择
        print("\n📁 数据集类别:")
        类别列表 = list(数据集.分类统计.keys())
        for i, 类别 in enumerate(类别列表, 1):
            print(f"  {i}. {类别} ({数据集.分类统计[类别]['总数']}张)")

        try:
            类别选择 = int(input("\n选择类别: "))
            if 1 <= 类别选择 <= len(类别列表):
                选择类别 = 类别列表[类别选择-1]

                if 选择类别 in ['3D医学影像模拟', '视频帧']:
                    # 直接选择图片
                    图片列表 = [p for p in 数据集.所有图片 if p['类别'] == 选择类别]
                    print(f"\n📸 可用图片:")
                    for i, 图片 in enumerate(图片列表[:10], 1):
                        print(f"  {i}. {图片['文件名']}")

                    图片选择 = int(input("\n选择图片: "))
                    if 1 <= 图片选择 <= len(图片列表):
                        图片信息 = 图片列表[图片选择-1]
                    else:
                        print("❌ 无效选择")
                        return
                else:
                    # 显示子类别
                    print(f"\n📂 {选择类别}的子类别:")
                    子类别列表 = list(数据集.分类统计[选择类别]['子类别'].keys())
                    for i, 子类别 in enumerate(子类别列表, 1):
                        数量 = 数据集.分类统计[选择类别]['子类别'][子类别]
                        print(f"  {i}. {子类别} ({数量}张)")

                    子类别选择 = int(input("\n选择子类别: "))
                    if 1 <= 子类别选择 <= len(子类别列表):
                        选择子类别 = 子类别列表[子类别选择-1]

                        # 显示该子类别的图片
                        图片列表 = [p for p in 数据集.所有图片
                                  if p['类别'] == 选择类别 and p['子类别'] == 选择子类别]
                        print(f"\n📸 可用图片:")
                        for i, 图片 in enumerate(图片列表[:10], 1):
                            print(f"  {i}. {图片['文件名']}")

                        图片选择 = int(input("\n选择图片: "))
                        if 1 <= 图片选择 <= len(图片列表):
                            图片信息 = 图片列表[图片选择-1]
                        else:
                            print("❌ 无效选择")
                            return
                    else:
                        print("❌ 无效选择")
                        return

                # 加载图片
                图片数据 = 处理器.加载图片(图片信息['路径'])
                if not 图片数据:
                    return

                print(f"\n✅ 已选择: {图片信息['文件名']}")

            else:
                print("❌ 无效选择")
                return
        except:
            print("❌ 输入错误")
            return

    elif 来源选择 == '2':
        # 自定义路径
        图片路径 = input("\n请输入图片路径: ").strip()
        if not os.path.exists(图片路径):
            print("❌ 图片不存在")
            return

        图片数据 = 处理器.加载图片(图片路径)
        if not 图片数据:
            return

        print(f"✅ 已加载: {os.path.basename(图片路径)}")

    else:
        print("❌ 无效选择")
        return

    # 选择CAM方法
    print("\n🎯 选择CAM方法:")
    print("  1. GradCAM (基础)")
    print("  2. GradCAM++ (推荐)")
    print("  3. XGradCAM (平滑)")

    try:
        方法选择 = input("\n选择方法 (1-3): ").strip()

        方法映射 = {
            '1': 'GradCAM',
            '2': 'GradCAM++',
            '3': 'XGradCAM'
        }

        方法列表 = [方法映射.get(方法选择, 'GradCAM++')]
    except:
        方法列表 = ['GradCAM++']

    # 选择目标层
    层名称 = 模型管理.获取最佳层()
    print(f"✅ 使用层: {层名称}")

    # 开始测试
    print("\n" + "="*50)
    print("🚀 开始自定义测试")
    print("="*50)

    结果列表 = []

    for 方法 in 方法列表:
        print(f"\n🎯 测试方法: {方法}")
        结果 = cam生成器.生成CAM(图片数据, 方法, 层名称)
        if 结果:
            结果列表.append(结果)

            # 显示结果
            保存目录 = "自定义测试/单张图片"
            os.makedirs(保存目录, exist_ok=True)
            CAM可视化工具.显示单个结果(
                结果,
                f"自定义测试: {方法}",
                f"{保存目录}/{方法}_{datetime.now().strftime('%H%M%S')}.jpg"
            )

    print("\n✅ 自定义测试完成!")

# %% [code]
def 自定义文件夹测试():
    """自定义文件夹批量测试"""
    print("\n📁 自定义文件夹批量测试")
    print("="*50)

    print("\n选择文件夹来源:")
    print("  1. 从动物测试集选择类别")
    print("  2. 输入自定义文件夹路径")

    来源选择 = input("\n请选择 (1-2): ").strip()

    图片路径列表 = []

    if 来源选择 == '1':
        # 从数据集选择
        print("\n📁 数据集类别:")
        类别列表 = list(数据集.分类统计.keys())
        for i, 类别 in enumerate(类别列表, 1):
            print(f"  {i}. {类别} ({数据集.分类统计[类别]['总数']}张)")

        try:
            类别选择 = int(input("\n选择类别: "))
            if 1 <= 类别选择 <= len(类别列表):
                选择类别 = 类别列表[类别选择-1]

                if 选择类别 in ['3D医学影像模拟', '视频帧']:
                    # 直接获取所有图片
                    图片路径列表 = [p['路径'] for p in 数据集.所有图片 if p['类别'] == 选择类别]
                else:
                    # 显示子类别
                    print(f"\n📂 {选择类别}的子类别:")
                    子类别列表 = list(数据集.分类统计[选择类别]['子类别'].keys())
                    for i, 子类别 in enumerate(子类别列表, 1):
                        数量 = 数据集.分类统计[选择类别]['子类别'][子类别]
                        print(f"  {i}. {子类别} ({数量}张)")

                    子类别选择 = int(input("\n选择子类别: "))
                    if 1 <= 子类别选择 <= len(子类别列表):
                        选择子类别 = 子类别列表[子类别选择-1]
                        图片路径列表 = [p['路径'] for p in 数据集.所有图片
                                  if p['类别'] == 选择类别 and p['子类别'] == 选择子类别]
                    else:
                        print("❌ 无效选择")
                        return

                print(f"✅ 找到 {len(图片路径列表)} 张图片")

            else:
                print("❌ 无效选择")
                return
        except:
            print("❌ 输入错误")
            return

    elif 来源选择 == '2':
        # 自定义路径
        文件夹路径 = input("\n请输入文件夹路径: ").strip()
        if not os.path.exists(文件夹路径):
            print("❌ 文件夹不存在")
            return

        # 扫描文件夹中的图片
        import glob
        图片格式 = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        for 格式 in 图片格式:
            图片路径列表.extend(glob.glob(os.path.join(文件夹路径, 格式)))

        print(f"✅ 找到 {len(图片路径列表)} 张图片")

    else:
        print("❌ 无效选择")
        return

    if not 图片路径列表:
        print("❌ 没有找到图片")
        return

    # 限制处理数量
    print(f"\n📊 找到 {len(图片路径列表)} 张图片")
    处理数量 = min(len(图片路径列表), 20)  # 最多处理20张

    if 处理数量 < len(图片路径列表):
        print(f"⚠️  将只处理前 {处理数量} 张图片")
        图片路径列表 = 图片路径列表[:处理数量]

    # 选择CAM方法
    print("\n🎯 选择CAM方法:")
    print("  1. GradCAM (基础)")
    print("  2. GradCAM++ (推荐)")
    print("  3. XGradCAM (平滑)")

    try:
        方法选择 = input("\n选择方法 (1-3): ").strip()

        方法映射 = {
            '1': 'GradCAM',
            '2': 'GradCAM++',
            '3': 'XGradCAM'
        }

        方法名称 = 方法映射.get(方法选择, 'GradCAM++')
    except:
        方法名称 = 'GradCAM++'

    print(f"✅ 使用方法: {方法名称}")

    # 选择目标层
    层名称 = 模型管理.获取最佳层()
    print(f"✅ 使用层: {层名称}")

    # 创建输出目录
    时间戳 = datetime.now().strftime('%Y%m%d_%H%M%S')
    输出目录 = f"自定义测试/批量处理_{时间戳}"
    os.makedirs(输出目录, exist_ok=True)

    # 开始批量处理
    print("\n" + "="*50)
    print(f"🚀 开始批量处理 {len(图片路径列表)} 张图片")
    print("="*50)

    图片数据列表 = 处理器.批量处理(图片路径列表)

    if not 图片数据列表:
        print("❌ 没有成功加载任何图片")
        return

    print(f"📊 成功加载 {len(图片数据列表)} 张图片")

    结果列表 = cam生成器.批量生成CAM(图片数据列表, 方法名称, 层名称)

    if 结果列表:
        # 显示批量结果
        fig, axes = plt.subplots(5, 4, figsize=(15, 15))
        axes = axes.flatten()

        for i, 结果 in enumerate(结果列表[:20]):  # 最多显示20张
            if i < len(axes):
                axes[i].imshow(结果['可视化'])
                图片名 = Path(结果['图片信息']).stem[:15]
                axes[i].set_title(f"{图片名}\n类:{结果['目标类别']}", fontsize=8)
                axes[i].axis('off')

        # 隐藏多余的子图
        for i in range(len(结果列表), len(axes)):
            axes[i].axis('off')

        plt.suptitle(f"批量处理结果 - {方法名称} ({len(结果列表)}张)", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{输出目录}/批量结果总览.jpg", dpi=150, bbox_inches='tight')
        plt.show()
        print(f"💾 总览图保存到: {输出目录}/批量结果总览.jpg")

        # 保存每张图片的详细结果
        print(f"\n💾 保存详细结果到: {输出目录}/")
        for i, 结果 in enumerate(结果列表):
            文件名 = Path(结果['图片信息']).stem
            保存路径 = f"{输出目录}/{文件名}_{方法名称}.jpg"

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))

            axes[0].imshow(结果['原始图片'])
            axes[0].set_title("原始图片")
            axes[0].axis('off')

            axes[1].imshow(结果['热力图'], cmap='jet')
            axes[1].set_title(f"{方法名称} 热力图")
            axes[1].axis('off')

            axes[2].imshow(结果['可视化'])
            axes[2].set_title("叠加效果")
            axes[2].axis('off')

            plt.suptitle(f"{文件名} - 类别: {结果['目标类别']}, 置信度: {结果['置信度']:.3f}")
            plt.tight_layout()
            plt.savefig(保存路径, dpi=150, bbox_inches='tight')
            plt.close()

        # 生成统计报告
        总图片数 = len(结果列表)
        平均置信度 = np.mean([r['置信度'] for r in 结果列表])
        平均耗时 = np.mean([r['耗时'] for r in 结果列表])

        # 生成报告文件
        报告内容 = f"""pytorch-grad-cam 批量测试报告
==================================

测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
模型: {模型管理.模型名称}
方法: {方法名称}
最佳层: {层名称}

📊 统计信息:
总图片数: {总图片数}
平均置信度: {平均置信度:.4f}
平均耗时: {平均耗时:.2f}秒
"""

        报告文件 = os.path.join(输出目录, "测试报告.txt")
        with open(报告文件, 'w', encoding='utf-8') as f:
            f.write(报告内容)

        print(f"📝 测试报告保存到: {报告文件}")

    print(f"\n✅ 批量处理完成! 结果保存在: {输出目录}/")

# %% [code]
def 运行所有标准演示():
    """运行所有标准演示"""
    演示函数列表 = [
        演示功能1_基础CAM,
        演示功能2_所有方法对比,
        演示功能3_不同卷积层对比,
        演示功能4_不同动物类别对比,
        演示功能5_特殊场景测试,
        演示功能6_批量处理,
        演示功能7_不同模型对比,
        演示功能8_交互式探索
    ]

    print("\n" + "="*70)
    print("🚀 开始运行所有标准演示")
    print("="*70)

    for i, 演示函数 in enumerate(演示函数列表, 1):
        print(f"\n▶️ 正在运行演示 {i}/8...")
        try:
            演示函数()
            print(f"✅ 演示 {i} 完成")
        except Exception as e:
            print(f"❌ 演示 {i} 失败: {e}")

    print("\n" + "="*70)
    print("🎉 所有标准演示完成！")
    print("="*70)

# %% [code]
def 显示主菜单_完整版():
    """显示完整版主菜单"""
    print("\n" + "="*70)
    print("🐾 pytorch-grad-cam 动物测试集全功能展示 - 完整版")
    print("="*70)
    print("\n请选择演示功能:")
    print("  1. 🎯 演示1: 基础CAM方法 (GradCAM, GradCAM++, XGradCAM)")
    print("  2. 🔬 演示2: 所有CAM方法全面对比")
    print("  3. 🏗️ 演示3: 不同卷积层效果对比")
    print("  4. 🐯 演示4: 不同动物类别关注点对比")
    print("  5. 📹 演示5: 特殊场景测试 (视频帧, 3D影像)")
    print("  6. 📦 演示6: 批量处理演示")
    print("  7. 🧠 演示7: 不同模型对比 (ResNet50, VGG16, DenseNet121)")
    print("  8. 🔍 演示8: 交互式探索")
    print("  9. 🎛️ 演示9: 自定义测试 (自由选择图片/文件夹)")
    print(" 10. 🚀 演示10: 运行所有标准演示")
    print("  0. 🚪 退出")
    print()

# %% [code]
# ==================== 9. 主程序 ====================
def 主程序_完整版():
    """完整版主程序"""
    global 数据集, 处理器, 模型管理, cam生成器

    print("\n🔧 初始化系统...")

    # 创建结果目录
    os.makedirs("结果", exist_ok=True)
    os.makedirs("自定义测试", exist_ok=True)

    # 1. 加载数据集
    print("\n📁 加载动物测试集...")
    数据集 = 动物数据集加载器("xsjj/nature_animals_mini/images")
    数据集.显示统计()

    # 2. 初始化处理器
    处理器 = 动物图片处理器()

    # 3. 加载默认模型
    print("\n🧠 加载默认模型...")
    模型管理 = 模型管理器()
    模型 = 模型管理.加载模型('ResNet50')

    if not 模型:
        print("❌ 模型加载失败，无法继续")
        return

    # 4. 初始化CAM生成器
    cam生成器 = 全功能CAM生成器(模型)

    print("\n" + "="*70)
    print("✅ 系统初始化完成！")
    print("="*70)

    # 主循环
    while True:
        显示主菜单_完整版()

        try:
            选择 = input("请输入选项 (0-10): ").strip()

            if 选择 == '1':
                演示功能1_基础CAM()
            elif 选择 == '2':
                演示功能2_所有方法对比()
            elif 选择 == '3':
                演示功能3_不同卷积层对比()
            elif 选择 == '4':
                演示功能4_不同动物类别对比()
            elif 选择 == '5':
                演示功能5_特殊场景测试()
            elif 选择 == '6':
                演示功能6_批量处理()
            elif 选择 == '7':
                演示功能7_不同模型对比()
            elif 选择 == '8':
                演示功能8_交互式探索()
            elif 选择 == '9':
                演示功能9_自定义测试()
            elif 选择 == '10':
                运行所有标准演示()
            elif 选择 == '0':
                print("\n👋 感谢使用，再见！")
                break
            else:
                print("❌ 无效选项，请重新输入")

        except KeyboardInterrupt:
            print("\n\n🛑 用户中断")
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}")
            import traceback
            traceback.print_exc()

# %% [code]
# 运行完整版主程序
if __name__ == "__main__":
    主程序_完整版()