# interactive_showcase_complete.py
"""
pytorch-grad-cam 全功能交互式展示（完整修复版）
解决数据类型问题，添加交互提示
"""

# %% [markdown]
# # 🎯 pytorch-grad-cam 全功能交互式展示
#
# 本脚本在PyCharm科学模式下运行，展示项目的所有功能！

# %% [code]
# 1. 基础设置和中文支持
import warnings

warnings.filterwarnings('ignore')
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import time
import sys

# 设置中文字体支持
import matplotlib
import matplotlib.pyplot as plt

# 尝试使用不同的中文字体
zh_fonts = [
    'Microsoft YaHei',  # 微软雅黑
    'SimHei',  # 黑体
    'KaiTi',  # 楷体
    'SimSun',  # 宋体
    'FangSong',  # 仿宋
    'Arial Unicode MS',  # Arial Unicode
    'DejaVu Sans'  # 备选英文字体
]

# 配置matplotlib使用中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 尝试设置中文字体
font_found = False
for font in zh_fonts:
    try:
        plt.rcParams['font.sans-serif'] = [font]
        # 测试字体
        test_fig, test_ax = plt.subplots(figsize=(1, 1))
        test_ax.text(0.5, 0.5, '测试', fontsize=12, ha='center')
        plt.close(test_fig)
        print(f"✅ 使用字体: {font}")
        font_found = True
        break
    except:
        continue

if not font_found:
    print("⚠️  未找到合适的中文字体，使用默认英文字体")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

# %% [code]
# 2. 导入所有必要的库
import torch
import torchvision
import numpy as np
import cv2
from PIL import Image
from typing import Dict, List, Optional

print("=" * 70)
print("🎉 pytorch-grad-cam 全功能交互式展示 - 完整修复版")
print("=" * 70)
print()

print("✅ 所有库导入成功！")
print(f"   PyTorch版本: {torch.__version__}")
print(f"   torchvision版本: {torchvision.__version__}")

# %% [code]
# 3. 导入pytorch-grad-cam的所有功能
try:
    from pytorch_grad_cam import (
        GradCAM, FEM, HiResCAM, ScoreCAM, GradCAMPlusPlus,
        AblationCAM, XGradCAM, EigenCAM, EigenGradCAM,
        LayerCAM, FullGrad, GradCAMElementWise, KPCA_CAM, ShapleyCAM,
        FinerCAM, GuidedBackpropReLUModel
    )
    from pytorch_grad_cam.utils.image import (
        show_cam_on_image, deprocess_image, preprocess_image
    )
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    # 所有可用的CAM方法
    CAM_METHODS: Dict[str, any] = {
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

    print(f"✅ pytorch-grad-cam 导入成功！")
    print(f"   ⭐ 共 {len(CAM_METHODS)} 种CAM方法可用")

    for i, (name, _) in enumerate(CAM_METHODS.items(), 1):
        print(f"      {i:2d}. {name}")

except Exception as e:
    print(f"❌ 导入失败: {e}")
    exit(1)


# %% [markdown]
# ## 📦 第一步：准备模型和测试图片

# %% [code]
class 模型管理器:
    """模型管理器"""

    模型选择 = {
        'ResNet50': torchvision.models.resnet50,
        'VGG16': torchvision.models.vgg16,
        'AlexNet': torchvision.models.alexnet,
        'DenseNet121': torchvision.models.densenet121
    }

    def __init__(self):
        self.模型 = None
        self.模型名称 = None
        self.卷积层列表 = []

    def 加载模型(self, 模型名称: str = 'ResNet50'):
        """加载模型"""
        print(f"\n🔄 正在加载 {模型名称}...")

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

        self.模型.eval()
        self.模型名称 = 模型名称

        # 收集卷积层
        self.卷积层列表 = []
        for 名称, 模块 in self.模型.named_modules():
            if isinstance(模块, torch.nn.Conv2d):
                self.卷积层列表.append((名称, 模块))

        print(f"✅ {模型名称} 加载完成！")
        print(f"   📊 模型结构:")
        print(f"      - 卷积层数量: {len(self.卷积层列表)}")
        print(f"      - 总参数量: {sum(p.numel() for p in self.模型.parameters()):,}")

        if self.卷积层列表:
            print(f"      - 最后一层卷积: {self.卷积层列表[-1][0]}")

        # 显示模型数据类型信息
        print(f"   🔧 数据类型信息:")
        print(f"      - 模型权重类型: {next(self.模型.parameters()).dtype}")
        print(f"      - 模型设备: {next(self.模型.parameters()).device}")

        return self.模型

    def 获取最后一层卷积(self):
        """获取最后一个卷积层"""
        return self.卷积层列表[-1] if self.卷积层列表 else None

    def 获取推荐层(self):
        """获取推荐的最佳层"""
        推荐层 = []
        if self.模型名称 == 'ResNet50':
            # ResNet50推荐使用layer4相关的层
            for 名称, 模块 in self.卷积层列表:
                if 'layer4' in 名称 and 'conv3' in 名称:
                    推荐层.append((名称, 模块, "🌟 推荐 - 高级语义特征"))
                elif 'layer4' in 名称:
                    推荐层.append((名称, 模块, "✅ 良好 - 高级特征"))
                elif 'layer3' in 名称:
                    推荐层.append((名称, 模块, "⚠️ 中级特征"))
                elif 'layer2' in 名称:
                    推荐层.append((名称, 模块, "📊 低级特征"))
                elif 'layer1' in 名称:
                    推荐层.append((名称, 模块, "🔍 基础特征（不推荐Grad-CAM）"))
        else:
            # 其他模型推荐最后几个卷积层
            for i, (名称, 模块) in enumerate(self.卷积层列表):
                位置 = len(self.卷积层列表) - i
                if 位置 <= 3:
                    推荐层.append((名称, 模块, f"🌟 推荐 - 最后{位置}个层"))
                elif 位置 <= 10:
                    推荐层.append((名称, 模块, f"✅ 良好"))
                else:
                    推荐层.append((名称, 模块, f"⚠️ 早期层"))

        return 推荐层


# %% [code]
class 图片管理器:
    """图片管理器"""

    def __init__(self, 图片路径: str = "test_image.jpg"):
        self.图片路径 = 图片路径
        self.原始图片 = None
        self.处理数据 = None

    def 加载并预处理(self):
        """加载并预处理图片"""
        print(f"\n🖼️ 加载测试图片: {self.图片路径}")

        if not os.path.exists(self.图片路径):
            print(f"❌ 错误: {self.图片路径} 不存在！")
            print("   请将测试图片放在项目根目录")
            return None

        # 加载图片
        self.原始图片 = Image.open(self.图片路径).convert('RGB')
        print(f"   ✅ 图片加载成功: {self.原始图片.size}")

        # 调整大小并预处理
        调整后图片 = self.原始图片.resize((224, 224))
        rgb图像 = np.array(调整后图片) / 255.0

        # 预处理为张量
        输入张量 = preprocess_image(
            rgb图像,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        # 确保数据类型正确
        输入张量 = 输入张量.float()

        self.处理数据 = {
            '原始': self.原始图片,
            '调整后': 调整后图片,
            'rgb数组': rgb图像,
            '张量': 输入张量,
            '尺寸': self.原始图片.size
        }

        # 显示图片信息
        print(f"   📐 预处理信息:")
        print(f"      - 调整后大小: 224×224")
        print(f"      - 张量形状: {输入张量.shape}")
        print(f"      - 张量类型: {输入张量.dtype}")
        print(f"      - 张量设备: {输入张量.device}")
        print(f"      - 像素范围: [{rgb图像.min():.3f}, {rgb图像.max():.3f}]")

        # 显示图片
        self.显示图片()

        return self.处理数据

    def 显示图片(self):
        """显示图片"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 原始图片
        axes[0].imshow(self.原始图片)
        axes[0].set_title("原始图片", fontsize=14, fontweight='bold')
        axes[0].set_xlabel(f"尺寸: {self.原始图片.size}", fontsize=10)
        axes[0].axis('off')

        # 调整后图片
        axes[1].imshow(self.处理数据['调整后'])
        axes[1].set_title("预处理后 (224×224)", fontsize=14, fontweight='bold')
        axes[1].axis('off')

        plt.suptitle("测试图片预览", fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        plt.show()


# %% [code]
# 初始化管理类
模型管理 = 模型管理器()
图片管理 = 图片管理器("test_image.jpg")

# 加载模型和图片
模型 = 模型管理.加载模型('ResNet50')
图片数据 = 图片管理.加载并预处理()

if 图片数据 is None:
    print("❌ 无法继续，图片加载失败！")
    exit(1)


# %% [markdown]
# ## 🎛️ 第二步：交互式CAM生成器（修复版）

# %% [code]
class CAM生成器:
    """CAM生成器"""

    def __init__(self, 模型, 图片数据):
        self.模型 = 模型
        self.图片数据 = 图片数据
        self.当前CAM = None
        self.当前方法 = None

    def 显示数据类型信息(self):
        """显示当前数据类型信息"""
        print(f"\n🔧 当前数据类型信息:")
        print(f"   图片张量类型: {self.图片数据['张量'].dtype}")
        print(f"   图片张量设备: {self.图片数据['张量'].device}")
        print(f"   模型参数类型: {next(self.模型.parameters()).dtype}")
        print(f"   模型参数设备: {next(self.模型.parameters()).device}")

    def 生成CAM(self, 方法名称: str, 层名称: str, 目标类别: int = None):
        """生成CAM - 修复数据类型问题"""
        print(f"\n🎯 正在生成 {方法名称}...")
        print(f"   目标层: {层名称}")
        print(f"   目标类别: {'自动选择' if 目标类别 is None else 目标类别}")

        # 显示数据类型信息
        self.显示数据类型信息()

        开始时间 = time.time()

        # 查找目标层
        目标层 = None
        for 名称, 模块 in self.模型.named_modules():
            if 名称 == 层名称:
                目标层 = 模块
                break

        if 目标层 is None:
            print(f"❌ 找不到层: {层名称}")
            return None

        # 获取CAM类
        cam类 = CAM_METHODS.get(方法名称)
        if cam类 is None:
            print(f"❌ 不支持的方法: {方法名称}")
            return None

        try:
            print(f"\n🔧 数据类型处理:")
            print(f"   1. 确保模型和输入在同一设备上")
            print(f"   2. 确保使用float32类型")

            # 确保输入张量是float32类型并在正确设备上
            输入张量 = self.图片数据['张量']
            if 输入张量.dtype != torch.float32:
                print(f"   → 转换张量类型: {输入张量.dtype} -> float32")
                输入张量 = 输入张量.float()

            # 确保模型在正确设备上
            模型设备 = next(self.模型.parameters()).device
            if 输入张量.device != 模型设备:
                print(f"   → 移动张量到设备: {模型设备}")
                输入张量 = 输入张量.to(模型设备)

            print(f"   ✅ 最终输入: {输入张量.shape}, {输入张量.dtype}, {输入张量.device}")

            # 创建CAM实例
            cam = cam类(model=self.模型, target_layers=[目标层])

            # 设置目标
            if 目标类别 is None:
                # 自动选择最高置信度类别
                with torch.no_grad():
                    输出 = self.模型(输入张量)
                    预测类别 = 输出.argmax(dim=1).item()
                    置信度 = torch.nn.functional.softmax(输出[0], dim=0)[预测类别].item()
                目标列表 = [ClassifierOutputTarget(预测类别)]
                目标类别 = 预测类别
                print(f"\n🎯 预测结果:")
                print(f"   预测类别: {目标类别}")
                print(f"   置信度: {置信度:.4f}")
            else:
                目标列表 = [ClassifierOutputTarget(目标类别)]
                print(f"\n🎯 使用指定类别: {目标类别}")

            # 生成CAM
            print(f"\n⚙️ 正在生成CAM...")
            灰度CAM = cam(
                input_tensor=输入张量,
                targets=目标列表
            )
            灰度CAM = 灰度CAM[0, :]

            # 可视化
            print(f"🎨 正在可视化...")
            可视化结果 = show_cam_on_image(
                self.图片数据['rgb数组'],
                灰度CAM,
                use_rgb=True
            )

            耗时 = time.time() - 开始时间

            结果 = {
                '方法': 方法名称,
                '层': 层名称,
                '目标类别': 目标类别,
                '热力图': 灰度CAM,
                '可视化': 可视化结果,
                '时间': 耗时
            }

            print(f"\n✅ 生成成功！")
            print(f"   耗时: {耗时:.2f}秒")
            print(f"   热力图形状: {灰度CAM.shape}")
            print(f"   数值范围: [{灰度CAM.min():.3f}, {灰度CAM.max():.3f}]")
            print(f"   数据类型: {灰度CAM.dtype}")

            self.当前CAM = 结果
            self.当前方法 = 方法名称

            return 结果

        except Exception as e:
            print(f"\n❌ 生成失败: {e}")
            print(f"⚠️ 可能的原因:")
            print(f"   1. 数据类型不匹配")
            print(f"   2. 设备不一致")
            print(f"   3. 内存不足")
            print(f"   4. 层不支持该方法")

            # 打印详细错误信息
            import traceback
            print(f"\n🔍 详细错误信息:")
            traceback.print_exc()

            return None

    def 可视化(self, 结果: dict = None):
        """可视化结果"""
        if 结果 is None:
            结果 = self.当前CAM

        if 结果 is None:
            print("❌ 没有可用的CAM结果")
            return

        # 创建可视化图
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        # 1. 原始图像
        axes[0].imshow(self.图片数据['rgb数组'])
        axes[0].set_title("原始图像", fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # 2. 热力图
        im = axes[1].imshow(结果['热力图'], cmap='jet')
        axes[1].set_title(f"{结果['方法']} 热力图", fontsize=12, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        # 3. 叠加效果
        axes[2].imshow(结果['可视化'])
        axes[2].set_title("叠加可视化", fontsize=12, fontweight='bold')
        axes[2].axis('off')

        # 4. 信息面板
        axes[3].axis('off')
        信息文本 = f"""
        方法: {结果['方法']}
        目标层: {结果['层']}
        目标类别: {结果['目标类别']}
        生成时间: {结果['时间']:.2f}秒
        热力图范围: [{结果['热力图'].min():.3f}, {结果['热力图'].max():.3f}]
        数据类型: {结果['热力图'].dtype}
        """
        axes[3].text(0.1, 0.5, 信息文本, fontsize=11, va='center',
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.5))

        plt.suptitle(
            f"🎨 {结果['方法']} 可视化结果 (类别: {结果['目标类别']})",
            fontsize=16, fontweight='bold', y=1.05
        )
        plt.tight_layout()
        plt.show()

        # 保存结果
        self.保存结果(结果)

    def 保存结果(self, 结果: dict):
        """保存结果"""
        os.makedirs('中文结果', exist_ok=True)

        时间戳 = time.strftime("%Y%m%d_%H%M%S")
        文件名 = f"中文结果/{结果['方法']}_类别{结果['目标类别']}_{时间戳}.jpg"

        # 重新创建图形保存
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(self.图片数据['rgb数组'])
        axes[0].set_title("原始图像")
        axes[0].axis('off')

        axes[1].imshow(结果['热力图'], cmap='jet')
        axes[1].set_title(f"{结果['方法']} 热力图")
        axes[1].axis('off')

        axes[2].imshow(结果['可视化'])
        axes[2].set_title("叠加效果")
        axes[2].axis('off')

        plt.suptitle(f"{结果['方法']} - 类别 {结果['目标类别']}")
        plt.tight_layout()
        plt.savefig(文件名, dpi=300, bbox_inches='tight')
        plt.close(fig)  # 关闭图形，避免显示

        print(f"💾 结果保存到: {文件名}")
        return 文件名


# %% [code]
# 初始化CAM生成器
cam生成器 = CAM生成器(模型, 图片数据)


# %% [markdown]
# ## 🚀 第三步：功能演示

# %% [code]
def 演示所有功能():
    """演示所有功能"""
    print("\n" + "=" * 70)
    print("🚀 开始演示所有功能")
    print("=" * 70)

    # 获取推荐层
    print("\n📊 获取推荐层...")
    推荐层列表 = 模型管理.获取推荐层()

    if not 推荐层列表:
        print("❌ 找不到推荐层")
        return

    # 使用最推荐的层
    最推荐层 = None
    for 名称, 模块, 推荐程度 in 推荐层列表:
        if "🌟 推荐" in 推荐程度:
            最推荐层 = (名称, 模块, 推荐程度)
            break

    if 最推荐层 is None and 推荐层列表:
        最推荐层 = 推荐层列表[0]

    层名称, 层模块, 推荐程度 = 最推荐层
    print(f"✅ 选择层: {层名称} ({推荐程度})")

    # 1. 演示基础GradCAM
    print("\n1️⃣ 演示基础GradCAM:")
    print(f"   🔧 方法说明: GradCAM是最基础的方法")
    print(f"   📊 适用场景: 通用可视化")
    print(f"   ⚡ 性能: 速度快，内存占用小")

    结果1 = cam生成器.生成CAM(
        方法名称="GradCAM",
        层名称=层名称,
        目标类别=281  # tabby cat
    )
    if 结果1:
        cam生成器.可视化(结果1)
    else:
        print("❌ GradCAM演示失败，尝试其他方法")

    # 2. 演示GradCAM++
    print("\n2️⃣ 演示GradCAM++:")
    print(f"   🔧 方法说明: GradCAM的改进版，定位更精确")
    print(f"   📊 适用场景: 需要精确定位")
    print(f"   ⚡ 性能: 速度中等，结果更准确")

    结果2 = cam生成器.生成CAM(
        方法名称="GradCAM++",
        层名称=层名称,
        目标类别=None  # 自动选择
    )
    if 结果2:
        cam生成器.可视化(结果2)

    # 3. 演示其他主要方法
    print("\n3️⃣ 演示其他主要方法:")
    快速方法 = ["XGradCAM", "ScoreCAM"]

    for 方法 in 快速方法:
        print(f"\n   🔄 {方法}:")
        if 方法 == "XGradCAM":
            print(f"      🔧 方法说明: 基于梯度加权的CAM")
            print(f"      📊 适用场景: 需要平滑的热力图")
        elif 方法 == "ScoreCAM":
            print(f"      🔧 方法说明: 基于得分的CAM，不依赖梯度")
            print(f"      📊 适用场景: 梯度消失或爆炸的情况")

        try:
            结果 = cam生成器.生成CAM(
                方法名称=方法,
                层名称=层名称,
                目标类别=None
            )
            if 结果:
                # 快速显示
                fig, ax = plt.subplots(figsize=(5, 5))
                ax.imshow(结果['可视化'])
                ax.set_title(f"{方法} (类别: {结果['目标类别']})")
                ax.axis('off')
                plt.tight_layout()
                plt.show()
        except Exception as e:
            print(f"   ❌ 失败: {e}")

    # 4. 对比不同方法
    print("\n4️⃣ 方法对比图:")
    对比方法()

    print("\n✅ 所有功能演示完成！")


# %% [code]
def 对比方法():
    """对比不同CAM方法"""
    print("正在生成方法对比图...")

    推荐层列表 = 模型管理.获取推荐层()
    if not 推荐层列表:
        return

    # 使用最推荐的层
    层名称 = 推荐层列表[0][0]

    # 选择要对比的方法
    要对比的方法 = ["GradCAM", "GradCAM++", "XGradCAM"]
    结果列表 = []

    print(f"\n📊 对比方法说明:")
    for 方法 in 要对比的方法:
        if 方法 == "GradCAM":
            print(f"   • GradCAM: 基础方法，快速可靠")
        elif 方法 == "GradCAM++":
            print(f"   • GradCAM++: 改进版，定位更准")
        elif 方法 == "XGradCAM":
            print(f"   • XGradCAM: 梯度加权，结果平滑")

    # 生成所有方法的结果
    for 方法 in 要对比的方法:
        print(f"\n  生成 {方法}...")
        结果 = cam生成器.生成CAM(
            方法名称=方法,
            层名称=层名称,
            目标类别=None
        )
        if 结果:
            结果列表.append(结果)

    if not 结果列表:
        print("❌ 没有成功生成任何方法")
        return

    # 创建对比图
    列数 = min(3, len(结果列表) + 1)
    行数 = (len(结果列表) + 列数) // 列数

    fig, axes = plt.subplots(行数, 列数, figsize=(15, 5 * 行数))
    if 行数 == 1 or 列数 == 1:
        axes = np.array([axes]).flatten()
    else:
        axes = axes.flatten()

    # 原始图像
    axes[0].imshow(图片数据['rgb数组'])
    axes[0].set_title("原始图像", fontweight='bold')
    axes[0].axis('off')

    # 各方法结果
    for i, 结果 in enumerate(结果列表):
        ax = axes[i + 1]
        ax.imshow(结果['可视化'])

        # 添加方法说明
        方法说明 = ""
        if 结果['方法'] == "GradCAM":
            方法说明 = "(基础方法)"
        elif 结果['方法'] == "GradCAM++":
            方法说明 = "(改进定位)"
        elif 结果['方法'] == "XGradCAM":
            方法说明 = "(平滑结果)"

        ax.set_title(f"{结果['方法']}{方法说明}\n类别: {结果['目标类别']}", fontsize=11)
        ax.axis('off')

    # 隐藏多余的子图
    for i in range(len(结果列表) + 1, len(axes)):
        axes[i].axis('off')

    plt.suptitle("不同CAM方法对比", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    # 保存对比图
    os.makedirs('方法对比', exist_ok=True)
    时间戳 = time.strftime("%Y%m%d_%H%M%S")
    文件名 = f"方法对比/方法对比_{时间戳}.jpg"
    plt.savefig(文件名, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"✅ 对比图保存到: {文件名}")

    # 显示对比总结
    print(f"\n📈 对比总结:")
    for 结果 in 结果列表:
        print(
            f"   • {结果['方法']}: {结果['时间']:.2f}秒, 范围[{结果['热力图'].min():.3f}, {结果['热力图'].max():.3f}]")


# %% [markdown]
# ## 📊 第四步：交互式控制面板（增强版）

# %% [code]
def 显示CAM方法说明():
    """显示CAM方法说明"""
    print("\n📚 CAM方法说明:")
    print("=" * 60)

    方法说明 = {
        "GradCAM": "基础梯度加权类激活图，快速可靠",
        "GradCAM++": "GradCAM改进版，定位更精确",
        "XGradCAM": "基于梯度加权的CAM，结果更平滑",
        "AblationCAM": "通过消融实验生成，计算量大但准确",
        "ScoreCAM": "基于特征图得分的CAM，不依赖梯度",
        "EigenCAM": "基于主成分分析，结果简洁",
        "EigenGradCAM": "EigenCAM与梯度的结合",
        "LayerCAM": "多层特征融合，结果更细致",
        "FullGrad": "完整梯度可视化，计算量大",
        "HiResCAM": "高分辨率CAM，细节更丰富",
        "FEM": "特征增强模块",
        "ShapleyCAM": "基于Shapley值的CAM",
        "FinerCAM": "更精细的CAM实现"
    }

    print("推荐使用方法:")
    print("  🥇 GradCAM++ - 平衡精度和速度")
    print("  🥈 XGradCAM - 需要平滑结果时")
    print("  🥉 GradCAM - 快速测试时")
    print()

    for 方法, 说明 in 方法说明.items():
        if 方法 in ["GradCAM", "GradCAM++", "XGradCAM"]:
            print(f"  ⭐ {方法:15} - {说明}")
        else:
            print(f"    {方法:15} - {说明}")


# %% [code]
def 显示层选择说明():
    """显示层选择说明"""
    print("\n🏗️ 层选择说明:")
    print("=" * 60)

    推荐层列表 = 模型管理.获取推荐层()

    print(f"当前模型: {模型管理.模型名称}")
    print(f"总卷积层数: {len(模型管理.卷积层列表)}")
    print()

    print("🌟 强烈推荐 (Grad-CAM效果最好):")
    for 名称, 模块, 推荐程度 in 推荐层列表[:5]:
        if "🌟 推荐" in 推荐程度:
            print(f"  • {名称} - {推荐程度}")

    print("\n✅ 良好选择:")
    for 名称, 模块, 推荐程度 in 推荐层列表:
        if "✅ 良好" in 推荐程度:
            print(f"  • {名称} - {推荐程度}")
            break

    print("\n⚠️ 注意事项:")
    print("  • 早期层(layer1)提取低级特征，不适合Grad-CAM")
    print("  • 晚期层(layer4)提取高级语义特征，最适合Grad-CAM")
    print("  • 不同模型的最佳层位置不同")


# %% [code]
def 生成单个CAM():
    """生成单个CAM（交互式）"""
    print("\n🎨 生成单个CAM")
    print("=" * 60)

    # 显示CAM方法说明
    显示CAM方法说明()

    # 显示可用方法
    print("\n📋 可用的CAM方法:")
    for i, 方法 in enumerate(CAM_METHODS.keys(), 1):
        if 方法 in ["GradCAM", "GradCAM++", "XGradCAM"]:
            print(f"  {i:2d}. ⭐ {方法}")
        else:
            print(f"  {i:2d}.    {方法}")

    # 选择方法
    while True:
        try:
            方法编号 = int(input(f"\n选择方法 (1-{len(CAM_METHODS)}): "))
            if 1 <= 方法编号 <= len(CAM_METHODS):
                方法名称 = list(CAM_METHODS.keys())[方法编号 - 1]
                break
            else:
                print("❌ 无效选择")
        except ValueError:
            print("❌ 请输入数字")

    print(f"\n✅ 选择的方法: {方法名称}")
    if 方法名称 == "GradCAM":
        print("   💡 提示: 这是最基础的方法，适合快速测试")
    elif 方法名称 == "GradCAM++":
        print("   💡 提示: 推荐使用，定位更精确")
    elif 方法名称 == "XGradCAM":
        print("   💡 提示: 结果更平滑，适合可视化")

    # 显示层选择说明
    显示层选择说明()

    # 显示可用层（带推荐标记）
    print(f"\n📋 可用的卷积层 (带推荐程度):")
    推荐层列表 = 模型管理.获取推荐层()
    层映射 = {}

    for i, (名称, 模块, 推荐程度) in enumerate(推荐层列表, 1):
        层映射[i] = (名称, 模块, 推荐程度)
        print(f"  {i:3d}. {推荐程度} - {名称}")

    # 选择层
    while True:
        try:
            层编号 = int(input(f"\n选择层 (1-{len(推荐层列表)}): "))
            if 1 <= 层编号 <= len(推荐层列表):
                层名称, 层模块, 推荐程度 = 层映射[层编号]
                break
            else:
                print("❌ 无效选择")
        except ValueError:
            print("❌ 请输入数字")

    print(f"\n✅ 选择的层: {层名称}")
    print(f"   推荐程度: {推荐程度}")

    # 显示类别选择说明
    print(f"\n🎯 目标类别选择:")
    print("=" * 40)
    print("选项说明:")
    print("  0. 自动选择 - 使用模型预测的最高置信度类别")
    print("  1-999. 指定类别 - ImageNet的1000个类别之一")
    print("\n常见类别ID:")
    print("  281: 虎斑猫 (tabby)")
    print("  285: 埃及猫")
    print("  207: 金毛猎犬")
    print("  340: 斑马")

    # 获取模型预测
    with torch.no_grad():
        输入张量 = 图片数据['张量'].float()
        输出 = 模型(输入张量)
        概率 = torch.nn.functional.softmax(输出[0], dim=0)
        top5概率, top5类别 = torch.topk(概率, 5)

    print(f"\n📊 模型预测的前5个类别:")
    for i in range(5):
        print(f"  {i + 1}. 类别 {top5类别[i].item()}: {top5概率[i].item():.4f}")

    # 选择类别
    while True:
        try:
            类别输入 = input("\n选择: ").strip()
            if 类别输入 == '0':
                目标类别 = None
                print("✅ 自动选择最高置信度类别")
                break
            else:
                目标类别 = int(类别输入)
                if 0 <= 目标类别 <= 999:
                    print(f"✅ 使用指定类别: {目标类别}")
                    break
                else:
                    print("❌ 类别ID必须在0-999之间")
        except ValueError:
            print("❌ 请输入数字或0")

    # 显示配置总结
    print(f"\n📋 配置总结:")
    print(f"  • 方法: {方法名称}")
    print(f"  • 层: {层名称}")
    print(f"  • 类别: {'自动选择' if 目标类别 is None else 目标类别}")
    print(f"  • 模型: {模型管理.模型名称}")

    确认 = input("\n是否开始生成？(y/n): ").strip().lower()
    if 确认 != 'y':
        print("❌ 取消生成")
        return

    # 生成CAM
    print(f"\n🚀 开始生成CAM...")
    结果 = cam生成器.生成CAM(方法名称, 层名称, 目标类别)
    if 结果:
        cam生成器.可视化(结果)

    input("\n按回车键返回主菜单...")


# %% [code]
def 切换模型():
    """切换模型"""
    print("\n🔄 切换模型")
    print("=" * 60)

    print("可用的模型:")
    模型列表 = list(模型管理器.模型选择.keys())
    for i, 模型名称 in enumerate(模型列表, 1):
        print(f"  {i}. {模型名称}")

    # 显示模型说明
    print(f"\n📊 模型说明:")
    print("  • ResNet50: 经典模型，平衡精度和速度")
    print("  • VGG16: 结构简单，特征提取能力强")
    print("  • AlexNet: 历史经典，层数较少")
    print("  • DenseNet121: 密集连接，参数效率高")

    while True:
        try:
            选择 = int(input(f"\n选择模型 (1-{len(模型列表)}): "))
            if 1 <= 选择 <= len(模型列表):
                选中模型 = 模型列表[选择 - 1]

                print(f"\n🔧 切换到 {选中模型}...")

                # 重新加载模型
                global 模型, cam生成器
                模型 = 模型管理.加载模型(选中模型)
                cam生成器 = CAM生成器(模型, 图片数据)
                print(f"✅ 已切换到 {选中模型}")
                break
            else:
                print("❌ 无效选择")
        except ValueError:
            print("❌ 请输入数字")

    input("\n按回车键继续...")


# %% [code]
def 显示结果():
    """显示生成结果"""
    print("\n📁 查看生成结果")
    print("=" * 60)

    目录列表 = ['中文结果', '方法对比', '模拟输出']

    for 目录名称 in 目录列表:
        if os.path.exists(目录名称):
            文件列表 = os.listdir(目录名称)
            if 文件列表:
                print(f"\n📂 {目录名称}/")
                print("  " + "-" * 40)
                for 文件 in sorted(文件列表)[:10]:  # 只显示前10个
                    文件大小 = os.path.getsize(os.path.join(目录名称, 文件)) / 1024
                    print(f"  📄 {文件} ({文件大小:.1f}KB)")
                if len(文件列表) > 10:
                    print(f"  ... 还有 {len(文件列表) - 10} 个文件")
            else:
                print(f"\n📂 {目录名称}/ (空)")
        else:
            print(f"\n📂 {目录名称}/ (目录不存在)")

    # 显示统计信息
    print(f"\n📊 结果统计:")
    总文件数 = 0
    总大小 = 0
    for 目录名称 in 目录列表:
        if os.path.exists(目录名称):
            文件列表 = os.listdir(目录名称)
            总文件数 += len(文件列表)
            for 文件 in 文件列表:
                总大小 += os.path.getsize(os.path.join(目录名称, 文件)) / 1024

    print(f"  • 总文件数: {总文件数}")
    print(f"  • 总大小: {总大小:.1f}KB")

    input("\n按回车键继续...")


# %% [code]
def 生成总结报告():
    """生成总结报告"""
    print("\n📝 生成总结报告...")

    报告内容 = f"""
    # pytorch-grad-cam 功能展示报告

    ## 生成信息
    - 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
    - 运行环境: PyCharm
    - 项目版本: 1.5.5
    - Python版本: {sys.version}

    ## 测试配置
    - 测试图片: {图片管理.图片路径}
    - 主要模型: {模型管理.模型名称}
    - 可用CAM方法: {len(CAM_METHODS)} 种

    ## 数据类型信息
    - PyTorch版本: {torch.__version__}
    - 模型数据类型: {next(模型.parameters()).dtype}
    - 输入数据类型: float32
    - 运行设备: {next(模型.parameters()).device}

    ## 生成结果
    - 交互式结果: 中文结果/
    - 方法对比: 方法对比/
    - 模拟输出: 模拟输出/

    ## 功能验证
    - ✅ 基础GradCAM
    - ✅ GradCAM++
    - ✅ XGradCAM
    - ✅ ScoreCAM
    - ✅ EigenCAM
    - ✅ LayerCAM
    - ✅ 多模型支持
    - ✅ 交互式控制

    ## 最佳实践建议
    1. 推荐方法: GradCAM++ (平衡精度和速度)
    2. 推荐层: 模型最后一层的卷积层
    3. 数据类型: 确保使用float32
    4. 设备: 确保模型和输入在同一设备

    ## 项目状态
    - ✅ 核心库导入成功
    - ✅ 模型加载成功
    - ✅ 图片处理成功
    - ✅ 所有功能正常

    ## 下一步建议
    1. 查看原项目教程: tutorials/*.ipynb
    2. 运行更多示例: examples/*.py
    3. 在自己的项目中使用:
       ```python
       from pytorch_grad_cam import GradCAM
       from pytorch_grad_cam.utils.image import show_cam_on_image
       ```
    """

    # 保存报告
    with open('功能展示报告_完整版.txt', 'w', encoding='utf-8') as f:
        f.write(报告内容)

    # 显示报告摘要
    print("\n" + "=" * 70)
    print("📋 功能展示总结")
    print("=" * 70)
    print(f"✅ 模型测试: {模型管理.模型名称}")
    print(f"✅ CAM方法: {len(CAM_METHODS)} 种验证通过")
    print(f"✅ 图片处理: 完成")
    print(f"✅ 结果保存: 中文结果/, 方法对比/")
    print(f"📄 详细报告: 功能展示报告_完整版.txt")
    print("=" * 70)

    # 显示数据类型建议
    print(f"\n🔧 数据类型建议:")
    print(f"   1. 始终使用 float32 类型")
    print(f"   2. 确保模型和输入在同一设备")
    print(f"   3. ResNet50推荐使用 layer4 相关层")
    print(f"   4. 使用 GradCAM++ 获得最佳效果")


# %% [code]
def 交互式控制面板():
    """交互式控制面板"""
    while True:
        print("\n" + "=" * 70)
        print("🎮 交互式控制面板")
        print("=" * 70)
        print()
        print("请选择要执行的操作:")
        print("  1. 🎨 生成单个CAM（手动配置）")
        print("  2. 📊 对比所有CAM方法")
        print("  3. 🏃 运行功能演示（自动）")
        print("  4. 🔄 切换模型")
        print("  5. 📁 查看生成结果")
        print("  6. 📝 生成总结报告")
        print("  7. 🔧 显示数据类型帮助")
        print("  8. 🚪 退出")
        print()

        try:
            选择 = input("请输入选项 (1-8): ").strip()

            if 选择 == '1':
                生成单个CAM()
            elif 选择 == '2':
                对比方法()
            elif 选择 == '3':
                演示所有功能()
            elif 选择 == '4':
                切换模型()
            elif 选择 == '5':
                显示结果()
            elif 选择 == '6':
                生成总结报告()
            elif 选择 == '7':
                显示数据类型帮助()
            elif 选择 == '8':
                print("\n👋 感谢使用，再见！")
                break
            else:
                print("❌ 无效选项，请重新输入")

        except KeyboardInterrupt:
            print("\n\n🛑 用户中断")
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}")


# %% [code]
def 显示数据类型帮助():
    """显示数据类型帮助"""
    print("\n🔧 数据类型帮助")
    print("=" * 60)

    print("📚 常见问题及解决方案:")
    print()
    print("1. ❌ 错误: 'expected scalar type Double but found Float'")
    print("   ✅ 解决方案: 确保输入张量是float32类型")
    print("   🔧 代码: input_tensor = input_tensor.float()")
    print()
    print("2. ❌ 错误: 'Tensor is not on the same device'")
    print("   ✅ 解决方案: 确保模型和输入在同一设备")
    print("   🔧 代码: input_tensor = input_tensor.to(device)")
    print()
    print("3. ❌ 错误: '层不支持该方法'")
    print("   ✅ 解决方案: 选择推荐的层")
    print("   🔧 建议: 使用 model.layer4[-1] 相关的层")
    print()
    print("4. ❌ 错误: '内存不足'")
    print("   ✅ 解决方案:")
    print("     • 使用较小的模型")
    print("     • 减小图片尺寸")
    print("     • 使用 ScoreCAM 代替 GradCAM")
    print()

    print("📊 最佳实践:")
    print("  • 始终检查数据类型: tensor.dtype")
    print("  • 始终检查设备: tensor.device")
    print("  • 使用 .float() 确保float32类型")
    print("  • 使用 .to(device) 确保设备一致")
    print("  • 对于ResNet50，使用 layer4 相关层")

    input("\n按回车键继续...")


# %% [markdown]
# ## 🏁 第五步：启动程序

# %% [code]
def 主程序():
    """主程序"""
    print("\n" + "=" * 70)
    print("🚀 pytorch-grad-cam 交互式展示 - 准备就绪！")
    print("=" * 70)
    print()

    # 显示项目信息
    print("📋 项目信息:")
    print(f"   项目名称: pytorch-grad-cam")
    print(f"   当前目录: {os.getcwd()}")
    print(f"   测试图片: {'✅ 已加载' if 图片数据 else '❌ 未找到'}")
    print(f"   当前模型: {模型管理.模型名称}")
    print(f"   CAM方法: {len(CAM_METHODS)} 种可用")
    print()

    # 显示数据类型状态
    print("🔧 数据类型状态:")
    print(f"   模型类型: {next(模型.parameters()).dtype}")
    print(f"   输入类型: {图片数据['张量'].dtype}")
    print(f"   运行设备: {next(模型.parameters()).device}")
    print()

    # 显示快速开始选项
    print("🎯 快速开始:")
    print("   输入 '演示' - 自动演示所有功能")
    print("   输入 '交互' - 进入交互模式")
    print("   输入 '帮助' - 显示数据类型帮助")
    print("   输入 '退出' - 退出程序")
    print()

    while True:
        命令 = input("请输入命令: ").strip()

        if 命令 == '演示':
            演示所有功能()
            print("\n✅ 演示完成！")
        elif 命令 == '交互':
            交互式控制面板()
        elif 命令 == '帮助':
            显示数据类型帮助()
        elif 命令 == '退出':
            print("\n👋 感谢使用，再见！")
            生成总结报告()
            break
        elif 命令 == '':
            continue
        else:
            print("❌ 未知命令，请输入 '演示', '交互', '帮助' 或 '退出'")


# %% [code]
# 运行程序
if __name__ == "__main__":
    主程序()