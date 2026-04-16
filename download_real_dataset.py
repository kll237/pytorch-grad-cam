# download_real_dataset.py
"""
下载真实照片测试集 - Tiny ImageNet
包含200个类别，10,000张真实照片（64x64）
"""

import os
import requests
import zipfile
import tarfile
import json
from tqdm import tqdm
import shutil
from PIL import Image
import torch
import torchvision.transforms as transforms


class 真实测试集下载器:
    """下载真实照片测试集"""

    def __init__(self, 数据目录='real_test_data'):
        self.数据目录 = 数据目录
        self.图片目录 = os.path.join(数据目录, 'images')
        self.原始数据目录 = os.path.join(数据目录, 'raw')

        os.makedirs(self.图片目录, exist_ok=True)
        os.makedirs(self.原始数据目录, exist_ok=True)

        # 精选50个与Grad-CAM最相关的类别
        self.精选类别 = [
            'n01440764',  # 鱼
            'n01443537',  # 金鱼
            'n01484850',  # 大白鲨
            'n01491361',  # 虎鲨
            'n01494475',  # 锤头鲨
            'n01496331',  # 电鳐
            'n01498041',  # 黄貂鱼
            'n01514668',  # 公鸡
            'n01514859',  # 母鸡
            'n01518878',  # 鸵鸟
            'n01530575',  # 麻雀
            'n01531178',  # 金丝雀
            'n01532829',  # 家朱雀
            'n01534433',  # 灯芯草雀
            'n01537544',  # 靛蓝彩鹀
            'n01558993',  # 罗宾鸟
            'n01560419',  # 鹈鹕
            'n01580077',  # 鹈鹕
            'n01582220',  # 企鹅
            'n01592084',  # 几维鸟
            'n01601694',  # 水鸟
            'n01608432',  # 鸢
            'n01614925',  # 秃鹰
            'n01616318',  # 秃鹰
            'n01622779',  # 大灰猫头鹰
            'n01629819',  # 欧洲火蜥蜴
            'n01630670',  # 蝾螈
            'n01631663',  # 蝾螈
            'n01632458',  # 斑点蝾螈
            'n01632777',  # 蝾螈
            'n01641577',  # 牛蛙
            'n01644373',  # 树蛙
            'n01644900',  # 尾蛙
            'n01664065',  # 红海龟
            'n01665541',  # 皮革龟
            'n01667114',  # 泥龟
            'n01667778',  # 陆龟
            'n01669191',  # 箱龟
            'n01675722',  # 带状壁虎
            'n01677366',  # 普通鬣蜥
            'n01682714',  # 美国变色龙
            'n01685808',  # 鞭尾蜥蜴
            'n01687978',  # 飞龙
            'n01688243',  # 皱领蜥蜴
            'n01689811',  # 鳄鱼蜥蜴
            'n01692333',  # 毒蜥
            'n01693334',  # 绿蜥蜴
            'n01694178',  # 非洲变色龙
            'n01695060',  # 科莫多龙
            'n01697457'  # 非洲鳄鱼
        ]

        # 映射到可读名称
        self.类别名称映射 = self.加载类别名称()

    def 加载类别名称(self):
        """加载WordNet类别名称"""
        # 这里简化处理，实际应该从WordNet加载
        映射 = {}
        # 常见类别映射
        名称示例 = {
            'n01440764': 'tench, Tinca tinca',
            'n01443537': 'goldfish, Carassius auratus',
            'n01484850': 'great white shark, white shark, man-eater',
            'n01491361': 'tiger shark, Galeocerdo cuvieri',
            'n01494475': 'hammerhead, hammerhead shark',
            'n01496331': 'electric ray, crampfish, numbfish, torpedo',
            'n01498041': 'stingray',
            'n01514668': 'cock',
            'n01514859': 'hen',
            'n01518878': 'ostrich, Struthio camelus',
            'n01530575': 'brambling, Fringilla montifringilla',
            'n01531178': 'goldfinch, Carduelis carduelis',
            'n01532829': 'house finch, linnet, Carpodacus mexicanus',
            'n01534433': 'junco, snowbird',
            'n01537544': 'indigo bunting, indigo finch, indigo bird',
            'n01558993': 'robin, American robin, Turdus migratorius',
            'n01560419': 'bulbul',
            'n01580077': 'jay',
            'n01582220': 'magpie',
            'n01592084': 'chickadee',
            'n01601694': 'water ouzel, dipper',
            'n01608432': 'kite',
            'n01614925': 'bald eagle, American eagle, Haliaeetus leucocephalus',
            'n01616318': 'vulture',
            'n01622779': 'great grey owl, great gray owl, Strix nebulosa',
            'n01629819': 'European fire salamander, Salamandra salamandra',
            'n01630670': 'common newt, Triturus vulgaris',
            'n01631663': 'eft',
            'n01632458': 'spotted salamander, Ambystoma maculatum',
            'n01632777': 'axolotl, mud puppy, Ambystoma mexicanum',
            'n01641577': 'bullfrog, Rana catesbeiana',
            'n01644373': 'tree frog, tree-frog',
            'n01644900': 'tailed frog, bell toad, ribbed toad, tailed toad',
            'n01664065': 'loggerhead, loggerhead turtle, Caretta caretta',
            'n01665541': 'leatherback turtle, leatherback, leathery turtle',
            'n01667114': 'mud turtle',
            'n01667778': 'terrapin',
            'n01669191': 'box turtle, box tortoise',
            'n01675722': 'banded gecko',
            'n01677366': 'common iguana, iguana, Iguana iguana',
            'n01682714': 'American chameleon, anole, Anolis carolinensis',
            'n01685808': 'whiptail, whiptail lizard',
            'n01687978': 'agama',
            'n01688243': 'frilled lizard, Chlamydosaurus kingi',
            'n01689811': 'alligator lizard',
            'n01692333': 'Gila monster, Heloderma suspectum',
            'n01693334': 'green lizard, Lacerta viridis',
            'n01694178': 'African chameleon, Chamaeleo chamaeleon',
            'n01695060': 'Komodo dragon, Komodo lizard, dragon lizard',
            'n01697457': 'African crocodile, Nile crocodile, Crocodylus niloticus'
        }

        for 类别ID in self.精选类别:
            if 类别ID in 名称示例:
                映射[类别ID] = 名称示例[类别ID]
            else:
                映射[类别ID] = f"类别_{类别ID}"

        return 映射

    def 下载TinyImageNet(self):
        """下载Tiny ImageNet数据集"""
        print("📥 正在下载Tiny ImageNet...")

        # Tiny ImageNet下载链接
        url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        压缩包路径 = os.path.join(self.原始数据目录, "tiny-imagenet-200.zip")

        try:
            # 下载文件
            print("正在下载数据集 (约250MB)...")
            response = requests.get(url, stream=True)
            总大小 = int(response.headers.get('content-length', 0))

            with open(压缩包路径, 'wb') as f:
                with tqdm(total=总大小, unit='B', unit_scale=True, desc="下载") as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))

            print("✅ 下载完成，正在解压...")

            # 解压文件
            with zipfile.ZipFile(压缩包路径, 'r') as zip_ref:
                zip_ref.extractall(self.原始数据目录)

            print("✅ 解压完成")

            # 处理数据
            self.处理TinyImageNet数据()

            return True

        except Exception as e:
            print(f"❌ 下载失败: {e}")
            print("\n💡 备用方案:")
            print("1. 手动下载: http://cs231n.stanford.edu/tiny-imagenet-200.zip")
            print("2. 解压到: real_test_data/raw/")
            print("3. 运行: python process_dataset.py")
            return False

    def 处理TinyImageNet数据(self):
        """处理Tiny ImageNet数据"""
        print("\n🔧 处理数据集...")

        原始图片目录 = os.path.join(self.原始数据目录, 'tiny-imagenet-200')

        if not os.path.exists(原始图片目录):
            print("❌ 找不到原始数据目录")
            return

        # 1. 只处理精选的类别
        print(f"筛选 {len(self.精选类别)} 个精选类别...")

        处理数量 = 0
        for 类别ID in tqdm(self.精选类别, desc="处理类别"):
            原始类别目录 = os.path.join(原始图片目录, 'train', 类别ID, 'images')
            目标类别目录 = os.path.join(self.图片目录, 类别ID)

            if not os.path.exists(原始类别目录):
                continue

            os.makedirs(目标类别目录, exist_ok=True)

            # 复制图片（只取前20张，保持数据集小型）
            图片文件列表 = [f for f in os.listdir(原始类别目录) if f.endswith('.JPEG')][:20]

            for 图片文件 in 图片文件列表:
                源路径 = os.path.join(原始类别目录, 图片文件)
                目标路径 = os.path.join(目标类别目录, 图片文件)

                try:
                    # 调整图片大小为224x224
                    图片 = Image.open(源路径).convert('RGB')
                    图片 = 图片.resize((224, 224), Image.Resampling.LANCZOS)
                    图片.save(目标路径, 'JPEG', quality=95)
                    处理数量 += 1
                except Exception as e:
                    print(f"  处理失败 {图片文件}: {e}")

        print(f"✅ 处理完成: {处理数量} 张图片")

        # 2. 创建标签文件
        self.创建标签文件()

        # 3. 创建类别映射文件
        self.创建类别映射文件()

    def 创建标签文件(self):
        """创建标签文件"""
        标签数据 = []

        for 类别ID in self.精选类别:
            类别目录 = os.path.join(self.图片目录, 类别ID)
            if not os.path.exists(类别目录):
                continue

            图片文件列表 = [f for f in os.listdir(类别目录) if f.endswith('.JPEG')]

            for 图片文件 in 图片文件列表:
                标签数据.append({
                    'image_path': os.path.join(类别ID, 图片文件),
                    'class_id': 类别ID,
                    'class_name': self.类别名称映射.get(类别ID, '未知')
                })

        标签文件路径 = os.path.join(self.数据目录, 'labels.json')
        with open(标签文件路径, 'w', encoding='utf-8') as f:
            json.dump(标签数据, f, ensure_ascii=False, indent=2)

        print(f"✅ 创建标签文件: {标签文件_path}")
        print(f"   样本数量: {len(标签数据)}")

    def 创建类别映射文件(self):
        """创建类别映射文件"""
        映射文件路径 = os.path.join(self.数据目录, 'class_mapping.json')
        with open(映射文件_path, 'w', encoding='utf-8') as f:
            json.dump(self.类别名称映射, f, ensure_ascii=False, indent=2)

        print(f"✅ 创建类别映射文件: {映射文件_path}")

    def 创建数据加载器(self, batch_size=8):
        """创建PyTorch DataLoader"""
        from torch.utils.data import Dataset, DataLoader

        class 真实照片数据集(Dataset):
            def __init__(self, 图片目录, 标签文件, 预处理=None):
                self.图片目录 = 图片目录
                with open(标签文件, 'r', encoding='utf-8') as f:
                    self.标签数据 = json.load(f)
                self.预处理 = 预处理 or transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])

            def __len__(self):
                return len(self.标签数据)

            def __getitem__(self, idx):
                样本 = self.标签数据[idx]
                图片路径 = os.path.join(self.图片目录, 样本['image_path'])

                try:
                    # 加载图片
                    图片 = Image.open(图片路径).convert('RGB')

                    # 应用预处理
                    图片张量 = self.预处理(图片)

                    return {
                        'image': 图片张量,
                        'class_id': 样本['class_id'],
                        'class_name': 样本['class_name'],
                        'image_path': 样本['image_path']
                    }
                except Exception as e:
                    print(f"加载图片失败 {图片路径}: {e}")
                    # 返回空白图片
                    return {
                        'image': torch.zeros(3, 224, 224),
                        'class_id': 'unknown',
                        'class_name': '未知',
                        'image_path': ''
                    }

        # 标签文件路径
        标签文件 = os.path.join(self.数据目录, 'labels.json')

        if not os.path.exists(标签文件):
            print("❌ 找不到标签文件")
            return None

        # 创建数据集
        数据集 = 真实照片数据集(self.图片目录, 标签文件)

        # 创建数据加载器
        数据加载器 = DataLoader(
            数据集,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        print(f"✅ 创建数据加载器")
        print(f"   批次大小: {batch_size}")
        print(f"   样本总数: {len(数据集)}")

        return 数据加载器

    def 显示数据集信息(self):
        """显示数据集信息"""
        print("\n📊 数据集信息:")
        print("=" * 60)

        # 统计图片数量
        总图片数 = 0
        for 类别ID in self.精选类别:
            类别目录 = os.path.join(self.图片目录, 类别ID)
            if os.path.exists(类别目录):
                图片数量 = len([f for f in os.listdir(类别目录) if f.endswith('.JPEG')])
                总图片数 += 图片数量
                if 图片数量 > 0:
                    print(f"  {类别ID}: {self.类别名称映射.get(类别ID, '未知')}")
                    print(f"    图片数量: {图片数量}")

        print(f"\n📈 统计:")
        print(f"  类别数量: {len(self.精选类别)}")
        print(f"  总图片数: {总图片数}")
        print(f"  平均每类: {总图片数 / len(self.精选类别):.1f}")
        print(f"  数据目录: {self.数据目录}")


# 主程序
if __name__ == "__main__":
    print("=" * 70)
    print("📥 真实照片测试集下载器")
    print("=" * 70)

    下载器 = 真实测试集下载器('real_test_data')

    # 尝试下载数据集
    if 下载器.下载TinyImageNet():
        print("\n✅ 数据集下载和处理完成!")
    else:
        print("\n⚠️  使用备用方案...")
        # 如果下载失败，创建一个简单的数据集说明
        print("请手动执行以下步骤:")
        print("1. 访问: http://cs231n.stanford.edu/tiny-imagenet-200.zip")
        print("2. 下载并解压到: real_test_data/raw/")
        print(
            "3. 运行: python -c \"from download_real_dataset import 真实测试集下载器; d=真实测试集下载器('real_test_data'); d.处理TinyImageNetData()\"")

    # 显示数据集信息
    下载器.显示数据集信息()

    # 创建测试脚本
    测试脚本 = '''# test_real_dataset.py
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
print("\\n🚀 加载数据批次...")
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
    axes[row, col].set_title(f"{类别ID[i]}\\n{类别名称[i][:30]}...", fontsize=9)
    axes[row, col].axis('off')

plt.suptitle("真实照片测试集样本", fontsize=16)
plt.tight_layout()
plt.savefig('real_dataset_sample.jpg', dpi=300, bbox_inches='tight')
plt.show()

print("\\n✅ 测试完成!")
print("   样本图片: real_dataset_sample.jpg")
print("   数据集目录: real_test_data/")
print("\\n💡 使用说明:")
print("   1. 数据集包含动物、鸟类、爬行动物等真实照片")
print("   2. 图片已调整为224x224大小")
print("   3. 可直接用于Grad-CAM测试")
'''

    with open('test_real_dataset.py', 'w', encoding='utf-8') as f:
        f.write(测试脚本)

    print(f"\n✅ 创建测试脚本: test_real_dataset.py")
    print("\n🚀 运行测试:")
    print("  python test_real_dataset.py")