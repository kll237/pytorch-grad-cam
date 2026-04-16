### 🐾 PyTorch-Grad-CAM 动物与医学影像全功能可解释性展示系统

## 一、项目简介
本项目基于 PyTorch 与 pytorch-grad-cam，构建了一个 面向动物图像与医学影像的模型可解释性（XAI）实验与展示系统。

项目系统性地实现并对比了多种 CAM（Class Activation Map）方法，并支持：
- 多种 CAM 方法横向对比
- 不同卷积层 CAM（感受野 / 语义演化分析）
- 不同模型 CAM 对比
- 批量测试与统计分析
- 动物图像、视频帧与医学影像（3D 切片模拟）统一分析
- Notebook 交互式展示 + Python 脚本完整流程

📌 适用场景
- 深度学习可解释性（XAI）课程实验
- 医学影像 / 生物视觉方向的可视化分析
- pytorch-grad-cam 功能完整演示工程
- 本科 / 硕士课程设计或毕业设计组成部分

## 二、项目整体效果展示（Overview）

下图展示了在 同一图像、同一模型、同一卷积层 条件下， 不同 CAM 方法对模型判别区域的可视化对比效果。

📌 用于快速回答：这个项目是做什么的



![多CAM方法对比（熊猫）](https://space.coze.cn/s/USaOMepduhE/?width_height=2489x1373)
                            多CAM方法对比（熊猫）

## 三、项目结构与核心文件
```
.
├── Showcase_All_Functions.ipynb  # 交互式 Notebook（UI + 可视化）
├── interactive_showcase.py       # 核心功能脚本（完整 CAM 系统）
├── xsjj/                         # 测试数据集
├── 结果/                         # 自动生成实验结果
├── 自定义测试/                   # 用户自定义输出
└── README.md
```

1️⃣ **Showcase_All_Functions.ipynb（交互展示）**
- 图像选择
- CAM 方法选择
- 类别 ID 控制
- 一键运行 CAM
- 多 CAM 方法对比
- 不同卷积层 CAM 对比


![交互式Notebook界面](https://space.coze.cn/s/M_KLBiAHxew/?width_height=2559x1533)
交互式Notebook界面

2️⃣ **interactive_showcase.py（核心逻辑）**
实现：
- CAM 方法封装
- 模型与数据管理
- 批量 CAM 生成
- 可视化与保存
- 控制台交互流程


![Python脚本运行效果](https://space.coze.cn/s/VOpoPHQwJgk/?width_height=2559x1527)
python脚本运行效果

## 四、核心功能与实验结果

4.1 **多 CAM 方法对比（横向分析）**
在同一条件下对比多种 CAM 方法，观察关注区域差异。

![多CAM方法对比（熊猫）](https://space.coze.cn/s/USaOMepduhE/?width_height=2489x1373)
多CAM方法对比（熊猫）
![多CAM方法对比（风景）](https://space.coze.cn/s/TUcJIIhg4pY/?width_height=2489x1373)
多CAM方法对比（风景）

📌 意义
- 验证解释一致性
- 避免单一 CAM 方法偏差

4.2 **不同卷积层 CAM 对比（感受野分析）**
展示特征从 低层纹理 → 高层语义 的演化过程。

![不同卷积层CAM感受野分析（鬃狮蜥）](https://space.coze.cn/s/RK6K0DT19ws/?width_height=2489x1373)
不同卷积层CAM感受野分析（鬃狮蜥）
![不同卷积层CAM感受野分析（孔雀）](https://space.coze.cn/s/SSsstaYOlgw/?width_height=2489x1373)
不同卷积层CAM感受野分析（孔雀）

📌 医学意义
- 判断模型是否真正关注病灶
- 分析潜在背景干扰风险

4.3 **动物与医学影像的跨领域分析**
- 动物图像：结构清晰，用于稳定性验证
- 医学影像（CT 切片模拟）：灰度、高对比

![医学影像CAM分析](https://space.coze.cn/s/PIHRGnYQWao/?width_height=2489x1373)
医学影像CAM分析
![医学影像多CAM对比](https://space.coze.cn/s/N8d8GrP7S48/?width_height=2406x900)
医学影像多CAM对比

## 五、扩展实验与鲁棒性分析

### 运动模糊图像 CAM 分析

![运动模糊图片CAM分析](https://space.coze.cn/s/JNM02KYIvYo/?width_height=1614x1083)

### 不同动物类别关注点对比

![动物类别关注点对比](https://space.coze.cn/s/IaBRdNggr_c/?width_height=1449x1158)

📌 用于展示模型解释在复杂场景下的稳定性

## 六、运行方式
```bash
jupyter lab # 打开 Showcase_All_Functions.ipynb
python interactive_showcase.py
```

## 七、依赖环境
```bash
pip install torch torchvision
pip install pytorch-grad-cam
pip install opencv-python pillow matplotlib numpy ipywidgets
```

## 八、项目总结
项目构建了一个 多方法、多层次、多模型的 CAM 可解释性分析框架， 并通过动物与医学影像实验验证了模型解释结果的有效性与局限性。