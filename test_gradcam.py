# test_gradcam.py
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import torch
import torchvision
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

print("pytorch-grad-cam 导入成功！")

# 测试代码
# 1. 加载预训练模型
model = torchvision.models.resnet50(pretrained=True)
model.eval()

# 2. 加载测试图片
image_path = "test_image.jpg"
image = Image.open(image_path).convert('RGB')
image = image.resize((224, 224))

# 3. 预处理
preprocess = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
input_tensor = preprocess(image).unsqueeze(0)

# 4. 选择目标层
target_layers = [model.layer4[-1]]

# 5. 创建 GradCAM 对象
cam = GradCAM(model=model, target_layers=target_layers)

# 6. 生成热力图
targets = [ClassifierOutputTarget(281)]  # 281 是 "tabby cat" 类别
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

# 7. 可视化
rgb_img = np.array(image) / 255.0
grayscale_cam = grayscale_cam[0, :]
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

# 8. 保存结果
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(rgb_img)
plt.title('原始图像')

plt.subplot(1, 2, 2)
plt.imshow(visualization)
plt.title('GradCAM 热力图')

plt.savefig('results/gradcam_test.jpg')
plt.show()

print("GradCAM 测试完成！结果已保存到 results/gradcam_test.jpg")