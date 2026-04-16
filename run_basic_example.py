# run_basic_example_english.py
"""基础GradCAM示例（英文版，避免字体问题）"""

import torch
import torchvision
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

print("🎯 Running Basic GradCAM Example...")

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# 1. Load model
print("1. Loading ResNet50 model...")
model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
model.eval()

# 2. Load image
print("2. Loading test image...")
if not os.path.exists("test_image.jpg"):
    print("❌ Error: test_image.jpg not found!")
    print("Please place a test image in the root directory named test_image.jpg")
    exit(1)

image = Image.open("test_image.jpg").convert('RGB')
image = image.resize((224, 224))
print(f"   Image size: {image.size}")

# 3. Preprocess
print("3. Preprocessing image...")
preprocess = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
input_tensor = preprocess(image).unsqueeze(0)
print(f"   Input tensor shape: {input_tensor.shape}")

# 4. Create GradCAM
print("4. Creating GradCAM object...")
target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

# 5. Generate heatmap
print("5. Generating heatmap...")
targets = None  # Use highest confidence class
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
grayscale_cam = grayscale_cam[0, :]
print(f"   Heatmap shape: {grayscale_cam.shape}")
print(f"   Heatmap range: [{grayscale_cam.min():.3f}, {grayscale_cam.max():.3f}]")

# 6. Visualize
print("6. Visualizing results...")
rgb_img = np.array(image) / 255.0
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

# Create results directory
os.makedirs("results", exist_ok=True)

# 7. Save results
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(rgb_img)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(grayscale_cam, cmap='jet')
plt.title("Heatmap (Grayscale)")
plt.axis('off')
plt.colorbar()

plt.subplot(1, 3, 3)
plt.imshow(visualization)
plt.title("GradCAM Overlay")
plt.axis('off')

plt.tight_layout()
plt.savefig('results/basic_example_english.jpg', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Done!")
print(f"✅ Results saved to: results/basic_example_english.jpg")