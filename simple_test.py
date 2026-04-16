# simple_test.py
try:
    from pytorch_grad_cam import GradCAM

    print("✅ pytorch-grad-cam 导入成功！")
    print("✅ 安装完成，可以开始使用！")

    # 测试其他关键模块
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    print("✅ 所有关键模块导入成功！")

except ImportError as e:
    print(f"❌ 导入失败: {e}")
except Exception as e:
    print(f"❌ 其他错误: {e}")