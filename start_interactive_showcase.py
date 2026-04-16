# start_interactive_showcase.py
"""启动交互式展示"""

import os
import subprocess
import webbrowser
import time

print("🚀 启动 pytorch-grad-cam 交互式展示...")
print("=" * 60)

# 检查依赖
required_packages = ['torch', 'torchvision', 'matplotlib', 'ipywidgets']

for package in required_packages:
    try:
        __import__(package)
        print(f"✅ {package:15} 已安装")
    except ImportError:
        print(f"❌ {package:15} 未安装")
        print(f"   安装命令: pip install {package}")

# 检查测试图片
test_image = "test_image.jpg"
if os.path.exists(test_image):
    print(f"✅ 测试图片: {test_image} 存在")
else:
    print(f"❌ 测试图片: {test_image} 不存在")
    print("请将测试图片放在项目根目录并命名为 test_image.jpg")

# 启动JupyterLab
print("\n🌐 正在启动JupyterLab...")
print("将在浏览器中打开交互式展示界面")
print("如果浏览器没有自动打开，请访问: http://localhost:8888")

# 启动JupyterLab
try:
    # 在后台启动JupyterLab
    jupyter_process = subprocess.Popen(
        ["jupyter", "lab", "--no-browser"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    # 等待服务器启动
    time.sleep(3)

    # 尝试打开浏览器
    webbrowser.open("http://localhost:8888")

    print("\n✅ JupyterLab已启动！")
    print("📋 操作指南:")
    print("1. 在浏览器中创建新的Notebook")
    print("2. 复制 interactive_showcase.ipynb 中的内容")
    print("3. 按顺序运行单元格")
    print("\n🛑 停止服务: 按 Ctrl+C")

    # 等待用户中断
    jupyter_process.wait()

except KeyboardInterrupt:
    print("\n🛑 正在停止JupyterLab...")
    jupyter_process.terminate()
    print("✅ 服务已停止")
except Exception as e:
    print(f"❌ 启动失败: {e}")