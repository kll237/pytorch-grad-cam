import os

IMG_EXTS = (".jpg", ".jpeg", ".png")

def count_images_in_dir(dir_path):
    count = 0
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                count += 1
    return count

def print_dataset_summary(root_dir, indent=0):
    name = os.path.basename(root_dir)
    img_count = count_images_in_dir(root_dir)

    if indent == 0:
        print(f"📁 {name}")
    else:
        print("  " * indent + f"|-- {name} ({img_count} images)")

    for item in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, item)
        if os.path.isdir(path):
            print_dataset_summary(path, indent + 1)

# 修改为你的测试集路径
DATASET_DIR = r"D:\rjqm\pytorch-grad-cam\real_test_data"

print("📊 测试集结构与图片统计：")
print_dataset_summary(DATASET_DIR)
