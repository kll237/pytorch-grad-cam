"""
数据集修复脚本
运行此脚本修复缺失的文件和结构
"""

import os
import json
import shutil

def fix_dataset():
    print("🔧 修复数据集...")

    # 1. 确保目录存在
    dirs_to_create = [
        'real_test_data',
        'real_test_data/images',
        'real_test_data/raw'
    ]

    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ 确保目录存在: {dir_path}")

    # 2. 检查labels.json
    labels_path = 'real_test_data/labels.json'
    if not os.path.exists(labels_path):
        print(f"❌ {labels_path} 不存在")

        # 尝试从原始数据生成
        raw_path = 'real_test_data/raw/tiny-imagenet-200'
        if os.path.exists(raw_path):
            print("尝试从原始数据生成labels.json...")
            generate_labels_from_raw(raw_path, 'real_test_data')
        else:
            print("无法生成labels.json，请手动创建")
            return False

    # 3. 生成class_mapping.json
    if os.path.exists(labels_path):
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels_data = json.load(f)

        class_mapping = {}
        for item in labels_data:
            class_id = item['class_id']
            class_name = item['class_name']
            if class_id not in class_mapping:
                class_mapping[class_id] = class_name

        mapping_path = 'real_test_data/class_mapping.json'
        with open(mapping_path, 'w', encoding='utf-8') as f:
            json.dump(class_mapping, f, ensure_ascii=False, indent=2)

        print(f"✅ 生成: {mapping_path}")

    # 4. 验证图片文件
    images_dir = 'real_test_data/images'
    if os.path.exists(images_dir):
        valid_images = []
        for class_dir in os.listdir(images_dir):
            class_path = os.path.join(images_dir, class_dir)
            if os.path.isdir(class_path):
                images = [f for f in os.listdir(class_path) 
                         if f.endswith(('.JPEG', '.jpg', '.jpeg', '.png'))]

                if images:
                    print(f"  {class_dir}: {len(images)} 张图片")
                    valid_images.extend([os.path.join(class_dir, img) 
                                        for img in images])
                else:
                    print(f"  ⚠️  {class_dir}: 无图片文件")

        print(f"总计: {len(valid_images)} 张有效图片")

    print("\n✅ 修复完成!")
    return True

def generate_labels_from_raw(raw_path, output_dir):
    """从原始数据生成labels.json"""
    try:
        # 读取WordNet映射
        wnid_to_words = {}
        words_file = os.path.join(raw_path, 'words.txt')

        if os.path.exists(words_file):
            with open(words_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if '\t' in line:
                        wnid, words = line.strip().split('\t', 1)
                        wnid_to_words[wnid] = words

        # 收集图片信息
        labels_data = []
        images_dir = os.path.join(output_dir, 'images')

        for class_dir in os.listdir(images_dir):
            class_path = os.path.join(images_dir, class_dir)
            if os.path.isdir(class_path):
                for img_file in os.listdir(class_path):
                    if img_file.endswith(('.JPEG', '.jpg', '.jpeg', '.png')):
                        labels_data.append({
                            'image_path': f'{class_dir}/{img_file}',
                            'class_id': class_dir,
                            'class_name': wnid_to_words.get(class_dir, class_dir)
                        })

        # 保存labels.json
        labels_path = os.path.join(output_dir, 'labels.json')
        with open(labels_path, 'w', encoding='utf-8') as f:
            json.dump(labels_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 生成: {labels_path} ({len(labels_data)} 条记录)")
        return True

    except Exception as e:
        print(f"❌ 生成labels.json失败: {e}")
        return False

if __name__ == '__main__':
    fix_dataset()
