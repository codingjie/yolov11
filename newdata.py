import os
import shutil
import random

# 设置数据集路径
jpeg_images_dir = "/root/ultralytics-main/datasets/data/train-voc/JPEGImages"
labels_dir = "/root/ultralytics-main/datasets/data/train-voc/labels"
train_dir = "/root/ultralytics-main/datasets/data/train-voc/JPEGImages/train"
val_dir = "/root/ultralytics-main/datasets/data/train-voc/JPEGImages/val"
test_dir = "/root/ultralytics-main/datasets/data/train-voc/JPEGImages/test"
train_labels_dir = "/root/ultralytics-main/datasets/data/train-voc/labels/train"
val_labels_dir = "/root/ultralytics-main/datasets/data/train-voc/labels/val"
test_labels_dir = "/root/ultralytics-main/datasets/data/train-voc/labels/test"

# 创建目标文件夹
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)
os.makedirs(train_labels_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)
os.makedirs(test_labels_dir, exist_ok=True)

# 获取所有图片和标签文件列表
image_files = [f for f in os.listdir(jpeg_images_dir) if f.endswith('.jpg')]
label_files = [f.replace('.jpg', '.txt') for f in image_files]
# 输出调试信息，检查文件是否获取正确
print(f"Found {len(image_files)} image files.")
print(f"Found {len(label_files)} label files.")

# 如果没有找到对应的图片或标签文件，抛出错误
if len(image_files) == 0 or len(label_files) == 0:
    raise ValueError(f"No image or label files found in {jpeg_images_dir} or {labels_dir}.")

# 随机打乱顺序
combined = list(zip(image_files, label_files))
random.shuffle(combined)
image_files, label_files = zip(*combined)

for i in range(len(image_files)):
    print(image_files[i],label_files[i])


# 划分训练集、验证集、测试集
val_images = image_files[:80]
val_labels = label_files[:80]
test_images = image_files[80:120]
test_labels = label_files[80:120]
train_images = image_files[120:]
train_labels = label_files[120:]

# 将文件复制到对应文件夹
def copy_files(image_files, label_files, image_dir, label_dir):
    for image, label in zip(image_files, label_files):
        # 复制图片文件
        shutil.copy(os.path.join(jpeg_images_dir, image), os.path.join(image_dir, image))
        # 复制标签文件
        shutil.copy(os.path.join(labels_dir, label), os.path.join(label_dir, label))

# 复制到训练集、验证集、测试集
copy_files(train_images, train_labels, train_dir, train_labels_dir)
copy_files(val_images, val_labels, val_dir, val_labels_dir)
copy_files(test_images, test_labels, test_dir, test_labels_dir)

print("数据集划分完成！")