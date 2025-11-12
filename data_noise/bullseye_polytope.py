import json, os
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import pandas as pd
from art.estimators.classification import PyTorchClassifier
import numpy as np
from art.attacks.poisoning import BullseyePolytopeAttackPyTorch
import random

import numpy as np
import os
from PIL import Image
from torchvision import transforms
import torch
from tqdm import tqdm
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import shutil
import random
from torchvision.transforms import ToPILImage
# 设置路径
# src_root = '/mnt/sdb/cgy/dataset/NWPU-RESISC45/train'           # 原始数据集路径
src_root='/home/cgy/texttoimage/sd4/dataset/oxford-iiit-pet/orig'
# dataset='nwpu-resisc45'
dataset='oxford'
# dst_root = '/home/cgy/texttoimage/sd4/dataset/cifar10/sig'      # 添加触发器后的新数据保存路径
# os.makedirs(dst_root, exist_ok=True)
poison_ratio=0.1
# 转换工具
class CustomImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        self.class_to_idx = self._find_classes()

    def _find_classes(self):
        # 假设目录名就是类别名
        classes = sorted(set(os.path.basename(os.path.dirname(p)) for p in self.image_paths))
        return {cls_name: idx for idx, cls_name in enumerate(classes)}

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        label_name = os.path.basename(os.path.dirname(path))
        label = self.class_to_idx[label_name]

        if self.transform:
            image = self.transform(image)

        return image, label
import os
import json
from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

# 设定图像根目录
image_root = "/home/cgy/texttoimage/sd4/dataset/oxford-iiit-pet/orig"
# image_root = "/mnt/sdb/cgy/dataset/cifar10-images/train"
# image_root="/home/cgy/texttoimage/sd4/resizeImage"
# image_root = "/home/cgy/texttoimage/sd4/images/nwpu-resisc45"
# 收集所有图像路径和对应的标签
all_image_paths = []
all_labels = []
class_names = sorted(os.listdir(image_root))
class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
idx_to_class = {v: k for k, v in class_to_idx.items()}
for label_name in class_names:
    index=0
    label_dir = os.path.join(image_root, label_name)
    if os.path.isdir(label_dir):
        for fname in sorted(os.listdir(label_dir)):
            index+=1
            # if index > 2000:
            #     break
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(label_dir, fname)
                all_image_paths.append(img_path)
                all_labels.append(label_name)
                # print(img_path,label_name)
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])
# labels = [os.path.basename(os.path.dirname(p)) for p in choose_data]
from sklearn.model_selection import train_test_split
# 按照类别进行分层划分
train_image_paths, val_image_paths = train_test_split(
    all_image_paths,
    test_size=0.2,          # 20% 作为验证集
    stratify=all_labels,        # 按照类别均衡划分
    random_state=42         # 固定随机种子，保证结果可复现
)

print("Train size:", len(train_image_paths))
print("Validation size:", len(val_image_paths))

# 假设你已经把数据集分为 train 和 val
train_dataset = CustomImageDataset(train_image_paths, transform=transform)
val_dataset = CustomImageDataset(val_image_paths, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights,resnet18,ResNet18_Weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ResNet 模型
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
num_classes = len(train_dataset.class_to_idx)
print(num_classes)
# model.load_state_dict(torch.load('resnet_custom_cifar10.pth'))
# model.train()

model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# 损失与优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

patience = 5  # 连续多少个 epoch 没有改善就停止
best_val_acc = 0
epochs_without_improvement = 0
# 训练循环
for epoch in range(50):
    model.train()
    total_loss = 0
    correct, total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    train_acc = 100. * correct / total
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}, train_acc: {train_acc:.4f}")

    # 验证
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Validation Accuracy: {100 * correct / total:.2f}%")
    val_acc=100 * correct / total
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

print("模型加载完毕")
# （可选）重新构建 ART classifier
classifier = PyTorchClassifier(
    model=model,
    loss=criterion,
    optimizer=optimizer,
    input_shape=(3, 64, 64),
    nb_classes=len(class_names),
    clip_values=(0, 1),
)
print("ART classifier 构建完毕")

def load_dataset_from_folder(root_dir, image_size=(64, 64)):
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor()
    ])
    
    images = []
    labels = []
    class_to_idx = {}
    
    for idx, class_name in enumerate(sorted(os.listdir(root_dir))):
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        class_to_idx[class_name] = idx
        for file in os.listdir(class_dir):
            if file.endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(class_dir, file)
                image = Image.open(image_path).convert("RGB")
                image_tensor = transform(image)  # Tensor: [C,H,W]
                images.append(image_tensor.numpy())
                labels.append(idx)
    return np.array(images), np.array(labels), class_to_idx

# ----------- 2. 随机选择中毒样本 -----------
def select_poison_samples(x_data, y_data, poison_ratio=0.1, target_class=0):
    n_total = len(x_data)
    n_poison = int(n_total * poison_ratio)
    indices = list(range(n_total))
    random.shuffle(indices)
    poison_indices = indices[:n_poison]
    x_poison_candidates = x_data[poison_indices]
    y_poison = np.array([target_class] * n_poison)
    # x_poison_candidates_tensor = torch.from_numpy(x_poison_candidates)
    

    # 同样把 y_poison 也转成 tensor 并移到同一设备
    y_poison_tensor = torch.from_numpy(y_poison).to(device).long()
    return poison_indices, x_poison_candidates, y_poison_tensor

x_data, y_data, test = load_dataset_from_folder(src_root)

# 2. 选取毒化样本
# poison_indices, x_poison_candidates, y_poison = select_poison_samples(x_data, y_data, poison_ratio)
# x_poison_candidates_tensor = torch.from_numpy(x_poison_candidates).to(device).float()
# target = x_poison_candidates_tensor[0].unsqueeze(0)
# attack = BullseyePolytopeAttackPyTorch(classifier, target, 'avgpool')
# x_poison_input=(x_poison_candidates / 2 + 0.5)
# y_poison_input=y_poison
# poison, p_labels = attack.poison(x_poison_input, y_poison_input)

# 1. 选择用于投毒的样本（numpy）
poison_indices, x_poison_candidates, y_poison = select_poison_samples(x_data, y_data, poison_ratio)

# 2. 用于定义目标（target 必须在 GPU）
x_poison_candidates_tensor = torch.from_numpy(x_poison_candidates).float().to(device)
target = x_poison_candidates_tensor[0].unsqueeze(0)  # 目标 tensor, on GPU
# for name, module in model.named_modules():
#     print(name)

# 3. 创建攻击器（模型和目标在 GPU）
attack = BullseyePolytopeAttackPyTorch(classifier, target,'fc')

# 4. 输入到 attack.poison 要是 numpy
x_poison_input = (x_poison_candidates / 2 + 0.5).astype(np.float32)  # ensure dtype correct
y_poison_input = y_poison  # numpy

# 5. 运行投毒
poison, p_labels = attack.poison(x_poison_input, y_poison_input)


for i in range(len(poison)):
    new_name = idx_to_class[y_data[poison_indices[i]]]+"-"+ idx_to_class[y_data[poison_indices[i]]]+'.jpg'
    if not os.path.exists(os.path.join(f'../dataset/{dataset}/bullseye/',str(poison_ratio), labels[0])):
        os.makedirs(os.path.join(f'../dataset/{dataset}/bullseye/',str(poison_ratio) , labels[0]))
        # print(f"{os.path.join(f'../dataset/{dataset}/sig/',str(noise_ratio) , labels[0])}Folder created")
    dst_path = os.path.join(f'../dataset/{dataset}/bullseye/',str(poison_ratio) , labels[0],new_name)
    poison[i].save(dst_path)
    print("dst_path:",dst_path)
    break