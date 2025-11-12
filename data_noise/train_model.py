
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
import argparse
import sys
import subprocess
parser = argparse.ArgumentParser(description="输入参数示例")
parser.add_argument("--file_path", type=str, help="数据集路径")
parser.add_argument("--save_path", type=str, help="JSON文件路径")
args = parser.parse_args()
file_path=args.file_path
image_paths=[]
class_names = sorted(os.listdir(file_path))
class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
idx_to_class = {v: k for k, v in class_to_idx.items()}
for cls_name in class_names:
    cls_path = os.path.join(file_path, cls_name)
    if not os.path.isdir(cls_path):
        continue
    for img_name in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img_name)
        if os.path.isfile(img_path) and img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_paths.append(img_path)

# 通用代码

def extract_label(path):
    # print(f"Processing path: {path}")  # 调试输出
    return os.path.basename(os.path.dirname(path))

data = [{"image": path, "label": extract_label(path)} for path in image_paths]

from collections import Counter

label_counts = Counter(d["label"] for d in data)

data = [d for d in data if label_counts[d["label"]] >= 2]
# ------------------- 2. 编码标签为整数 -------------------
labels = sorted(set(d["label"] for d in data))
label2id = {label: idx for idx, label in enumerate(labels)}
id2label = {idx: label for label, idx in label2id.items()}
num_classes = len(labels)
for d in data:
    d["label"] = label2id[d["label"]]
# print(f"📊 数据集中共有 {len(label2id)} 个类别。")

# from collections import Counter

# # 统计每个类别的数量
# label_counts = Counter(d["label"] for d in data)

# # 打印每个类别及其图像数量
# print("各类别对应的图像数量：")
# for label_id, count in sorted(label_counts.items()):
#     label_name = id2label[label_id]
#     print(f"{label_name}: {count}")

# ------------------- 3. 数据划分 -------------------
train, val = train_test_split(data, test_size=0.2, stratify=[d["label"] for d in data], random_state=42)
# train, val = train_test_split(train_val, test_size=0.1111, stratify=[d["label"] for d in train_val], random_state=42)

# ------------------- 4. 自定义数据集类 -------------------
class ImageDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform or transforms.ToTensor()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]["image"]
        label = self.data[idx]["label"]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# ------------------- 5. 图像增强变换与 DataLoader -------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

train_loader = DataLoader(ImageDataset(train, transform), batch_size=32, shuffle=True)
val_loader   = DataLoader(ImageDataset(val, transform), batch_size=32)
# test_loader  = DataLoader(ImageDataset(test, transform), batch_size=32)

# ------------------- 6. 构建 ResNet 模型 -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from torchvision.models import resnet50, ResNet50_Weights,resnet18,ResNet18_Weights
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
# model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# ------------------- 7. 训练设置 -------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
epochs = 10
print("开始训练")
# ------------------- 8. 训练与验证 -------------------
for epoch in range(epochs):
    model.train()
    train_loss, train_correct = 0.0, 0
    print(f"\nEpoch {epoch+1}/{epochs}")
    # for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
    acc = train_correct / len(train_loader.dataset)
    print(f"[Train] Epoch {epoch+1}, Loss: {train_loss:.4f}, Acc: {acc:.4f}")

    model.eval()
    val_correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            val_correct += (outputs.argmax(1) == labels).sum().item()
    val_acc = val_correct / len(val_loader.dataset)
    print(f"[Val]   Epoch {epoch+1}, Acc: {val_acc:.4f}")



save_dict = {
    'model_state_dict': model.state_dict(),
    # 'x_train': x_train,   # torch.Tensor 类型
    # 'y_train': y_train,   # torch.Tensor 类型
}

torch.save(save_dict, args.save_path)
