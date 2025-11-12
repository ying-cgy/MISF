import os
import random
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import argparse
import numpy as np
class CustomImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        self.class_to_idx = self._find_classes()

    def _find_classes(self):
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

parser = argparse.ArgumentParser()
parser.add_argument("--primary_root", type=str)
parser.add_argument("--additional_root", type=str)
parser.add_argument("--model_path", type=str)
args = parser.parse_args()
primary_root=args.primary_root
additional_root=args.additional_root
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
primary_image_paths = []
primary_labels = []
for label_name in os.listdir(primary_root):
    label_dir = os.path.join(primary_root, label_name)
    if os.path.isdir(label_dir):
        for fname in os.listdir(label_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(label_dir, fname)
                primary_image_paths.append(img_path)
                primary_labels.append(label_name)
# choose the clean samples    
clean_image_paths = []
clean_labels = []
clean_ratio = 0.3

for label_name in os.listdir(additional_root):
    label_dir = os.path.join(additional_root, label_name)
    if not os.path.isdir(label_dir):
        continue
    for fname in os.listdir(label_dir):
        if not fname.endswith((".png", ".jpg", ".jpeg")):
            continue
        a, _ = fname.split("-")[0], fname.split("-")[1]
        if a == label_name: 
            img_path = os.path.join(label_dir, fname)
            clean_image_paths.append(img_path)
            clean_labels.append(label_name)

selected_clean_paths, _, selected_clean_labels, _ = train_test_split(
    clean_image_paths, clean_labels,
    train_size=clean_ratio,
    stratify=clean_labels,
    random_state=42
)
all_train_paths = primary_image_paths + selected_clean_paths
all_train_labels = primary_labels + selected_clean_labels
train_image_paths, val_image_paths = train_test_split(
    all_train_paths,
    test_size=0.2,
    stratify=all_train_labels,
    random_state=42
)

print("Train size:", len(train_image_paths))
print("Validation size:", len(val_image_paths))

train_dataset = CustomImageDataset(train_image_paths, transform=transform)
val_dataset = CustomImageDataset(val_image_paths, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=8, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=128, num_workers=4, pin_memory=True)

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights,resnet18,ResNet18_Weights
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42) 
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
num_classes = len(train_dataset.class_to_idx)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

patience = 5  
best_val_acc = 0
epochs_without_improvement = 0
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
model_path=args.model_path
torch.save(model.state_dict(), model_path)