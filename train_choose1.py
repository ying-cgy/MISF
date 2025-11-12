import os
import json
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split
import torch
import torch.nn as nn
from torchvision.models import resnet50
import random
import numpy as np
class ModelTrainer:
    def __init__(self,class_names, output_json, model_path, model_save_path, num_classes=10, batch_size=128, lr=1e-4, patience=5,
                 epochs=10):
        self.output_json = output_json
        self.model_path = model_path
        self.model_save_path = model_save_path
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.epochs = epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        self.class_names = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.combined_dataset = self.JSONDatasetFromPaths(self.output_json, self.class_to_idx, transform=self.transform)
        self.dataloader = DataLoader(self.combined_dataset, batch_size=self.batch_size, shuffle=True, num_workers=8, pin_memory=True)
        self.train_loader, self.val_loader = self._split_dataset()
        self.model = self._initialize_model()

    class JSONDatasetFromPaths(Dataset):
        def __init__(self, json_path, class_to_idx, transform=None):
            with open(json_path, 'r') as f:
                self.image_paths = json.load(f)
            self.class_to_idx = class_to_idx
            self.transform = transform

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            image_path = self.image_paths[idx]
            label_name = os.path.basename(os.path.dirname(image_path))
            label = self.class_to_idx[label_name]
            image = Image.open(image_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label

    def _split_dataset(self):
        total_size = len(self.combined_dataset)
        train_size = int(0.8 * total_size)
        val_size = total_size - train_size
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(self.combined_dataset, [train_size, val_size], generator=generator)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,num_workers=8, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader

    def _initialize_model(self):
        model = resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        model.load_state_dict(torch.load(self.model_path))
        model = model.to(self.device)

        return model

    def train(self):
        def set_seed(seed=42):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        set_seed(42)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        best_loss=100
        epochs_without_improvement = 0
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            correct, total = 0, 0

            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_acc = 100. * correct / total
            print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}, train_acc: {train_acc:.4f}")
            
            self.model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for images, labels in self.val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            torch.save(self.model.state_dict(), self.model_save_path)
            if total_loss < best_loss:
                best_loss = total_loss
                epochs_without_improvement = 0
                torch.save(self.model.state_dict(), self.model_save_path)
            else:
                epochs_without_improvement += 1

    def get_model(self):
        return self.model