import torch
import torchvision.models as models
import torch.nn as nn
import os
import json
import pandas as pd
import numpy as np
from torchvision import transforms
from PIL import Image
class ImagePredictor:
    def __init__(self, model_path, file_path, output_path, result_path, existing_json_path,thre, num_classes=45):
        self.model_path = model_path
        self.file_path = file_path
        self.output_path = output_path
        self.result_path = result_path
        self.existing_json_path = existing_json_path
        self.num_classes = num_classes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()
        self.class_names = sorted(os.listdir(file_path))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.class_names)}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        self.predicted_class = []
        self.true_class = []
        self.probs = []
        self.choose_path = []
        self.all_path = []
        self.existing_paths = set()
        self.existing_json_path=existing_json_path
        self.thresh=thre
        for json_path in existing_json_path:
            if not os.path.exists(json_path):
                continue
            with open(json_path, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.existing_paths.update(data)
                    elif isinstance(data, dict):
                        for v in data.values():
                            if isinstance(v, list):
                                self.existing_paths.update(v)
                except Exception as e:
                    print(f"error: {e}")
    def _load_model(self):
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        model.load_state_dict(torch.load(self.model_path))
        model.to(self.device)
        model.eval()
        return model

    def predict_image(self, image_path):
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(image)
            probs = torch.softmax(outputs, dim=1)
            probs = probs.squeeze(0).cpu().numpy()
            gini = 1.0 - np.sum(probs ** 2)

            class_probs = {
                self.idx_to_class[i]: float(p)
                for i, p in enumerate(probs)
            }
            _, predicted = torch.max(outputs, 1)
        predicted_label = self.idx_to_class[predicted.item()]
        return predicted_label, class_probs,gini

    def process_images(self):
        acc = 0
        label_acc = 0
        for c in self.class_names:
            file_path1 = os.path.join(self.file_path, c)
            img_list = os.listdir(file_path1)
            for img_name in img_list:
                path = os.path.join(file_path1, img_name)
                label, class_probs,gini = self.predict_image(path)
                confidence=gini
                if label == path.split('/')[-2] and path not in self.existing_paths and confidence < self.thresh:
                    self.choose_path.append(path)
                    label_acc += 1
                if label == path.split('/')[-1].split("-")[0]:
                    acc += 1
                self.all_path.append(path)
                self.predicted_class.append(label)
                self.true_class.append(path.split('/')[-2])
                self.probs.append(confidence)

    def save_results(self):
        final_choose_path = list(self.existing_paths.union(set(self.choose_path)))
        with open(f'{self.existing_json_path[0]}', 'w', encoding='utf-8') as f:
            json.dump(final_choose_path, f, indent=4, ensure_ascii=False)
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(self.choose_path, f, indent=4, ensure_ascii=False)

        result_df = pd.DataFrame({
            'filename': self.all_path,
            'predicted_class': self.predicted_class,
            'true_class': self.true_class,
            'probs': self.probs
        })
        if not os.path.exists(self.result_path):
            with open(self.result_path, 'w') as f:
                f.write('') 
        result_df.to_csv(self.result_path, sep=',', index=False)

    def run(self):
        self.process_images()
        self.save_results()
