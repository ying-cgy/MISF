import os
import random
import numpy as np
from PIL import Image
from torchvision import transforms
from art.attacks.poisoning.backdoor_attack import PoisoningAttackBackdoor
from art.attacks.poisoning import perturbations,HiddenTriggerBackdoor
# 设置随机种子（可选）
random.seed(42)

# ----------- 1. 加载数据集 -----------
def load_dataset_from_folder(root_dir, image_size=(224, 224)):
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
    return poison_indices, x_poison_candidates, y_poison

# ----------- 3. 定义简单后门 -----------
# class SimpleBackdoor(PoisoningAttackBackdoor):
#     def __init__(self, trigger_value=1.0, trigger_size=4):
#         self.trigger_value = trigger_value
#         self.trigger_size = trigger_size

#     def add_backdoor(self, x):
#         x_poison = x.copy()
#         if x_poison.ndim == 3:
#             x_poison[:, -self.trigger_size:, -self.trigger_size:] = self.trigger_value
#         elif x_poison.ndim == 4:
#             x_poison[:, :, -self.trigger_size:, -self.trigger_size:] = self.trigger_value
#         return x_poison

#     def add_trigger(self, x):
#         return self.add_backdoor(x)

# ----------- 4. 添加触发器 -----------
def poison_images(x_poison_candidates, backdoor):
    return backdoor.add_backdoor(x_poison_candidates)

# ----------- 5. 合并干净+中毒样本 -----------
def merge_clean_poison(x_data, y_data, poison_indices, x_poisoned, y_poisoned):
    mask = np.ones(len(x_data), dtype=bool)
    mask[poison_indices] = False
    x_clean = x_data[mask]
    y_clean = y_data[mask]
    x_total = np.concatenate([x_clean, x_poisoned], axis=0)
    y_total = np.concatenate([y_clean, y_poisoned], axis=0)
    original_labels = np.concatenate([y_data[mask], y_data[poison_indices]], axis=0)
    return x_total, y_total, original_labels

# ----------- 6. 保存图像到文件夹结构 -----------
def save_dataset_to_folder(x_data, y_data, original_labels, save_dir, class_names=None):
    os.makedirs(save_dir, exist_ok=True)

    for i in range(len(x_data)):
        img = x_data[i]
        label = y_data[i]
        original_label = original_labels[i]

        img = np.transpose(img, (1, 2, 0))
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

        label_name = str(label) if class_names is None else class_names[label]
        save_subdir = os.path.join(save_dir, label_name)
        os.makedirs(save_subdir, exist_ok=True)

        original_name = str(original_label) if class_names is None else class_names[original_label]
        filename = f"{original_name}_{i:05d}.jpg"

        Image.fromarray(img).save(os.path.join(save_subdir, filename))

# ----------- 7. 主程序 -----------
if __name__ == "__main__":
    # 设置路径
    input_dir = "/home/cgy/texttoimage/sd4/dataset/oxford-iiit-pet/orig"     # 替换为你的数据集根目录
    output_dir = "/home/cgy/texttoimage/sd4/dataset/oxford/HiddenTriggerBackdoor"        # 输出路径
    poison_ratio = 0.1                   # 例如 10%
    target_class = 0                     # 将标签都改为类别 0

    # 1. 读取数据
    print("Loading dataset...")
    x_data, y_data, class_to_idx = load_dataset_from_folder(input_dir)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    

    # 2. 选取毒化样本
    poison_indices, x_poison_candidates, y_poison = select_poison_samples(x_data, y_data, poison_ratio, idx_to_class[target_class])

    # 3. 添加触发器

    patch_size = 8
    x_shift = 32 - patch_size - 5
    y_shift = 32 - patch_size - 5

# Define the backdoor poisoning object. Calling backdoor.poison(x) will insert the trigger into x.
    from art.attacks.poisoning import perturbations
    def mod(x):
        original_dtype = x.dtype
        x = perturbations.insert_image(x, backdoor_path="/home/cgy/texttoimage/sd4/data_noise/cifar10/htbd.png",
                                    channels_first=True, random=False, x_shift=x_shift, y_shift=y_shift,
                                    size=(patch_size,patch_size), mode='RGB', blend=1)
        return x.astype(original_dtype)
    backdoor = PoisoningAttackBackdoor(mod)
    print("Adding backdoor trigger...")
    from torchvision.models import resnet50, ResNet50_Weights,resnet18,ResNet18_Weights
    import torch.nn as nn
    import torch.optim as optim
    import torch
    from art.estimators.classification import PyTorchClassifier
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    checkpoint = torch.load('/home/cgy/texttoimage/sd4/data_noise/model/oxford_orig.model')
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(checkpoint['model_state_dict'])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    model.eval()

    print("模型加载完毕")
    # （可选）重新构建 ART classifier
    classifier = PyTorchClassifier(
        model=model,
        loss=criterion,
        optimizer=optimizer,
        input_shape=(3, 224, 224),
        nb_classes=len(class_to_idx),
        clip_values=(0, 1),
    )
    target=np.zeros(len(y_poison))
    print(target)
    print(poison_indices)
    poison_attack = HiddenTriggerBackdoor(classifier, eps=16/255, target=np.array(target), source=np.array(y_poison), feature_layer= classifier.layer_names[-2], backdoor=backdoor, decay_coeff = .95, decay_iter = 2000, max_iter=5000, batch_size=25, poison_percent=.01)
    y_poison_int=[]
    for i in y_poison:
        y_poison_int.append(class_to_idx[i])
    poison_data, poison_indices = poison_attack.poison(x_poison_candidates, y_poison_int)
    print("Number of poison samples generated:", len(poison_data))

    # 4. 合并
    x_final, y_final, original_labels = merge_clean_poison(x_data, y_data, poison_indices, poison_data, poison_indices)

    # 5. 保存图像
    print("Saving poisoned dataset to:", output_dir)
    save_dataset_to_folder(x_final, y_final, original_labels, output_dir, class_names=idx_to_class)

    print("✅ Poisoned dataset saved.")
