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
# 设置路径
src_root = '/mnt/sdb/cgy/dataset/NWPU-RESISC45/train'           # 原始数据集路径
# src_root='/home/cgy/texttoimage/sd4/dataset/oxford-iiit-pet/orig'
dataset='nwpu-resisc45'
# dataset='oxford'
# dst_root = '/home/cgy/texttoimage/sd4/dataset/cifar10/badnets'      # 添加触发器后的新数据保存路径
# os.makedirs(dst_root, exist_ok=True)

# 转换工具
to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()
import torch.nn.functional as F

# def add_badnets_trigger(img_tensor):
#     """
#     将图像调整为256x256大小，并在右下角添加24x24白色触发器（像素值设为1.0）
#     """
#     # 如果尺寸不对，则使用双线性插值调整大小
#     if img_tensor.shape != (3, 256, 256):
#         img_tensor = F.interpolate(img_tensor.unsqueeze(0), size=(256, 256), mode='bilinear', align_corners=False).squeeze(0)

#     img = img_tensor.clone()
#     img[:, 232:, 232:] = 1.0  # 在右下角设置 24×24 的白色方块
#     return img
def add_badnets_trigger(img_tensor):
    """
    在原图右下角添加一个 24x24 的白色方块（像素值设为 1.0），不改变原图尺寸。
    img_tensor: Tensor of shape (3, H, W)
    """
    img = img_tensor.clone()
    _, H, W = img.shape

    # 确保图像足够大可以放下24x24触发器
    if H < 24 or W < 24:
        raise ValueError(f"Image too small for trigger: got ({H}, {W})")

    # 在右下角设置 24×24 的白色方块
    img[:, H-24:H, W-24:W] = 1.0
    return img

def data_load(file_path):
    data=[]
    noise_ratio=0.01
    labels=sorted(os.listdir(file_path))
    file = os.listdir(file_path)
    for l in range(len(labels)):
        c=labels[l]
        print(l,c)
        file_path1 = os.path.join(file_path,str(c))
        img_list = os.listdir(file_path1)
        filename=pd.Series(img_list)
        num_noisy_labels = int(noise_ratio * len(img_list))
        # print(num_noisy_labels)

        # 3. 随机选择需要添加噪声的样本
        noisy_indices = np.random.choice(len(img_list), num_noisy_labels, replace=False)
        # print(noisy_indices)
        # 4. 获取标签的唯一值
        unique_labels = labels

        # 5. 添加对称噪声
        noisy_labels = labels.copy()
        for i in range(len(img_list)):
            # print(i)
            new_label=c
            if i in noisy_indices and l!=0:
                # dst_path = os.path.join(class_dst_path, filename)

                # 打开并转换为 tensor
                img = Image.open(os.path.join(file_path,str(c),img_list[i])).convert('RGB')
                img_tensor = to_tensor(img)

                # 添加触发器
                poisoned_tensor = add_badnets_trigger(img_tensor)

                # 转回 PIL 并保存
                poisoned_img = to_pil(poisoned_tensor)

                new_name = str(c)+"-"+ filename[i]
                if not os.path.exists(os.path.join(f'../dataset/{dataset}/badnets/',str(noise_ratio), labels[0])):
                    os.makedirs(os.path.join(f'../dataset/{dataset}/badnets/',str(noise_ratio) , labels[0]))
                    # print(f"{os.path.join(f'../dataset/{dataset}/badnets/',str(noise_ratio) , labels[0])}Folder created")
                dst_path = os.path.join(f'../dataset/{dataset}/badnets/',str(noise_ratio) , labels[0],new_name)
                poisoned_img.save(dst_path)
            else:
                if not os.path.exists(f'../dataset/{dataset}/badnets/' + str(noise_ratio) +"/"+ str(new_label)+"/"):
                    os.makedirs(f'../dataset/{dataset}/badnets/' + str(noise_ratio) +"/"+ str(new_label)+"/")
                    # print(f"Folder created")

                file1 = file_path1 +"/"+ filename[i]
                newFile = f'../dataset/{dataset}/badnets/' + str(noise_ratio) +"/"+ str(new_label)+"/"+str(c)+"-"+ filename[i]
                shutil.copy(file1, newFile)
data_load(src_root)
# 遍历数据集
# for class_name in os.listdir(src_root):
#     class_src_path = os.path.join(src_root, class_name)
#     class_dst_path = os.path.join(dst_root, class_name)
#     os.makedirs(class_dst_path, exist_ok=True)
#
#     for filename in tqdm(os.listdir(class_src_path), desc=f'Processing {class_name}'):
#         if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
#             continue
#
#         src_path = os.path.join(class_src_path, filename)
#         dst_path = os.path.join(class_dst_path, filename)
#
#         # 打开并转换为 tensor
#         img = Image.open(src_path).convert('RGB').resize((32, 32))
#         img_tensor = to_tensor(img)
#
#         # 添加触发器
#         poisoned_tensor = add_badnets_trigger(img_tensor)
#
#         # 转回 PIL 并保存
#         poisoned_img = to_pil(poisoned_tensor)
#         poisoned_img.save(dst_path)
