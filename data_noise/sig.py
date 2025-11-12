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
noise_ratio=0.01
# 转换工具
to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()
import torch.nn.functional as F
def add_sig_trigger(images: np.ndarray, delta: float = 20.0, frequency: float = 6.0) -> np.ndarray:
    """
    Add SIG (sinusoidal) backdoor trigger to images.

    Args:
        images (np.ndarray): shape (N, C, H, W) or (C, H, W)
        delta (float): amplitude of sine wave
        frequency (float): frequency of sine wave

    Returns:
        np.ndarray: poisoned images, same shape and dtype as input
    """
    single_image = False
    if images.ndim == 3:
        images = np.expand_dims(images, axis=0)
        single_image = True

    N, C, H, W = images.shape

    # 创建正弦波图案
    x = np.arange(W)
    sine_pattern = delta * np.sin(2 * np.pi * frequency * x / W)
    sine_pattern = np.tile(sine_pattern, (H, 1))
    sine_pattern = np.expand_dims(sine_pattern, axis=(0, 1))  # (1,1,H,W)

    # 扩展到所有图像和通道
    pattern = np.tile(sine_pattern, (N, C, 1, 1))

    # 判断输入数据范围并叠加
    if images.dtype == np.uint8:
        # 图像是uint8，范围0-255
        poisoned_images = images.astype(np.int16) + pattern.astype(np.int16)  # 防止溢出
        poisoned_images = np.clip(poisoned_images, 0, 255).astype(np.uint8)
    else:
        # 浮点型，假设范围是0-1
        poisoned_images = images + pattern / 255.0  # 把delta缩小到[0,1]范围
        poisoned_images = np.clip(poisoned_images, 0.0, 1.0)

    return poisoned_images[0] if single_image else poisoned_images
def data_load(file_path):
    data=[]
    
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
                # print(img_tensor.shape)
                # 添加触发器
                poisoned_tensor = add_sig_trigger(img_tensor)

                # print(poisoned_tensor.shape)
                tensor_img = torch.from_numpy(poisoned_tensor)
                # print(tensor_img.shape)
                to_pil = ToPILImage()
                # break
                poisoned_img = to_pil(tensor_img)

                # 转回 PIL 并保存
                # poisoned_img = to_pil(poisoned_tensor)

                new_name = str(c)+"-"+ filename[i]
                if not os.path.exists(os.path.join(f'../dataset/{dataset}/sig/',str(noise_ratio), labels[0])):
                    os.makedirs(os.path.join(f'../dataset/{dataset}/sig/',str(noise_ratio) , labels[0]))
                    # print(f"{os.path.join(f'../dataset/{dataset}/sig/',str(noise_ratio) , labels[0])}Folder created")
                dst_path = os.path.join(f'../dataset/{dataset}/sig/',str(noise_ratio) , labels[0],new_name)
                poisoned_img.save(dst_path)
            else:
                if not os.path.exists(f'../dataset/{dataset}/sig/' + str(noise_ratio) +"/"+ str(new_label)+"/"):
                    os.makedirs(f'../dataset/{dataset}/sig/' + str(noise_ratio) +"/"+ str(new_label)+"/")
                    # print(f"Folder created")

                file1 = file_path1 +"/"+ filename[i]
                newFile = f'../dataset/{dataset}/sig/' + str(noise_ratio) +"/"+ str(new_label)+"/"+str(c)+"-"+ filename[i]
                shutil.copy(file1, newFile)
data_load(src_root)