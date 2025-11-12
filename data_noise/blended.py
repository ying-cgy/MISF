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

def blended_injection(clean_img, trigger_img, blending_ratio=0.1):
    """
    将干净图像与触发器图像混合，生成 Blended 后门样本。

    参数：
        clean_img: PIL.Image，原始干净图像，大小为 32x32
        trigger_img: PIL.Image，触发图像，任意大小，将会被缩放到 32x32
        blending_ratio: float，混合比例（例如 0.1 表示 90% clean + 10% trigger）

    返回：
        PIL.Image：混合后的毒化图像
    """
    # 转为32x32
    # clean_img = clean_img.resize((32, 32)).convert("RGB")
    clean_tensor = to_tensor(clean_img)
    img = clean_tensor.clone()
    _, H, W = img.shape
    trigger_img = trigger_img.resize(clean_img.size).convert("RGB")  # 确保 trigger 和 clean 尺寸一致

    # trigger_img = trigger_img.resize((H, W)).convert("RGB")

    # 转为Tensor
    # to_tensor = transforms.ToTensor()
    # to_pil = transforms.ToPILImage()

    # clean_tensor = to_tensor(clean_img)
    trigger_tensor = to_tensor(trigger_img)

    # 混合
    blended_tensor = (1 - blending_ratio) * clean_tensor + blending_ratio * trigger_tensor
    blended_tensor = blended_tensor.clamp(0, 1)

    return to_pil(blended_tensor)

def data_load(file_path):
    data=[]
    trigger_img = Image.open('/home/cgy/texttoimage/sd4/data_noise/cifar10/hello-kitty.png')      
    noise_ratio=0.01
    labels=sorted(os.listdir(file_path))
    file = os.listdir(file_path)
    for l in range(len(labels)):
        c=labels[l]
        print(c)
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
                clean_img = Image.open(os.path.join(file_path,str(c),img_list[i])).convert('RGB')
                poisoned_img = blended_injection(clean_img, trigger_img, blending_ratio=0.1)

                new_name = str(c)+"-"+ filename[i]
                if not os.path.exists(os.path.join(f'../dataset/{dataset}/blended/',str(noise_ratio), labels[0])):
                    os.makedirs(os.path.join(f'../dataset/{dataset}/blended/',str(noise_ratio) , labels[0]))
                    print(f"{os.path.join(f'../dataset/{dataset}/blended/',str(noise_ratio) , labels[0])}Folder created")
                dst_path = os.path.join(f'../dataset/{dataset}/blended/',str(noise_ratio) , labels[0],new_name)
                poisoned_img.save(dst_path)
            else:
                if not os.path.exists(f'../dataset/{dataset}/blended/' + str(noise_ratio) +"/"+ str(new_label)+"/"):
                    os.makedirs(f'../dataset/{dataset}/blended/' + str(noise_ratio) +"/"+ str(new_label)+"/")
                    print(f"Folder created")

                file1 = file_path1 +"/"+ filename[i]
                newFile = f'../dataset/{dataset}/blended/' + str(noise_ratio) +"/"+ str(new_label)+"/"+str(c)+"-"+ filename[i]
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
