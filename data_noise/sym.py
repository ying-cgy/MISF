import os
import pickle
import numpy as np
from PIL import Image
import pandas as pd
from tqdm import tqdm
import shutil
import random
def data_load(file_path,dataset):
    data=[]
    noise_ratio=0.4
    labels=sorted(os.listdir(file_path))
    file = os.listdir(file_path)
    for l in range(len(file)):
        c=file[l]
        file_path1 = os.path.join(file_path,str(c))
        img_list = os.listdir(file_path1)
        filename=pd.Series(img_list)
        num_noisy_labels = int(noise_ratio * len(img_list))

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
            if i in noisy_indices:
                current_label = c
                # 随机选择一个与当前标签不同的标签
                filtered_labels = [label for label in labels if label != c]

                # 从剩余的标签中随机选择一个
                new_label = random.choice(filtered_labels)
                # print(new_label)
                # new_label = np.random.choice(unique_labels[unique_labels != int(c)])
                # print(new_label)
            if not os.path.exists(f'../dataset/{dataset}/sym/' + str(noise_ratio) +"/"+ str(new_label)+"/"):
                os.makedirs(f'../dataset/{dataset}/sym/' + str(noise_ratio) +"/"+ str(new_label)+"/")
                print(f"Folder created")

            file1 = file_path1 +"/"+ filename[i]
            newFile = f'../dataset/{dataset}/sym/' + str(noise_ratio) +"/"+ str(new_label)+"/"+str(c)+"-"+ filename[i]
            shutil.copy(file1, newFile)
# path="/mnt/sdb/cgy/dataset/NWPU-RESISC45/train"
# dataset='nwpu-resisc45'
path='/home/cgy/texttoimage/sd4/dataset/oxford-iiit-pet/orig'
dataset='oxford'
data_load(path,dataset)