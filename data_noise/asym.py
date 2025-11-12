import os
import pickle
import numpy as np
from PIL import Image
import pandas as pd
from tqdm import tqdm
import shutil
import random
def data_process(file_path,noise_ratio,dataset):
    data = []
    # noise_ratio = 0.4
    labels=sorted(os.listdir(file_path))
    file = os.listdir(file_path)
    for l in range(len(labels)):
        c = labels[l]
        file_path1 = os.path.join(file_path, str(c))
        img_list = os.listdir(file_path1)
        filename = pd.Series(img_list)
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
            new_label = c
            if i in noisy_indices:
                current_label = c
                if l+1 == len(file):
                    new_label=labels[0]
                else:
                    new_label=labels[l+1]
            if not os.path.exists(f'/home/cgy/texttoimage/sd4/dataset/{dataset}/asym/' + str(noise_ratio) + "/" + str(new_label) + "/"):
                os.makedirs(f'/home/cgy/texttoimage/sd4/dataset/{dataset}/asym/' + str(noise_ratio) + "/" + str(new_label) + "/")
                print(f"Folder created")

            file1 = file_path1 + "/" + filename[i]
            newFile = f'/home/cgy/texttoimage/sd4/dataset/{dataset}/asym/' + str(noise_ratio) + "/" + str(new_label) + "/" + str(c) + "-" + \
                      filename[i]
            shutil.copy(file1, newFile)

if __name__ == '__main__':
    noise_audio=0.4
    path="/mnt/sdb/cgy/dataset/NWPU-RESISC45/train"
    # path='/home/cgy/texttoimage/sd4/dataset/oxford-iiit-pet/orig'
    dataset='nwpu-resisc45'
    data_process(path,noise_audio,dataset)
    # freeSpokenDigit(noise_audio)
    # CREMAD(noise_audio)
    print("非对称噪声添加完成")

