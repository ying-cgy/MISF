from train_choose1 import ModelTrainer
from predict import ImagePredictor
import json
import os
import pandas as pd
from sklearn.metrics import confusion_matrix
import pandas as pd
import argparse
import sys
import csv
def get_probs(result_path):
    common = pd.read_csv(result_path)
    predicted_class = common['predicted_class']
    true_class = common['true_class']
    filename = common['filename']
    probs=common['probs']
    return probs,true_class,predicted_class,filename
def calculate_metric_json(json_path,file_path):
    existing_paths=set()
    with open(json_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
            if isinstance(data, list):
                existing_paths.update(data)
            elif isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        existing_paths.update(v)
        except Exception as e:
            print(f"error: {e}")
    class_names = sorted(os.listdir(file_path))
    predict_res=[]
    true_res=[]
    for c in class_names:
        file_path1 = os.path.join(file_path, c)
        img_list = os.listdir(file_path1)
        for img_name in img_list:
            fpath = os.path.join(file_path1, img_name)
            if fpath in existing_paths:
                predict_res.append(0)
            else:predict_res.append(1)
            if fpath.split("/")[-1].split("-")[0] == fpath.split("/")[-2]:
                true_res.append(0)
            else:true_res.append(1)
    tn, fp, fn, tp = confusion_matrix(true_res, predict_res).ravel()
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    predict = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * (predict * recall) / (predict + recall)
    return tpr,fpr,f1
def clear_json_file(json_path):
    if os.path.exists(json_path):
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({}, f, indent=4, ensure_ascii=False)

def main(args,thre):
    noise=args.noise
    dataset=args.dataset
    num_classes=args.num_classes
    dataset_num=args.dataset_num
    pretrain=args.pretrain
    noise_ratio=args.noise_ratio
    first_path=''
    second_path=''
    model_path=args.model_path
    file_path = f'./dataset/{dataset}/{noise}/0.{noise_ratio}'
    output_path = f'./output/resnet50_{dataset}_{noise}_{noise_ratio}_{dataset_num}{pretrain}.json'
    result_path = f'./result/resnet50_{dataset}_{noise}_{noise_ratio}_{dataset_num}{pretrain}.csv'
    existing_json_path = [f'./output/{dataset}_clean_{noise}_{noise_ratio}_{pretrain}.json']  
    class_names = sorted(os.listdir(file_path))
    clear_json_file(existing_json_path[0])
    predictor = ImagePredictor(
        model_path=model_path,
        file_path=file_path,
        output_path=output_path,
        result_path=result_path,
        existing_json_path=existing_json_path,
        num_classes=num_classes,
        thre=thre
    )
    first_path=result_path
    predictor.run()
    print("Prediction process completed.")

    calculate_metric_json(existing_json_path[0],file_path)
    print(f"True Positive Rate (TPR): {metrics_dict['tpr']}")
    print(f"False Positive Rate (FPR): {metrics_dict['fpr']}")
    model_save_path = f'./model/resnet50_{dataset}_{dataset_num}_224_bs_64_{noise}_{noise_ratio}_{pretrain}_choose0.pth' 
    trainer = ModelTrainer(
        class_names=class_names,
        output_json=output_path,
        model_path=model_path,
        model_save_path=model_save_path,
        num_classes=num_classes
    )
    trainer.train()
    for i in range(10):
        model_path = f'./model/resnet50_{dataset}_{dataset_num}_224_bs_64_{noise}_{noise_ratio}_{pretrain}_choose{i}.pth'
        output_path = f'./output/resnet50_{dataset}_{noise}_{noise_ratio}_{dataset_num}{pretrain}_choose{i}.json'
        result_path = f'./result/resnet50_{dataset}_{noise}_{noise_ratio}_{dataset_num}{pretrain}_choose{i}.csv'
        predictor = ImagePredictor(
            model_path=model_path,
            file_path=file_path,
            output_path=output_path,
            result_path=result_path,
            existing_json_path=existing_json_path,
            num_classes=num_classes,
            thre=thre
        )
        predictor.run()
        tpr,fpr,f1=calculate_metric_json(existing_json_path[0], file_path)
        second_path=result_path
        first_probs,_,_,filename=get_probs(first_path)
        second_probs,_,_,filename=get_probs(second_path)
        num_json=0
        all_num_json=0
        with open(existing_json_path[0], 'r') as f:
            array0 = json.load(f)
        with open(output_path, 'r') as f:
            array1 = json.load(f)
        for j in range(len(first_probs)):
            if filename[j] in array0 and filename[j] not in array1:
                all_num_json+=1
                if float(first_probs[j]) < float(second_probs[j]):
                    num_json+=1
        Threshold=0.5
        if num_json/all_num_json > Threshold:
            if os.path.exists(model_path):
                os.remove(model_path)
            if os.path.exists(output_path):
                os.remove(output_path)
            break
        first_path=second_path
        model_save_path = f'./model/resnet50_{dataset}_{dataset_num}_224_bs_64_{noise}_{noise_ratio}_{pretrain}_choose{i+1}.pth'
        trainer = ModelTrainer(
            class_names=class_names,
            output_json=output_path,
            model_path=model_path,
            model_save_path=model_save_path,
            num_classes=num_classes
        )
        trainer.train()
        if os.path.exists(model_path):
            os.remove(model_path)
        if os.path.exists(output_path):
            os.remove(output_path)
    return tpr,fpr,f1    
import subprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="parser")
    parser.add_argument("--noise", type=str)
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--dataset_num", type=int)
    parser.add_argument("--pretrain",type=str,default="")
    parser.add_argument("--noise_ratio", type=str)
    parser.add_argument("--model_path", type=str, default="")
    args = parser.parse_args()
    with open(f'./log/{args.dataset}_{args.noise}_{args.noise_ratio}.log', 'a', encoding='utf-8') as f:
        log_fd = f.fileno()
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        sys.stdout = os.fdopen(log_fd, 'a', buffering=1)
        sys.stderr = os.fdopen(log_fd, 'a', buffering=1)
        try:
            with open(f'./threshold_result/{args.dataset}_{args.noise}_{args.noise_ratio}.csv', mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Threshold', 'TPR1', 'FPR1', 'F11'])
                thresholds=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
                for threshold in thresholds:
                    tpr, fpr, f1, metrics_dict = main(args, threshold)
                    writer.writerow([threshold, tpr, fpr, f1,metrics_dict['tpr'],metrics_dict['fpr'],metrics_dict['f1']])
        except subprocess.CalledProcessError as e:
            sys.exit(1)
        except Exception as e:
            sys.exit(2)
    
