import torch
from diffusers import StableDiffusionPipeline
import os
import json

model_id = "path_to_stable-diffusion-v1-4_models"
device = "cuda"


pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe = pipe.to(device)

with open('prompt_oxford.json', 'r') as f:
    data = json.load(f)
for label, prompts in data.items():
    folder_path = os.path.join('./images/oxford', label)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Created folder: {folder_path}")
    else:
        print(f"Folder already exists: {folder_path}")
    
    print(f"\nPrompts for category '{label}':")
    existing_files = [f for f in os.listdir(folder_path) if f.endswith('.jpg')]
    existing_indices = [int(f.split('.')[0]) for f in existing_files if f.split('.')[0].isdigit()]
    start_index = max(existing_indices) + 1 if existing_indices else 0
    index = start_index
    for i, prompt in enumerate(prompts, 1):
        print(f"{folder_path}/{i}. {prompt}")
        for j in range(5):
            images = pipe(prompt,num_images_per_prompt=2,guidance_scale=7.5, width=512, height=512).images
            for idx, img in enumerate(images):
                img.save(f"{folder_path}/{index:05d}.jpg")
                index+=1