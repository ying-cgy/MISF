# MISF: MLLM Guided Iterative Sample Filtering for Data Fault Detection

This is the official repository for the AAAI 2026 paper "**MISF: MLLM Guided Iterative Sample Filtering for Data Fault Detection**"

- **GPU**: NVIDIA RTX 3090
- **CUDA**: 12.4
- **Python**: 3.8
- **Dependencies**: See `requirements.txt`

Install the required packages with:

```bash
pip install -r requirements.txt
```

## Preparation

### 1. Download Stable Diffusion Model

Download the `stable-diffusion-v1-4` model checkpoint (e.g., from Hugging Face) and update the following line in `image_generated.py`:

```python
model_id = "path_to_your_stable-diffusion-v1-4"
```

### 2. Dataset Setup

Download publicly available datasets

Update your dataset paths in the code as needed.

## Running

### 1. Generate Prompts

Prepare text prompts using a template (as per your paper). Save the generated instructions into a `prompt.json` file.

### 2. Generate Images

Run the following command to generate images from the prompts:

```bash
python image_generated.py
```

Before running, ensure the path to `prompt.json` is correctly set in `image_generated.py`:

```python
prompt_path = "path_to_prompt.json"
```

### 3. Train ResNet Classifier

Train a ResNet-50 model using both generated images and an additional clean subset:

```bash
python train-resnet.py \
  --primary_root path_to_your_images \
  --additional_root path_to_curated_subsets \
  --model_path path_to_model_save
```

### 4. Run Noisy Label Learning

Use the pre-trained model to run the noisy label learning pipeline:

```bash
python main.py \
  --noise noise_typr \
  --dataset dataset_name \
  --num_classes num\
  --dataset_num generated_images_num \
  --noise_ratio noise_ratio \
  --model_path path_to_model_save
```
