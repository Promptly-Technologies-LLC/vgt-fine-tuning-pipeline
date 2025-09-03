# VGT Fine-Tuning on DocLayNet

This repository is streamlined to a single purpose: fine-tuning the Vision Grid Transformer (VGT) on DocLayNet-style datasets. Inference API, post-processing, OCR, and alternative models have been removed to keep training simple and Modal-friendly.

## What remains
- Core model and trainer in `src/ditod/` (e.g., `VGTTrainer.py`, `VGT.py`, `dataset_mapper.py`, `Wordnn_embedding.py`).
- Data pre-processing for word grids: `src/vgt/create_word_grid.py` and PDF feature parsing in `src/pdf_features/`.
- `src/bros/` tokenizer (only `BrosTokenizer`).
- Configuration files in `src/model_configuration/`.
- Utilities: `src/configuration.py`, `src/download_models.py`.

See `fine-tune.md` and `finetune/` for end-to-end examples.

## Setup
1) System packages (Ubuntu):
```bash
sudo apt-get install -y libgomp1 ffmpeg libsm6 libxext6 pdftohtml git ninja-build g++ qpdf
```
2) Python deps:
```bash
uv sync
uv pip install git+https://github.com/facebookresearch/detectron2.git@70f454304e1a38378200459dd2dbca0f0f4a5ab4
uv pip install pycocotools==2.0.8
```

## Data prep: create word grids
Run on your COCO JSON and page images to produce word-grid pickles used by the dataset mapper:
```bash
uv run python -m src.vgt.create_word_grid \
  --images_dir /my_dataset/images \
  --annotations /my_dataset/annotations/train.json \
  --output_dir /my_dataset/word_grids
```
Make sure the tokenizer vocab is available (BROS vocab will be downloaded automatically). 

## Training
Use a config from `src/model_configuration/` and the `VGTTrainer` to fine-tune.
A minimal entry script (you can create `train.py`) should:
- register COCO train/val via `detectron2.data.datasets.register_coco_instances`
- set config and output dir
- run `VGTTrainer(cfg).train()`

Example sketch:
```python
from detectron2.data.datasets import register_coco_instances
from ditod.VGTTrainer import VGTTrainer
from ditod.config import add_vgt_config
from detectron2.config import get_cfg

register_coco_instances("doc_train", {}, "/my_dataset/annotations/train.json", "/my_dataset/images")
register_coco_instances("doc_val", {}, "/my_dataset/annotations/val.json", "/my_dataset/images")

cfg = get_cfg()
add_vgt_config(cfg)
cfg.merge_from_file("src/model_configuration/vgt_doclaynet_R_50.yaml")
cfg.OUTPUT_DIR = "training_output/run1"
trainer = VGTTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
```

## Modal training (optional)
Create a `modal_train.py` that:
- defines volumes for dataset and outputs
- builds an image with GPU (e.g., `gpu="A10G"`)
- runs data pre-processing first, then the training function

## Ignore large artifacts
`.gitignore` already excludes `/my_dataset/`, `/training_output/`, and `/storage/`.

For more details, see `fine-tune.md`.
