from pathlib import Path

import modal

app = modal.App("vgt-finetune")

# Persisted storage for datasets, models, and outputs
# Mount at /vol inside the container and referenced by code
VOLUME_NAME = "vgt-finetune-storage"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Build a GPU-enabled image with system deps and Python deps
# Detectron2 is installed from source at a pinned commit per README
# We rely on pyproject/uv.lock for core deps and then add detectron2 + pycocotools
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "ninja-build",
        "g++",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "ffmpeg",
        "qpdf",
        "poppler-utils",
        "libgomp1",
    )
    .pip_install(
        # Core deps come from pyproject, but ensure torch w/ CUDA from PyPI wheels
        # Modal base images include CUDA; torch will match available CUDA
        "torch==2.4.0",
        "torchvision==0.19.0",
        "timm==1.0.8",
        "Pillow==10.4.0",
        "scipy==1.14.0",
        "opencv-python==4.10.0.84",
        "Shapely==2.0.5",
        "transformers==4.40.2",
        "huggingface_hub==0.23.5",
        "pdf2image==1.17.0",
        "lxml==5.2.2",
        "roman==4.2",
        "hydra-core==1.3.2",
        "six>=1.17.0",
        "pydantic>=2.11.7"
    )
    .pip_install(
        "git+https://github.com/facebookresearch/detectron2.git@70f454304e1a38378200459dd2dbca0f0f4a5ab4"
    )
    .pip_install(
        "pycocotools==2.0.8"
    )
)

# Paths inside the container
DATASET_ROOT = "/vol/datasets"
OUTPUT_ROOT = "/vol/outputs"
MODELS_ROOT = "/vol/models"


@app.function(image=image, gpu=modal.gpu.A10G(), volumes={"/vol": volume}, timeout=24 * 60 * 60)
def run_training(
    train_images_dir: str,
    train_annotations: str,
    val_images_dir: str,
    val_annotations: str,
    config_path: str = "src/model_configuration/doclaynet_VGT_cascade_PTM.yaml",
    output_dir: str = f"{OUTPUT_ROOT}/run1",
):
    """
    Execute training on Modal. Expects COCO-style train/val and a detectron2 yaml config.
    The word-grids should reside under the corresponding word_grids directory structure.
    """
    import os

    os.makedirs(output_dir, exist_ok=True)

    # Ensure models dir exists (embedding + VGT weights may be accessed)
    os.makedirs(MODELS_ROOT, exist_ok=True)

    # Optionally download required models if missing
    from src.download_models import download_models

    try:
        download_models("doclaynet")
    except Exception as e:  # best-effort
        print(f"Model download warning: {e}")

    # Ensure the WORDGRID model path exists as expected by config
    # If using default yaml, it expects ../models/layoutlm-base-uncased/
    expected_embed_dir = Path("src/models/layoutlm-base-uncased")
    if not expected_embed_dir.exists():
        # symlink from volume models to source tree path if present
        vol_embed_dir = Path(MODELS_ROOT) / "layoutlm-base-uncased"
        if vol_embed_dir.exists():
            expected_embed_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not expected_embed_dir.exists():
                    expected_embed_dir.symlink_to(vol_embed_dir, target_is_directory=True)
            except FileExistsError:
                pass

    # Register datasets
    from detectron2.data.datasets import register_coco_instances
    from detectron2.config import get_cfg
    from src.ditod import VGTTrainer
    from src.ditod.config import add_vit_config

    register_coco_instances("doc_train", {}, train_annotations, train_images_dir)
    register_coco_instances("doc_val", {}, val_annotations, val_images_dir)

    cfg = get_cfg()
    add_vit_config(cfg)
    cfg.merge_from_file(config_path)

    # Output directory
    cfg.OUTPUT_DIR = output_dir

    # Prefer GPU if available
    import torch

    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Start training
    trainer = VGTTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()


@app.local_entrypoint()
def main():
    """
    Example invocation for Modal. Adjust paths to your mounted volume structure.

    Usage:
      modal run modal_train.py -- --train_images /vol/datasets/images/train \
        --train_ann /vol/datasets/annotations/train.json \
        --val_images /vol/datasets/images/val \
        --val_ann /vol/datasets/annotations/val.json \
        --output /vol/outputs/run1
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_images", required=True)
    parser.add_argument("--train_ann", required=True)
    parser.add_argument("--val_images", required=True)
    parser.add_argument("--val_ann", required=True)
    parser.add_argument("--config", default="src/model_configuration/doclaynet_VGT_cascade_PTM.yaml")
    parser.add_argument("--output", default=f"{OUTPUT_ROOT}/run1")
    args = parser.parse_args()

    # Kick off remote training
    run_training.remote(
        train_images_dir=args.train_images,
        train_annotations=args.train_ann,
        val_images_dir=args.val_images,
        val_annotations=args.val_ann,
        config_path=args.config,
        output_dir=args.output,
    )
