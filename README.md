# Learning a Universal Attention Refinement Module for CLIP-based Open-Vocabulary Segmentation

Official PyTorch implementation of **ARM-CLIP** (Attention Refinement Module).

## Overview

ARM is a lightweight, plug-and-play post-processing module for CLIP-based open-vocabulary semantic segmentation. The CLIP backbone stays frozen. ARM extracts intermediate patch features from CLIP ViT layers, refines them with cross-attention and self-attention, and projects the refined visual features with the text embeddings to produce a residual segmentation map.

## Repository Structure

```
model.py            # ARM-CLIP model
train.py            # ARM training on COCO-Stuff
test.py             # Benchmark evaluation (mIoU)
inference.py        # Single-image inference
config.py           # Dataset configurations and prompts
data/               # Dataset classes, class lists and preprocessing scripts
util/miou.py        # mIoU evaluation utility
template/           # Text prompt templates
pamr.py             # PAMR utility
requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

The OpenAI CLIP backbone (`ViT-B/16` or `ViT-L/14`) is loaded through `clip.load`. It is downloaded automatically on first use, or you can pass a local checkpoint with `--clip-path`.

## Datasets

Put the datasets under a directory (default: `./datasets`, or set `ARM_DATASET_ROOT`):

```
datasets/
├── VOCdevkit/
│   ├── VOC2012/
│   └── VOC2010/
├── ADE20K/
├── coco14/
└── stuff/
```

The list files and class names are provided in `data/`. Some datasets require the Detectron2-style masks produced by the scripts in `data/*/prepare_*.py`. For example:

```bash
python data/voc/prepare_voc.py
python data/coco14/prepare_object.py
```

## Pre-trained Weights

ARM-only weights for both CLIP backbones are hosted on Hugging Face:

**https://huggingface.co/wincharm/ARM_CLIP-based**

| Backbone | Checkpoint | ARM params | Context-59 mIoU |
|---|---|---|---|
| ViT-B/16 | `arm_clip_vit_b16.pth` | 9.99M | 50.66 |
| ViT-L/14 | `arm_clip_vit_l14.pth` | 21.80M | 50.79 |

The checkpoints contain only the ARM parameters (`alpha`, `mid_mlp.*`, `refinement.*`), and can be loaded on top of the frozen OpenAI CLIP backbone:

```python
from model import ARMCLIP

model = ARMCLIP("ViT-B/16", device="cuda")
model.load_arm_weights("arm_clip_vit_b16.pth")
```

## Training

Train ARM on COCO-Stuff while keeping CLIP frozen:

```bash
python train.py \
  --backbone ViT-B/16 \
  --dataset stuff \
  --data-root ./datasets \
  --epochs 5 \
  --batch-size 4 \
  --output outputs/arm_clip_vit_b16.pth
```

The best checkpoint (selected on the COCO-Stuff validation split) is saved in ARM-only format.

## Evaluation

Evaluate a checkpoint on a benchmark dataset:

```bash
python test.py \
  --backbone ViT-B/16 \
  --checkpoint arm_clip_vit_b16.pth \
  --dataset context59 \
  --data-root ./datasets
```

Supported `--dataset` values: `context59`, `context60`, `context459`, `voc2012`, `voc2012_bg`, `ade150`, `ade847`, `coco2014`.

## Results

Zero-shot evaluation of the released ARM weights (mIoU, %):

| Dataset | ViT-B/16 | ViT-L/14 |
|---|---:|---:|
| Context-59 | 50.66 | 50.79 |
| Context-60 | 44.82 | 46.30 |
| Context-459 | 9.28 | 10.06 |
| VOC-20 (`voc2012`) | 89.80 | 92.56 |
| VOC-21 (`voc2012_bg`) | 70.87 | 71.65 |
| ADE-150 | 16.84 | 18.24 |
| ADE-847 | 2.97 | 3.00 |
| COCO-Object | 63.89 | 68.67 |

## Single-Image Inference

```bash
python inference.py \
  --backbone ViT-B/16 \
  --checkpoint arm_clip_vit_b16.pth \
  --image demo.jpg \
  --classes data/voc/cls_context60.txt \
  --output prediction.png
```

The class file format is: first line is the background prompt, following lines are foreground class names. The saved `.npy` mask uses `0` for background and `1..N` for the foreground classes in file order (a `.png` is also written when `N < 255`).

## Acknowledgements

This project builds on [OpenAI CLIP](https://github.com/openai/CLIP) and related CLIP-based open-vocabulary segmentation work. We thank the authors of those open-source projects.

## License

MIT License. See [LICENSE](LICENSE).
