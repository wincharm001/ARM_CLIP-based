# Learning a Universal Attention Refinement Module for CLIP-based Open-Vocabulary Segmentation

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-red)](https://pytorch.org/)

Official PyTorch implementation of **"Learning a Universal Attention Refinement Module for CLIP-based Open-Vocabulary Segmentation"**.

## 🎯 Overview

Open-vocabulary segmentation aims to segment novel categories that are not seen during training. This project introduces an **Attention Refinement Module (ARM)** that significantly enhances CLIP-based open-vocabulary segmentation performance by effectively aggregating multi-level visual features from the CLIP encoder.

## 📊 Datasets

We evaluate our method on standard semantic segmentation benchmarks:

| Dataset | Classes | Type | Download |
|---------|---------|------|----------|
| **PASCAL VOC 2012** | 21 (with background) | Indoor/Outdoor | [Official](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) |
| **ADE20K** | 150 | Scene Parsing | [Official](https://groups.csail.mit.edu/vision/datasets/ADE20K/) |
| **COCO 2014** | 81 (with background) | Instance/Semantic | [Official](https://cocodataset.org/#download) |
| **PASCAL Context** | 59/60/459 | Scene Understanding | [Link](https://cs.stanford.edu/~roozbeh/pascal-context/) |
| **COCO-Stuff** | 172 | Stuff Segmentation | [GitHub](https://github.com/nightrome/cocostuff) |
| **ADE20K-847** | 847 | Fine-grained | [Official](https://groups.csail.mit.edu/vision/datasets/ADE20K/) |

### Dataset Structure

Organize datasets as follows:

```
data/
├── VOCdevkit/
│   └── VOC2012/
│       ├── JPEGImages/
│       ├── SegmentationClass/
│       └── ImageSets/
├── ADE20K/
│   ├── images/
│   └── annotations/
├── coco14/
│   ├── images/
│   └── annotations/
└── ...
```

Or modify `config.py` to update dataset paths according to your directory structure.


## 🙏 Acknowledgements

This project builds upon the following excellent open-source works:

- **[CLIP](https://github.com/openai/CLIP)** - Contrastive Language-Image Pre-training by OpenAI
- **[CLIPer](https://github.com/*****)** - CLIP-based segmentation framework
- **[SCLIP](https://github.com/*****)** - Semantic CLIP segmentation approach
- **[Cat-Seg](https://github.com/*****)** - Category-aware segmentation method
- **[MaskCLIP](https://github.com/*****)** - CLIP-based mask prediction

We sincerely thank the authors for their contributions to the community.

## ⚠️ Code Release Note

The complete source code and pre-trained weights will be released upon official acceptance of the paper. Stay tuned for updates!
