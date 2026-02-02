# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Meta Platforms, Inc. All Rights Reserved
# Adapted for COCO object segmentation from VOC script by Gemini

import os
import os.path as osp
from pathlib import Path
import tqdm
import shutil

import numpy as np
from PIL import Image
# 确保你已经安装了 pycocotools: pip install pycocotools
from pycocotools.coco import COCO

def generate_semantic_masks(split_name, coco_path, out_mask_dir, out_mask_dir_bg):
    """
    Generates semantic segmentation masks from COCO instance annotations.

     mimics the VOC script by creating two types of masks:
    1.  Standard mask: 0-79 for 80 classes, 255 for background/crowd (ignore).
    2.  BG mask: 0-79 for 80 classes, 80 for background, 255 for crowd (ignore).
    """
    
    # 1. 定义路径
    ann_file = coco_path / "annotations" / f"instances_{split_name}.json"
    img_dir = coco_path / split_name # 图像在 train2014/ val2014/ 目录下
    
    out_dir = out_mask_dir / split_name
    out_dir_bg = out_mask_dir_bg / split_name
    
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_dir_bg, exist_ok=True)

    # 2. 加载 COCO API
    print(f"Loading annotations from {ann_file}...")
    coco = COCO(ann_file)
    
    # 3. 创建从 COCO 类别ID (稀疏) 到 训练ID (0-79) 的映射
    # COCO "instances" 只有 80 个 "thing" 类
    cat_ids = coco.getCatIds()
    cats = coco.loadCats(cat_ids)
    # 排序以确保映射一致性
    cats.sort(key=lambda x: x['id']) 
    
    # cat_id_to_train_id: {coco_cat_id: train_id (0-79)}
    cat_id_to_train_id = {cat['id']: i for i, cat in enumerate(cats)}
    
    # 80 "thing" classes + 1 background class
    num_classes = len(cats)
    background_class_id = num_classes # 80
    ignore_label = 255
    
    print(f"Found {num_classes} object categories.")
    
    # 4. 遍历所有图像并生成掩码
    img_ids = sorted(coco.getImgIds())
    
    for img_id in tqdm.tqdm(img_ids, desc=f"Processing {split_name}"):
        img_info = coco.loadImgs(img_id)[0]
        h, w = img_info['height'], img_info['width']
        
        # 定义输出路径
        # 掩码文件名（如 COCO_train2014_000000123456.png）
        file_name_png = Path(img_info['file_name']).with_suffix(".png")
        
        out_path = out_dir / file_name_png
        out_path_bg = out_dir_bg / file_name_png
        
        # --- 创建掩码 ---
        
        # 加载此图像的所有标注
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        # 按面积从小到大排序，这样小物体会覆盖大物体
        anns.sort(key=lambda x: x['area'], reverse=False)
        
        # 1. 标准掩码 (背景 = 255)
        # 初始化为 "ignore" (255)
        mask = np.ones((h, w), dtype=np.uint8) * ignore_label
        
        # 2. 带背景类的掩码 (背景 = 80)
        # 初始化为 "background" (80)
        mask_bg = np.ones((h, w), dtype=np.uint8) * background_class_id
        
        for ann in anns:
            # 检查是否为 80 个 "thing" 类之一
            train_id = cat_id_to_train_id.get(ann['category_id'])
            if train_id is None:
                continue
                
            # coco.annToMask() 可以处理 RLE 和 polygon
            instance_mask = coco.annToMask(ann)
            
            if ann['iscrowd']:
                # 将 "crowd" 区域在两个掩码中都设为 "ignore" (255)
                mask[instance_mask == 1] = ignore_label
                mask_bg[instance_mask == 1] = ignore_label
            else:
                # 绘制非 "crowd" 实例
                mask[instance_mask == 1] = train_id
                mask_bg[instance_mask == 1] = train_id
        
        # 保存掩码
        Image.fromarray(mask).save(out_path, "PNG")
        Image.fromarray(mask_bg).save(out_path_bg, "PNG")


if __name__ == "__main__":
    # 假设 'datasets' 目录在脚本运行的上一级
    # 或者设置环境变量 DETECTRON2_DATASETS
    default_dataset_dir = Path(os.getenv("DETECTRON2_DATASETS", "datasets"))
    
    print(f"Using dataset directory: {default_dataset_dir}")
    
    coco_path = default_dataset_dir / "coco"
    
    # 定义输出目录，与 VOC 脚本命名保持一致
    out_mask_dir = coco_path / "annotations_detectron2"
    out_mask_dir_bg = coco_path / "annotations_detectron2_bg"
    
    # --- 关键修改在这里 ---
    # 确保你的 COCO 目录结构是:
    # datasets/
    #   coco/
    #     annotations/
    #       instances_train2014.json
    #       instances_val2014.json
    #     train2014/
    #       [images...]
    #     val2014/
    #       [images...]
    print("Processing COCO 2014...")
    for split in ["train2014", "val2014"]:
    # ---------------------
    
        if not (coco_path / "annotations" / f"instances_{split}.json").exists():
            print(f"Warning: Annotation file for {split} not found. Skipping.")
            continue
            
        print(f"\n--- Generating masks for {split} ---")
        generate_semantic_masks(split, coco_path, out_mask_dir, out_mask_dir_bg)

    print("\nDone.")