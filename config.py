import os

# 基础配置
BASE_CONFIG = {
    "learning_rate": 1e-4,
    "weight_decay": 1e-3,
    "batch_size": 4,
    "epochs": 10,
    "save_interval": 100,
    "data_dir": "./data",
    "output_dir": "./outputs",
    "num_workers": 4,
    "image_size": 224,
}


VOC_CONFIG = {
    **BASE_CONFIG,
    "dataset": "VOC",
    "voc_root": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2012",
    "train_list": "/root/data1/clip_2026-top/data/voc/train.txt",
    "val_list": "/root/data1/clip_2026-top/data/voc/val.txt",
    "label_dir": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2012/annotations_detectron2/val",
}

VOC_BG_CONFIG = {
    **BASE_CONFIG,
    "dataset": "VOC",
    "voc_root": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2012",
    "train_list": "/root/data1/clip_2026-top/data/voc/train.txt",
    "val_list": "/root/data1/clip_2026-top/data/voc/val.txt",
    "label_dir": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2012/annotations_detectron2_bg/val",
}

VOC_59_CONFIG = {
    **BASE_CONFIG,
    "dataset": "Context59",
    "voc_root": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2010",
    "train_list": "/root/data1/clip_2026-top/data/voc/train.txt",
    "val_list": "/root/data1/clip_2026-top/data/voc/context_val.txt",
    "label_dir": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2010/annotations_detectron2/pc59_val",
}

VOC_60_CONFIG = {
    **BASE_CONFIG,
    "dataset": "Context60",
    "voc_root": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2010",
    "train_list": "/root/data1/clip_2026-top/data/voc/train.txt",
    "val_list": "/root/data1/clip_2026-top/data/voc/context_val.txt",
    "label_dir": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2010/annotations_detectron2/pc60_val",
}

VOC_459_CONFIG = {
    **BASE_CONFIG,
    "dataset": "Context459",
    "voc_root": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2010",
    "train_list": "/root/data1/clip_2026-top/data/voc/train.txt",
    "val_list": "/root/data1/clip_2026-top/data/voc/context_val.txt",
    "label_dir": "/root/data1/semantic_seg_dataset/VOCdevkit/VOC2010/annotations_detectron2/pc459_val",
}


COCO_CONFIG = {
    **BASE_CONFIG,
    "dataset": "COCO",
    "coco_root": "/root/data1/semantic_seg_dataset/coco14",
    "train_list": "train_5k.txt",
    "val_list": "/root/data1/cliper.code-master/data/coco14/val_5k.txt",
    "label_dir": "annotations_detectron2",
}


ADE_CONFIG = {
    **BASE_CONFIG,
    "dataset": "ADE150",
    "ade_root": "/root/data1/semantic_seg_dataset/ADE20K",
    "train_list": "train.txt",
    "val_list": "/root/data1/cliper.code-master/data/ade/ade_val.txt",
    "label_dir": "annotations_v1",
}

ADE_847_CONFIG = {
    **BASE_CONFIG,
    "dataset": "ADE847",
    "ade_root": "/root/data1/semantic_seg_dataset/ADE20K_2021_17_01",
    "train_list": "train.txt",
    "val_list": "/root/data1/cliper.code-master/data/ade/ade_val.txt",
    "label_dir": "annotations_v1",
}

STUFF_CONFIG = {
    **BASE_CONFIG,
    "dataset": "STUFF",
    "stuff_root": "/root/data1/semantic_seg_dataset/stuff",
    "train_list": "/root/data1/clip_2026-top/data/coco14/train_list_stuff.txt",
    "val_list": "/root/data1/clip_2026-top/data/coco14/val_list_stuff.txt",
    "label_dir": "annotations",
}


def get_config(dataset_name="voc2012", custom_config=None):

    if dataset_name == "voc2012":
        config = VOC_CONFIG.copy()
    elif dataset_name == "voc2012_bg":
        config = VOC_BG_CONFIG.copy()
    elif dataset_name == "coco2014":
        config = COCO_CONFIG.copy()
    elif dataset_name == "ade150":
        config = ADE_CONFIG.copy()
    elif dataset_name == "stuff":
        config = STUFF_CONFIG.copy()
    elif dataset_name == "context59":
        config = VOC_59_CONFIG.copy()
    elif dataset_name == "context60":
        config = VOC_60_CONFIG.copy()
    elif dataset_name == "context459":
        config = VOC_459_CONFIG.copy()
    elif dataset_name == "ade847":
        config = ADE_847_CONFIG.copy()
    else:
        raise ValueError(f"{dataset_name}")


    if custom_config:
        config.update(custom_config)

    return config


def print_config(config):
    """打印配置信息"""
    print("=" * 50)
    print("配置信息")
    print("=" * 50)

    print(f"数据集: {config.get('dataset', 'Unknown')}")
    print(f"CLIP模型: {config.get('clip_model', 'Unknown')}")
    print(f"查询向量数量: {config.get('num_queries', 'Unknown')}")
    print(f"总类别数: {config.get('num_classes', 'Unknown')}")
    print(f"批次大小: {config.get('batch_size', 'Unknown')}")
    print(f"训练轮数: {config.get('epochs', 'Unknown')}")
    print(f"学习率: {config.get('learning_rate', 'Unknown')}")
    print(f"图像尺寸: {config.get('image_size', 'Unknown')}")
    print("=" * 50)


if __name__ == "__main__":
    voc_config = get_config("VOC")
    print_config(voc_config)
    coco_config = get_config("COCO")
    print_config(coco_config)
    custom_config = {"batch_size": 8, "learning_rate": 2e-4, "epochs": 50}
    voc_custom = get_config("VOC", custom_config=custom_config)
    print_config(voc_custom)
