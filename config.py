"""Dataset and training configuration for ARM-CLIP."""

import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_DATA_ROOT = os.environ.get(
    "ARM_DATASET_ROOT", os.path.join(REPO_ROOT, "datasets")
)

BASE_CONFIG = {
    "learning_rate": 1e-4,
    "weight_decay": 1e-3,
    "batch_size": 4,
    "epochs": 5,
    "num_workers": 4,
    "image_size": 224,
}

THRESHOLD_MAP = {
    "voc2012": (0.001, 0.0),
    "voc2012_bg": (0.6, 0.7),
    "context59": (0.3, 0.3),
    "context60": (0.45, 0.45),
    "context459": (0.3, 0.3),
    "ade847": (0.3, 0.3),
    "ade150": (0.3, 0.3),
    "coco2014": (0.3, 0.3),
    "stuff": (0.1, 0.1),
}

IGNORE_MAP = {
    "voc2012": [255],
    "voc2012_bg": [255],
    "ade150": [150, 255],
    "coco2014": [255],
    "stuff": [255],
    "context59": [255],
    "context60": [255],
    "context459": [460],
    "ade847": [65535],
}


def get_config(dataset_name, data_root=None, **overrides):
    """Return the dataset configuration for `dataset_name`.

    `data_root` should contain VOCdevkit/, ADE20K/, coco14/ and stuff/.
    """
    root = data_root or DEFAULT_DATA_ROOT
    if dataset_name in ("voc2012", "voc2012_bg"):
        voc_root = os.path.join(root, "VOCdevkit", "VOC2012")
        config = {
            **BASE_CONFIG,
            "dataset": dataset_name,
            "num_classes": 20,
            "voc_root": voc_root,
            "train_list": os.path.join(DATA_DIR, "voc", "train.txt"),
            "val_list": os.path.join(DATA_DIR, "voc", "val.txt"),
            "label_dir": os.path.join(
                voc_root,
                "annotations_detectron2_bg" if dataset_name == "voc2012_bg" else "annotations_detectron2",
                "val",
            ),
        }
    elif dataset_name in ("context59", "context60", "context459"):
        voc_root = os.path.join(root, "VOCdevkit", "VOC2010")
        num_classes = {"context59": 59, "context60": 60, "context459": 459}[dataset_name]
        config = {
            **BASE_CONFIG,
            "dataset": dataset_name,
            "num_classes": num_classes,
            "voc_root": voc_root,
            "train_list": os.path.join(DATA_DIR, "voc", "train.txt"),
            "val_list": os.path.join(DATA_DIR, "voc", "context_val.txt"),
            "label_dir": os.path.join(
                voc_root, "annotations_detectron2", f"pc{num_classes}_val"
            ),
        }
    elif dataset_name == "stuff":
        config = {
            **BASE_CONFIG,
            "dataset": "STUFF",
            "num_classes": 171,
            "stuff_root": os.path.join(root, "stuff"),
            "train_list": os.path.join(DATA_DIR, "coco14", "train_list_stuff.txt"),
            "val_list": os.path.join(DATA_DIR, "coco14", "val_list_stuff.txt"),
            "label_dir": "annotations",
        }
    elif dataset_name == "coco2014":
        config = {
            **BASE_CONFIG,
            "dataset": "COCO",
            "num_classes": 80,
            "coco_root": os.path.join(root, "coco14"),
            "train_list": os.path.join(DATA_DIR, "coco14", "val_5k.txt"),
            "val_list": os.path.join(DATA_DIR, "coco14", "val_5k.txt"),
            "label_dir": "annotations_detectron2",
        }
    elif dataset_name in ("ade150", "ade847"):
        if dataset_name == "ade150":
            ade_root = os.path.join(root, "ADE20K")
            num_classes = 150
        else:
            ade_root = os.path.join(root, "ADE20K_2021_17_01")
            num_classes = 847
        config = {
            **BASE_CONFIG,
            "dataset": dataset_name,
            "num_classes": num_classes,
            "ade_root": ade_root,
            "train_list": os.path.join(DATA_DIR, "ade", "ade_val.txt"),
            "val_list": os.path.join(DATA_DIR, "ade", "ade_val.txt"),
            "label_dir": "annotations_v1",
        }
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    config.update(overrides)
    return config


def load_templates(path=None):
    path = path or os.path.join(REPO_ROOT, "template", "openai_template.txt")
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]
