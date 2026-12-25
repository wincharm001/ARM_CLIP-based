"""Dataset construction helpers shared by training and evaluation."""

from data.ade.ade_datasets import ADESegDataset
from data.coco14.coco_datasets import COCOSegDataset, COCOStuffSegDataset
from data.voc.voc_datasets import VOC12SegmentationDataset


def build_dataset(dataset_name, config, model, mode="val"):
    if dataset_name in ("voc2012", "voc2012_bg", "context59", "context60", "context459"):
        return VOC12SegmentationDataset(
            config["train_list"] if mode == "train" else config["val_list"],
            config["label_dir"],
            config["voc_root"],
            img_transform=model.processor,
            mode=mode,
        )
    if dataset_name == "stuff":
        return COCOStuffSegDataset(
            config["train_list"] if mode == "train" else config["val_list"],
            config["stuff_root"],
            used_dir="train2017" if mode == "train" else "val2017",
            img_transform=model.processor,
            mode=mode,
        )
    if dataset_name == "coco2014":
        return COCOSegDataset(
            config["train_list"] if mode == "train" else config["val_list"],
            config["coco_root"],
            img_transform=model.processor,
            mode=mode,
        )
    if dataset_name in ("ade150", "ade847"):
        return ADESegDataset(
            config["train_list"] if mode == "train" else config["val_list"],
            config["ade_root"],
            img_transform=model.processor,
            mode=mode,
        )
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def encode_dataset_text(model, dataset, templates, device):
    bg_text = model.encode_text_prompts(dataset.background, templates)
    fg_text = model.encode_text_prompts(dataset.categories, templates)
    return bg_text.to(device), fg_text.to(device)
