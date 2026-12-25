"""Evaluate a trained ARM checkpoint on a zero-shot segmentation benchmark."""

import argparse
import time

import torch
from torch.utils.data import DataLoader

from config import IGNORE_MAP, get_config, load_templates
from data.builder import build_dataset, encode_dataset_text
from model import ARMCLIP
from util.miou import ShowSegmentResult


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ARM-CLIP")
    parser.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16", "ViT-L/14"])
    parser.add_argument("--clip-path", default=None, help="Optional local OpenAI CLIP checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Trained ARM checkpoint")
    parser.add_argument(
        "--dataset",
        default="context59",
        choices=["context59", "context60", "context459", "voc2012", "voc2012_bg", "ade150", "ade847", "coco2014"],
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--val-list", default=None)
    parser.add_argument("--templates", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, bg_text, fg_text, num_classes, ignore_labels, device):
    model.eval()
    metric = ShowSegmentResult(num_classes=num_classes, ignore_labels=ignore_labels)
    total_time = 0.0
    total_images = 0
    for img, mask in loader:
        img = img.to(device)
        if mask.ndim == 4:
            mask = mask.squeeze(1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        pred = model.predict(img, bg_text, fg_text)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time += time.perf_counter() - start
        total_images += img.shape[0]
        for i in range(img.shape[0]):
            metric.add_prediction(mask[i].cpu().numpy(), pred[i].cpu().numpy())
    result = metric.calculate()
    result["avg_time_ms"] = 1000.0 * total_time / max(total_images, 1)
    return result


def main():
    args = parse_args()
    device = torch.device(args.device)
    model = ARMCLIP(args.backbone, device=device, clip_path=args.clip_path).to(device)
    model.load_arm_weights(args.checkpoint)
    model.eval()

    config = get_config(args.dataset, data_root=args.data_root)
    if args.val_list is not None:
        config["val_list"] = args.val_list
    templates = load_templates(args.templates)
    dataset = build_dataset(args.dataset, config, model, mode="val")
    bg_text, fg_text = encode_dataset_text(model, dataset, templates, device)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    num_classes = dataset.category_number + 1
    result = evaluate(
        model,
        loader,
        bg_text,
        fg_text,
        num_classes,
        IGNORE_MAP[args.dataset],
        device,
    )
    print(
        f"dataset={args.dataset} samples={len(dataset)} "
        f"mIoU={result['mIoU'] * 100:.2f} pAcc={result['pAcc'] * 100:.2f} "
        f"mAcc={result['mAcc'] * 100:.2f} avg_time_ms={result['avg_time_ms']:.2f}"
    )


if __name__ == "__main__":
    main()
