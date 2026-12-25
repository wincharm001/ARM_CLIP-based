"""Train ARM on COCO-Stuff while keeping the CLIP backbone frozen."""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import IGNORE_MAP, get_config, load_templates
from data.builder import build_dataset, encode_dataset_text
from model import ARMCLIP
from util.miou import ShowSegmentResult


def parse_args():
    parser = argparse.ArgumentParser(description="Train ARM-CLIP")
    parser.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16", "ViT-L/14"])
    parser.add_argument("--clip-path", default=None, help="Optional local OpenAI CLIP checkpoint")
    parser.add_argument("--dataset", default="stuff", choices=["stuff"])
    parser.add_argument("--data-root", default=None, help="Directory containing VOCdevkit/, ADE20K/, coco14/, stuff/")
    parser.add_argument("--train-list", default=None)
    parser.add_argument("--val-list", default=None)
    parser.add_argument("--templates", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def arm_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("model.")}


def train_one_epoch(model, loader, bg_text, fg_text, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for img, mask in loader:
        img = img.to(device)
        if mask.ndim == 4:
            mask = mask.squeeze(1)
        mask = mask.to(device).long()

        optimizer.zero_grad()
        logits = model(img, bg_text, fg_text)
        outputs = logits.permute(0, 2, 3, 1)
        num_classes = outputs.shape[-1]
        valid = mask != 255
        targets = torch.zeros_like(outputs)
        targets[valid] = F.one_hot(mask[valid], num_classes=num_classes).float()
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, bg_text, fg_text, num_classes, ignore_labels, device):
    model.eval()
    metric = ShowSegmentResult(num_classes=num_classes, ignore_labels=ignore_labels)
    for img, mask in loader:
        img = img.to(device)
        if mask.ndim == 4:
            mask = mask.squeeze(1)
        pred = model.predict(img, bg_text, fg_text)
        for i in range(img.shape[0]):
            metric.add_prediction(mask[i].cpu().numpy(), pred[i].cpu().numpy())
    return metric.calculate()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)

    config = get_config(args.dataset, data_root=args.data_root)
    if args.train_list is not None:
        config["train_list"] = args.train_list
    if args.val_list is not None:
        config["val_list"] = args.val_list
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.lr is not None:
        config["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config["weight_decay"] = args.weight_decay
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers

    model = ARMCLIP(args.backbone, device=device, clip_path=args.clip_path).to(device)
    templates = load_templates(args.templates)

    train_dataset = build_dataset(args.dataset, config, model, mode="train")
    val_dataset = build_dataset(args.dataset, config, model, mode="val")
    bg_text, fg_text = encode_dataset_text(model, train_dataset, templates, device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    criterion = torch.nn.BCEWithLogitsLoss()

    output = args.output or os.path.join(
        "outputs", f"arm_clip_{args.backbone.lower().replace('/', '_')}.pth"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    best_miou = -1.0
    num_classes = train_dataset.category_number + 1
    ignore_labels = IGNORE_MAP.get(args.dataset, [255])
    for epoch in range(config["epochs"]):
        loss = train_one_epoch(model, train_loader, bg_text, fg_text, optimizer, criterion, device)
        val_result = evaluate(model, val_loader, bg_text, fg_text, num_classes, ignore_labels, device)
        scheduler.step()
        miou = val_result["mIoU"]
        print(f"epoch {epoch + 1}/{config['epochs']} loss={loss:.4f} val_mIoU={miou * 100:.2f}")

        if miou > best_miou:
            best_miou = miou
            checkpoint = {
                "backbone": args.backbone,
                "mid_layers": model.mid_layers,
                "state_dict": arm_state_dict(model),
            }
            torch.save(checkpoint, output)

    print(f"best val_mIoU={best_miou * 100:.2f} saved={output}")


if __name__ == "__main__":
    main()
