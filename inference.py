"""Run ARM-CLIP inference on a single image."""

import argparse
import os
import re

import numpy as np
import torch
from PIL import Image

from config import load_templates
from model import ARMCLIP


def parse_args():
    parser = argparse.ArgumentParser(description="Single-image ARM-CLIP inference")
    parser.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16", "ViT-L/14"])
    parser.add_argument("--clip-path", default=None, help="Optional local OpenAI CLIP checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Trained ARM checkpoint")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--classes",
        required=True,
        help="Text file: first line is the background prompt, following lines are foreground classes",
    )
    parser.add_argument("--templates", default=None)
    parser.add_argument("--output", default="prediction.png")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    model = ARMCLIP(args.backbone, device=device, clip_path=args.clip_path).to(device)
    model.load_arm_weights(args.checkpoint)
    model.eval()

    with open(args.classes, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    background = re.split(r"[\s,]+", lines[0])
    categories = lines[1:]
    templates = load_templates(args.templates)

    bg_text = model.encode_text_prompts(background, templates).to(device)
    fg_text = model.encode_text_prompts(categories, templates).to(device)

    image = Image.open(args.image).convert("RGB")
    tensor = model.processor(image).unsqueeze(0).to(device)
    pred = model.predict(tensor, bg_text, fg_text)[0].cpu().numpy()

    # model.predict uses foreground indices 0..C-1 and background at C.
    num_fg = len(categories)
    mask = np.where(pred == num_fg, 0, pred + 1).astype(np.uint8)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    base, ext = os.path.splitext(args.output)
    np.save(base + ".npy", mask)
    if len(categories) < 255:
        Image.fromarray(mask).save(base + ".png")
    print(f"saved={base}.npy classes={len(categories)} image={image.size[0]}x{image.size[1]}")


if __name__ == "__main__":
    main()
