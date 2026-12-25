"""Attention Refinement Module (ARM) for CLIP-based open-vocabulary segmentation.

The CLIP backbone is kept frozen. ARM extracts intermediate patch features from
CLIP ViT layers, fuses them through a lightweight cross-/self-attention
refinement head, and projects the refined visual features with the text
embeddings to produce a residual refinement map.
"""

from collections import OrderedDict

import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as ttf
from PIL import Image
from timm.layers import LayerNorm2d


class ScaleBlockTransposed(nn.Module):
    """Learnable 2x upsampling block."""

    def __init__(self, embed_dim):
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=False
        )
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.norm(self.conv2(x))
        return x


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, dropout, attn_mask=None):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = nn.LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x, k=None, v=None):
        if self.attn_mask is not None:
            self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        if k is None and v is None:
            return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]
        return self.attn(x, k, v, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x, k=None, v=None):
        if k is None and v is None:
            x = x + self.attention(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x
        x = x + self.attention(self.ln_1(x), self.ln_1(k), self.ln_1(v))
        x = x + self.mlp(self.ln_2(x))
        return x


class RefinementModule(nn.Module):
    """Cross-attention + self-attention refinement followed by 4x upsampling."""

    def __init__(self, embed_dim, upsample_paces=2):
        super().__init__()
        self.upsample_head = nn.Sequential(
            *[ScaleBlockTransposed(embed_dim) for _ in range(upsample_paces)]
        )
        self.self_attention = nn.ModuleList(
            [ResidualAttentionBlock(embed_dim, 8, 0.1)]
        )
        self.ln1 = nn.LayerNorm(embed_dim)
        self.cross_attention = nn.ModuleList(
            [ResidualAttentionBlock(embed_dim, 4, 0.1)]
        )
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, F_mid, F_patch, text_emb):
        B, N, D = F_mid.shape
        text_emb = text_emb.repeat([B, 1, 1]).to(F_mid.dtype)
        F_patch = F_patch.to(F_mid.dtype)

        for attn in self.cross_attention:
            F_mid = F_mid + attn(F_mid, F_patch, F_patch)
        F_mid = self.ln2(F_mid)

        for attn in self.self_attention:
            F_mid = F_mid + attn(F_mid, F_mid, F_mid)
        F_mid = self.ln1(F_mid)

        F_mid = F_mid.transpose(1, 2).reshape(B, D, int(np.sqrt(N)), int(np.sqrt(N)))
        F_mid = self.upsample_head(F_mid)
        return torch.einsum("bdhw,bcd->bchw", F_mid, text_emb)


class ARMCLIP(nn.Module):
    """Frozen CLIP backbone with an Attention Refinement Module."""

    def __init__(self, backbone="ViT-B/16", device="cuda", clip_path=None, mid_layers=(3, 7)):
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.backbone = backbone
        self.mid_layers = list(mid_layers)

        clip_source = clip_path if clip_path is not None else backbone
        self.model, processor = clip.load(clip_source, self.device)
        self.tokenizer = clip.tokenize
        self.model.eval()

        self.logit_scale = self.model.logit_scale
        self.ps = int(self.model.visual.conv1.kernel_size[0])
        self.size = self.model.visual.input_resolution
        self.processor = ttf.Compose([self._resize] + processor.transforms[2:])

        self.D = self.model.visual.transformer.width
        self.D_proj = self.model.visual.output_dim
        self.L = self.model.visual.transformer.layers

        self.mid_mlp = nn.Sequential(
            nn.Linear(self.D * len(self.mid_layers), self.D),
            nn.GELU(),
            nn.Linear(self.D, self.D_proj),
        )
        self.refinement = RefinementModule(self.D_proj)
        self.alpha = nn.Parameter(torch.ones(1))

        for param in self.model.parameters():
            param.requires_grad = False

        self.modify()

    def modify(self):
        model_transformer = self.model.visual.transformer
        model_visual = self.model.visual

        def custom_attn(attn_layer, x, attn_mask=None):
            num_heads = attn_layer.num_heads
            _, bsz, embed_dim = x.size()
            head_dim = embed_dim // num_heads
            scale = head_dim ** -0.5

            q, k, v = F.linear(
                x, attn_layer.in_proj_weight, attn_layer.in_proj_bias
            ).chunk(3, dim=-1)
            q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
            k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
            v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)

            if attn_mask is not None:
                attn_mask /= torch.sum(attn_mask, dim=-2, keepdim=True)
                attn_mask /= torch.sum(attn_mask, dim=-1, keepdim=True)
                fused = (attn_mask + attn_mask.transpose(-2, -1)) / 2
                fused = fused - fused.mean(-2, keepdim=True)
                fused = torch.clamp(fused, 0)
                fused = fused / torch.sum(fused, dim=-1, keepdim=True)
                fused = fused.flatten(0, 1)
                attn_weights = torch.repeat_interleave(
                    fused, dim=0, repeats=v.shape[0] // fused.shape[0]
                )
            else:
                attn_weights = torch.bmm(q * scale, k.transpose(1, 2)).softmax(dim=-1)

            attn_output = torch.bmm(attn_weights, v)
            attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
            attn_output = attn_layer.out_proj(attn_output)
            return attn_output, attn_weights

        def forward_visual(x):
            h, w = x.shape[-2], x.shape[-1]
            pos_embed = self.upsample_pos_emb(
                model_visual.positional_embedding, (h // self.ps, w // self.ps)
            )
            x = model_visual.conv1(x)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            x = torch.cat(
                [
                    model_visual.class_embedding.to(x.dtype)
                    + torch.zeros(
                        x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                    ),
                    x,
                ],
                dim=1,
            )
            x = x + pos_embed.to(x.dtype)
            x = model_visual.ln_pre(x)
            x = x.permute(1, 0, 2)
            return model_transformer(x)

        def forward_transformer(x, attn_mask=None):
            attn_maps = 0
            img_features = torch.zeros(
                [self.L] + list(x.shape), device=x.device, dtype=x.dtype
            )
            F_mid = []
            for i in range(self.L - 1):
                ln_x = model_transformer.resblocks[i].ln_1(x)
                img_features[i] = ln_x
                ln_x, attn_map = model_transformer.resblocks[i].attn(
                    ln_x,
                    ln_x,
                    ln_x,
                    need_weights=True,
                    attn_mask=attn_mask,
                    average_attn_weights=False,
                )
                attn_maps = attn_maps + attn_map
                x = x + ln_x
                x = x + model_transformer.resblocks[i].mlp(
                    model_transformer.resblocks[i].ln_2(x)
                )
                if i in self.mid_layers:
                    F_mid.append(x.clone().detach())

            model_res = model_transformer.resblocks[-1]
            img_features[-1] = x
            for kth, feat in enumerate(img_features):
                ln_x, _ = custom_attn(
                    model_res.attn, model_res.ln_1(feat), attn_mask=attn_maps
                )
                img_features[kth] = ln_x

            img_features = model_visual.ln_post(img_features.squeeze())
            if model_visual.proj is not None:
                img_features = img_features @ model_visual.proj

            if img_features.ndim == 4:
                F_patch = img_features[-1].permute(1, 0, 2)
            else:
                F_patch = img_features[-1].unsqueeze(0)
            return F_mid, F_patch

        model_transformer.forward = forward_transformer
        model_visual.forward = forward_visual

    def _resize(self, image):
        width, height = image.size
        ratio = (self.size / height, self.size / width)
        width, height = width * ratio[1], height * ratio[0]
        w = int(width / self.ps + 0.5) * self.ps
        h = int(height / self.ps + 0.5) * self.ps
        return image.resize((w, h), Image.BICUBIC)

    @staticmethod
    def upsample_pos_emb(emb, new_size):
        first, emb = emb[:1, :], emb[1:, :]
        n, d = emb.size(0), emb.size(1)
        size = int(np.sqrt(n))
        emb = emb.permute(1, 0).view(1, d, size, size)
        emb = F.interpolate(emb, size=new_size, mode="bilinear")
        emb = emb.view(d, -1).contiguous().permute(1, 0)
        emb = torch.cat([first, emb], 0)
        return emb.half()

    def encode_text_prompts(self, labels, templates):
        embeddings = []
        for label in labels:
            prompts = [t.format(label) for t in templates]
            tokens = self.tokenizer(prompts).to(self.device)
            with torch.no_grad():
                text_feats = self.model.encode_text(tokens)
            text_feats = F.normalize(text_feats, dim=-1).mean(dim=0)
            embeddings.append(text_feats)
        return torch.stack(embeddings, dim=0)

    def segment(self, x, text_emb):
        x = x / x.norm(dim=-1, keepdim=True)
        norm_text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        logits = self.logit_scale.exp() * x @ norm_text_emb.to(x.dtype).t()
        return logits.softmax(dim=-1), logits

    def forward(self, x, bg_text, fg_text):
        """Return final segmentation logits [B, C+1, H, W] with background last."""
        text_emb = torch.cat([fg_text, bg_text], dim=0)
        B, _, H, W = x.shape
        grid_h, grid_w = H // self.ps, W // self.ps

        with torch.no_grad():
            F_mid, clip_features = self.model.encode_image(x)
            clip_features = clip_features[:, 1:, :]
            F_mid = torch.cat(F_mid, dim=-1)

        F_mid = F_mid.permute(1, 0, 2)[:, 1:, :]
        F_mid = self.mid_mlp(F_mid.float())

        s_coarse_soft, _ = self.segment(clip_features, text_emb)
        s_coarse_soft = s_coarse_soft.permute(0, 2, 1)
        M_coarse = s_coarse_soft.reshape(B, -1, grid_h, grid_w)
        M_coarse = F.interpolate(
            M_coarse, (H // 2, W // 2), mode="bilinear", align_corners=False
        )

        M_refinement = self.refinement(F_mid, clip_features, text_emb)
        M_refinement = F.interpolate(
            M_refinement, (H // 2, W // 2), mode="bilinear", align_corners=False
        )

        M_final = self.alpha * M_refinement + M_coarse
        return F.interpolate(M_final, (H, W), mode="bilinear", align_corners=False)

    @torch.no_grad()
    def predict(self, x, bg_text, fg_text):
        """Return predicted label maps with background at index 0."""
        logits = self.forward(x, bg_text, fg_text)
        probs = logits.softmax(dim=1)
        fg_probs = probs[:, : fg_text.shape[0]]
        bg_score = 1 - fg_probs.amax(dim=1, keepdim=True)
        return torch.cat([fg_probs, bg_score], dim=1).argmax(dim=1)

    def load_arm_weights(self, path, map_location="cpu"):
        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        except Exception:
            checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))

        own = self.state_dict()
        arm_keys = {k for k in own if not k.startswith("model.")}
        arm_state = {k: v for k, v in state_dict.items() if k in arm_keys}
        missing = arm_keys - set(arm_state)
        if missing:
            raise RuntimeError(f"Missing ARM parameters in checkpoint: {sorted(missing)[:8]}")
        self.load_state_dict(arm_state, strict=False)
