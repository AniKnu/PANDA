"""Dinomaly-style feature reconstruction model on a frozen DINOv3 encoder.

Frozen DINOv3 ViT -> two groups of intermediate patch features
-> shared noisy MLP bottleneck -> shared Transformer decoder
-> per-token cosine distance between decoder output and encoder features.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PandaConfig:
    """Model hyper-parameters. Defaults are those of the final model in the paper."""

    dino_model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"

    # Decoder
    n_decoder_layers: int = 4
    decoder_nhead: int = 8
    decoder_mlp_ratio: float = 2.096974

    # Noisy bottleneck
    dropout_bottleneck: float = 0.136378

    # Hard-token mining in the loss
    hard_mining_k_percent: float = 33.329209
    hard_mining_shrink: float = 0.1

    # Image-level pooled score (mean of the top p% tokens); diagnostic only
    image_top_p_percent: float = 1.0

    # Inference: k x k average smoothing of the token grid before upsampling (0/1 = off)
    token_smooth_kernel: int = 3

    @classmethod
    def from_dict(cls, d: Dict) -> "PandaConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> Dict:
        return asdict(self)


class FeatureDecoder(nn.Module):
    """Lightweight pre-norm Transformer operating on patch tokens ``[B, N, D]``."""

    def __init__(self, d_model: int, nhead: int, num_layers: int, mlp_ratio: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.net = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_dino_encoder(model_name: str):
    """Load the DINOv3 backbone and its image processor from the Hugging Face Hub.

    The DINOv3 repositories are gated: accept the licence on the model page and
    log in (``hf auth login``) or export ``HF_TOKEN``.
    """
    from transformers import AutoImageProcessor, AutoModel

    token = os.environ.get("HF_TOKEN")
    encoder = AutoModel.from_pretrained(model_name, token=token)
    processor = AutoImageProcessor.from_pretrained(model_name, token=token)
    return encoder, processor


class PandaModel(nn.Module):
    """Frozen DINOv3 encoder -> noisy bottleneck -> token decoder -> feature discrepancy."""

    def __init__(self, cfg: PandaConfig):
        super().__init__()
        self.cfg = cfg

        self.encoder, self.processor = load_dino_encoder(cfg.dino_model_name)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        d_model = int(self.encoder.config.hidden_size)
        self.d_model = d_model

        self.bottleneck = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(p=cfg.dropout_bottleneck),
            nn.Linear(d_model, d_model),
        )

        self.decoder = FeatureDecoder(
            d_model=d_model,
            nhead=cfg.decoder_nhead,
            num_layers=cfg.n_decoder_layers,
            mlp_ratio=cfg.decoder_mlp_ratio,
        )

    def train(self, mode: bool = True) -> "PandaModel":
        super().train(mode)
        self.encoder.eval()  # the encoder is always frozen and deterministic
        return self

    def trainable_parameters(self) -> List[nn.Parameter]:
        return list(self.bottleneck.parameters()) + list(self.decoder.parameters())

    def layer_groups(self) -> Tuple[List[int], List[int]]:
        """The middle (up to) 8 encoder blocks, split into a lower and an upper group.

        Indices are 0-based block indices; for ViT-L/16 (24 blocks) this gives
        blocks 8-11 and 12-15, for ViT-S/16 (12 blocks) blocks 2-5 and 6-9.
        """
        L = int(self.encoder.config.num_hidden_layers)
        k = min(8, L)
        start = max(0, (L - k) // 2)
        mid = list(range(start, start + k))
        return mid[: len(mid) // 2], mid[len(mid) // 2 :]

    @property
    def patch_size(self) -> int:
        return int(getattr(self.encoder.config, "patch_size", 16))

    @staticmethod
    def _cosine_distance(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        a_n = a / a.norm(dim=-1, keepdim=True).clamp_min(eps)
        b_n = b / b.norm(dim=-1, keepdim=True).clamp_min(eps)
        return 1.0 - (a_n * b_n).sum(dim=-1)

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``pixel_values: [B,3,S,S]`` (already normalised).

        Returns ``anomaly_tokens [B, Np]`` (mean of the two group distances),
        ``pooled_score [B]``, and the per-group distances ``d1``, ``d2``.
        """
        with torch.no_grad():
            out = self.encoder(pixel_values=pixel_values, output_hidden_states=True)
            hidden_states = out.hidden_states

        # DINOv3 token sequence: [CLS] + register tokens + patch tokens
        start = 1 + int(getattr(self.encoder.config, "num_register_tokens", 0))

        def pick_group(group: List[int]) -> torch.Tensor:
            feats = [hidden_states[li + 1][:, start:, :] for li in group]
            return torch.stack(feats, dim=0).sum(dim=0)

        g1_idx, g2_idx = self.layer_groups()
        enc_g1 = pick_group(g1_idx)
        enc_g2 = pick_group(g2_idx)

        dec_g1 = self.decoder(self.bottleneck(enc_g1))
        dec_g2 = self.decoder(self.bottleneck(enc_g2))

        d1 = self._cosine_distance(dec_g1, enc_g1)
        d2 = self._cosine_distance(dec_g2, enc_g2)
        anomaly_tokens = 0.5 * (d1 + d2)

        p = max(0.1, float(self.cfg.image_top_p_percent))
        k = max(1, int(math.ceil(anomaly_tokens.shape[1] * (p / 100.0))))
        pooled = torch.topk(anomaly_tokens, k=k, dim=1).values.mean(dim=1)

        return {"anomaly_tokens": anomaly_tokens, "pooled_score": pooled, "d1": d1, "d2": d2}

    def training_loss(self, anomaly_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cosine reconstruction loss with hard-token mining.

        Per sample, the ``hard_mining_k_percent`` % best-reconstructed tokens are
        "easy". Easy tokens enter the loss value scaled by ``hard_mining_shrink``
        but are detached, so only hard tokens receive gradients. The sum is
        normalised by the number of hard tokens.
        """
        _, N = anomaly_tokens.shape
        k = max(1, int(math.ceil(N * (float(self.cfg.hard_mining_k_percent) / 100.0))))
        thresh = torch.kthvalue(anomaly_tokens, k, dim=1).values.unsqueeze(1)

        easy_mask = anomaly_tokens <= thresh
        hard_mask = ~easy_mask

        easy = anomaly_tokens.detach() * easy_mask.float() + anomaly_tokens * 0.0
        easy = easy * float(self.cfg.hard_mining_shrink)
        hard = anomaly_tokens * hard_mask.float()

        loss = (hard + easy).sum() / hard_mask.float().sum().clamp_min(1.0)
        return loss, hard_mask.float().mean()


@torch.no_grad()
def tokens_to_anomaly_map(anomaly_tokens: torch.Tensor, patch_size: int, smooth_kernel: int = 3) -> torch.Tensor:
    """``[B, Np]`` token distances -> ``[B, 1, S, S]`` map at the encoder input resolution.

    The tokens are reshaped to the patch grid, optionally smoothed with a
    ``k x k`` average filter (odd ``k >= 3``) and bilinearly upsampled to
    ``grid * patch_size``.
    """
    B, Np = anomaly_tokens.shape
    g = int(round(math.sqrt(Np)))
    if g * g != Np:
        g = int(math.floor(math.sqrt(Np)))
        h, w = g, Np // g
    else:
        h = w = g

    tok_map = anomaly_tokens.view(B, 1, h, w)
    k = int(smooth_kernel or 0)
    if k >= 3 and k % 2 == 1:
        tok_map = F.avg_pool2d(tok_map, kernel_size=k, stride=1, padding=k // 2)

    S = int(h * patch_size)
    return F.interpolate(tok_map, size=(S, S), mode="bilinear", align_corners=False)
