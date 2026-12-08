"""Controlled baselines specified in Section VI-A (output months via the same dict API).

Published literature numbers (BoNet, Larson, Chu, Pan, Liu, Mao, Kim, Lou) remain separate
in evaluation_service.LITERATURE_SEEDS. Here we provide clean PyTorch implementations of:
  - resnet18      : Image-only ResNet-18 control
  - resnet50      : Image-only ResNet-50 control
  - effnet_concat : EfficientNetV2-S + concatenation metadata fusion (Kim et al.-style)
  - effnet_xattn  : EfficientNetV2-S + sex-query cross-attention fusion
  - attn_cnn      : Attention-guided spatial pooling CNN + ordinal LDL head (Chen et al.-style)
  - transformer   : Two-stage region-token Transformer encoder + sex token (Mao et al.-style)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights, resnet50, ResNet50_Weights
from .model import effnet_features, NUM_BINS


def _out(raw, male):
    return {"pred": 120.0 + 50.0 * raw.squeeze(-1), "std": torch.zeros_like(male), "heat": None, "coords": None}


class ResNet18Reg(nn.Module):
    """Image-only regression (no sex)."""

    def __init__(self, pretrained=True, **_):
        super().__init__()
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(512, 1)
        self.m = m
        self.cfg = dict(pretrained=pretrained)

    def backbone_params(self):
        return [p for n, p in self.m.named_parameters() if not n.startswith("fc")]

    def other_params(self):
        return list(self.m.fc.parameters())

    def forward(self, img, male, chron=None, chron_mask=None):
        return _out(self.m(img), male)


class ResNet50Reg(nn.Module):
    """Image-only ResNet-50 baseline (Larson et al.-style)."""

    def __init__(self, pretrained=True, **_):
        super().__init__()
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(2048, 1)
        self.m = m
        self.cfg = dict(pretrained=pretrained)

    def backbone_params(self):
        return [p for n, p in self.m.named_parameters() if not n.startswith("fc")]

    def other_params(self):
        return list(self.m.fc.parameters())

    def forward(self, img, male, chron=None, chron_mask=None):
        return _out(self.m(img), male)


class EffNetConcat(nn.Module):
    """EfficientNetV2-S + concatenation fusion of sex (Kim et al.-style)."""

    def __init__(self, pretrained=True, **_):
        super().__init__()
        self.backbone = effnet_features(pretrained)
        self.sex = nn.Sequential(nn.Linear(1, 32), nn.ReLU(True))
        self.head = nn.Sequential(nn.Linear(1280 + 32, 512), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(512, 1))
        self.cfg = dict(pretrained=pretrained)

    def backbone_params(self):
        return list(self.backbone.parameters())

    def other_params(self):
        return list(self.sex.parameters()) + list(self.head.parameters())

    def forward(self, img, male, chron=None, chron_mask=None):
        f = self.backbone(img).mean((2, 3))
        return _out(self.head(torch.cat([f, self.sex(male.unsqueeze(-1))], -1)), male)


class EffNetXAttn(nn.Module):
    """Cross-attention fusion: a sex-derived query attends over image tokens."""

    def __init__(self, pretrained=True, dim=512, **_):
        super().__init__()
        self.backbone = effnet_features(pretrained)
        self.proj = nn.Conv2d(1280, dim, 1)
        self.q = nn.Sequential(nn.Linear(1, dim), nn.ReLU(True), nn.Linear(dim, dim))
        self.attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(256, 1))
        self.cfg = dict(pretrained=pretrained)

    def backbone_params(self):
        return list(self.backbone.parameters())

    def other_params(self):
        ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def forward(self, img, male, chron=None, chron_mask=None):
        tok = self.proj(self.backbone(img)).flatten(2).transpose(1, 2)
        o, _ = self.attn(self.q(male.unsqueeze(-1)).unsqueeze(1), tok, tok)
        return _out(self.head(o.squeeze(1)), male)


class AttnGuidedCNN(nn.Module):
    """Attention-guided spatial pooling CNN with label distribution learning (Chen et al.-style)."""

    def __init__(self, pretrained=True, num_bins=NUM_BINS, **_):
        super().__init__()
        self.ordinal = True
        self.backbone = effnet_features(pretrained)
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(1280, 256, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(256, 4, 1),
        )
        self.sex = nn.Sequential(nn.Linear(1, 64), nn.ReLU(True))
        self.head = nn.Sequential(
            nn.Linear(1280 * 4 + 64, 512),
            nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(512, num_bins),
        )
        self.register_buffer("bins", torch.arange(1, num_bins + 1, dtype=torch.float32))
        self.cfg = dict(pretrained=pretrained, ordinal=True)

    def backbone_params(self):
        return list(self.backbone.parameters())

    def other_params(self):
        ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def forward(self, img, male, chron=None, chron_mask=None):
        feat = self.backbone(img)  # B, 1280, H, W
        B, C, H, W = feat.shape
        att = torch.softmax(self.spatial_attn(feat).flatten(2), dim=-1)  # B, 4, HW
        pooled = torch.bmm(att, feat.flatten(2).transpose(1, 2)).reshape(B, 4 * C)
        logits = self.head(torch.cat([pooled, self.sex(male.unsqueeze(-1))], -1))
        p = torch.softmax(logits.float(), -1)
        mean = (p * self.bins).sum(-1)
        var = (p * (self.bins - mean.unsqueeze(-1)) ** 2).sum(-1)
        return {
            "logits": logits,
            "probs": p,
            "pred": mean,
            "std": var.clamp_min(1e-8).sqrt(),
            "heat": None,
            "coords": None,
        }


class TwoStageTransformer(nn.Module):
    """Two-stage spatial-patch + Transformer encoder with sex token (Mao et al.-style)."""

    def __init__(self, pretrained=True, dim=256, layers=3, heads=4, **_):
        super().__init__()
        self.backbone = effnet_features(pretrained)
        self.stage1_mask = nn.Sequential(nn.Conv2d(1280, 128, 3, padding=1), nn.ReLU(True), nn.Conv2d(128, 1, 1))
        self.proj = nn.Conv2d(1280, dim, 1)
        self.pos_emb = nn.Parameter(torch.randn(1, 12 * 12, dim) * 0.02)
        self.sex_token = nn.Sequential(nn.Linear(1, dim), nn.ReLU(True), nn.Linear(dim, dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.ReLU(True), nn.Linear(128, 1))
        self.cfg = dict(pretrained=pretrained, dim=dim, layers=layers, heads=heads)

    def backbone_params(self):
        return list(self.backbone.parameters())

    def other_params(self):
        ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def forward(self, img, male, chron=None, chron_mask=None):
        feat = self.backbone(img)  # B, 1280, Hf, Wf
        gate = torch.sigmoid(self.stage1_mask(feat))
        refined = feat * (0.5 + gate)
        tok = self.proj(refined).flatten(2).transpose(1, 2)  # B, N, dim
        if tok.shape[1] == self.pos_emb.shape[1]:
            tok = tok + self.pos_emb
        else:
            pos = F.interpolate(self.pos_emb.transpose(1, 2).reshape(1, -1, 12, 12), size=feat.shape[-2:], mode="bilinear", align_corners=False)
            tok = tok + pos.flatten(2).transpose(1, 2)
        sex_tok = self.sex_token(male.unsqueeze(-1)).unsqueeze(1)
        seq = torch.cat([sex_tok, tok], dim=1)
        z = self.encoder(seq)[:, 0, :]
        return _out(self.head(z), male)
