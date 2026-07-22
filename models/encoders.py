"""
Encoders for ECG and CXR modalities.

ECGEncoder supports two strategies:
  - 'contrastive': 1D ResNet backbone for CroMoTEX-style contrastive pretraining.
  - 'mae':         ViT backbone used as the encoder of an ECG-MAE (ECCL-style).

CXREncoder uses torchvision ResNet50 pretrained on ImageNet.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1D ResNet building blocks (contrastive strategy)
# ---------------------------------------------------------------------------

class Conv1dSamePadding(nn.Conv1d):
    """1D convolution with 'same' padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stride = self.stride if isinstance(self.stride, tuple) else (self.stride,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_length = x.shape[-1]
        out_length = math.ceil(in_length / self.stride[0])
        pad = max((out_length - 1) * self.stride[0] + self.kernel_size[0] - in_length, 0)
        pad_left = pad // 2
        pad_right = pad - pad_left
        x = F.pad(x, (pad_left, pad_right))
        return super().forward(x)


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, kernel_size=16, groups=1):
        super().__init__()
        self.conv1 = Conv1dSamePadding(
            in_planes, planes, kernel_size=kernel_size, stride=stride, groups=groups, bias=False
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv1dSamePadding(
            planes, planes, kernel_size=kernel_size, stride=1, groups=groups, bias=False
        )
        self.bn2 = nn.BatchNorm1d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                Conv1dSamePadding(
                    in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm1d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet1D(nn.Module):
    """Small 1D ResNet for ECG.

    Args:
        in_channels: number of ECG leads (default 12).
        base_filters: width of the first stage.
        kernel_size: kernel size for residual blocks.
        stride: initial downsampling stride.
        groups: grouped convolutions (1 = standard).
        n_block: number of residual blocks.
        output_channels: final feature dimension.
    """

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 16,
        stride: int = 2,
        groups: int = 1,
        n_block: int = 8,
        output_channels: int = 512,
    ):
        super().__init__()
        self.in_planes = base_filters
        self.output_channels = output_channels

        self.conv1 = Conv1dSamePadding(
            in_channels, base_filters, kernel_size=kernel_size, stride=stride, bias=False
        )
        self.bn1 = nn.BatchNorm1d(base_filters)
        self.relu = nn.ReLU(inplace=True)

        layers = []
        for i in range(n_block):
            layers.append(
                BasicBlock1D(
                    self.in_planes,
                    base_filters,
                    stride=(stride if i == 0 else 1),
                    kernel_size=kernel_size,
                    groups=groups,
                )
            )
            self.in_planes = base_filters * BasicBlock1D.expansion
        self.residual_layers = nn.Sequential(*layers)

        self.final_conv = Conv1dSamePadding(
            self.in_planes, output_channels, kernel_size=1, stride=1, bias=False
        )
        self.final_bn = nn.BatchNorm1d(output_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.residual_layers(x)
        x = self.relu(self.final_bn(self.final_conv(x)))
        return x  # [B, output_channels, L']


# ---------------------------------------------------------------------------
# ViT building blocks (MAE strategy)
# ---------------------------------------------------------------------------

class PatchEmbed1D(nn.Module):
    """Patchify ECG [B, 1, C, T] -> [B, L, embed_dim] using a 2D-like 1D conv.

    The ECG is treated as a single-channel image of shape (leads, time).
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (12, 1000),
        patch_size: Tuple[int, int] = (1, 20),
        in_chans: int = 1,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, C, T]
        x = self.proj(x)  # [B, embed_dim, C//pC, T//pT]
        x = x.flatten(2).transpose(1, 2)  # [B, L, embed_dim]
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, attn_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# ECG Encoder
# ---------------------------------------------------------------------------

class ECGEncoder(nn.Module):
    """ECG encoder with selectable strategy.

    Args:
        strategy: 'contrastive' (1D ResNet) or 'mae' (ViT encoder used by MAE).
        input_channels: ECG leads (12).
        signal_length: signal length (5000).
        patch_size: patch temporal size for ViT (50).
        embed_dim: ViT embedding dimension (768).
        depth: number of Transformer blocks (12).
        num_heads: number of attention heads (12).
        feature_dim: final feature dimension (512).
    """

    def __init__(
        self,
        strategy: str = "contrastive",
        input_channels: int = 12,
        signal_length: int = 1000,
        patch_size: int = 20,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.strategy = strategy
        self.feature_dim = feature_dim
        self.input_channels = input_channels
        self.signal_length = signal_length

        if strategy == "contrastive":
            self.backbone = ResNet1D(
                in_channels=input_channels,
                base_filters=64,
                kernel_size=16,
                stride=2,
                groups=1,
                n_block=8,
                output_channels=feature_dim,
            )
        elif strategy == "mae":
            self.patch_embed = PatchEmbed1D(
                img_size=(input_channels, signal_length),
                patch_size=(1, patch_size),
                in_chans=1,
                embed_dim=embed_dim,
            )
            self.num_patches = self.patch_embed.num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.blocks = nn.ModuleList(
                [TransformerBlock(embed_dim, num_heads, mlp_ratio=4.0) for _ in range(depth)]
            )
            self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
            self.feature_proj = nn.Linear(embed_dim, feature_dim)
        else:
            raise ValueError(f"Unknown ECG encoder strategy: {strategy}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, T] -> features [B, feature_dim]."""
        if self.strategy == "contrastive":
            features = self.backbone(x)  # [B, feature_dim, L']
            features = F.adaptive_avg_pool1d(features, 1).squeeze(-1)  # [B, feature_dim]
        elif self.strategy == "mae":
            x = x.unsqueeze(1)  # [B, 1, C, T]
            x = self.patch_embed(x)  # [B, L, embed_dim]
            x = x + self.pos_embed
            for block in self.blocks:
                x = block(x)
            x = self.norm(x)
            features = x.mean(dim=1)  # [B, embed_dim]
            features = self.feature_proj(features)  # [B, feature_dim]
        return features

    def get_mae_encoder_parts(self):
        """Return patch_embed, pos_embed, blocks, norm for ECGMAE."""
        assert self.strategy == "mae"
        return self.patch_embed, self.pos_embed, self.blocks, self.norm


# ---------------------------------------------------------------------------
# CXR Encoder
# ---------------------------------------------------------------------------

class CXREncoder(nn.Module):
    """CXR encoder based on torchvision ResNet50.

    Output dimension is controlled by feature_dim (default 512).
    """

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim

        if backbone == "resnet50":
            import torchvision.models as models

            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.resnet50(weights=weights)
            self.backbone = nn.Sequential(*list(base.children())[:-1])
            in_features = 2048
        else:
            raise ValueError(f"Unsupported CXR backbone: {backbone}")

        self.proj = nn.Linear(in_features, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.flatten(1)
        features = self.proj(features)
        return features
