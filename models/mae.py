"""
Masked Autoencoder for ECG (ECCL-style).

Reference: MICCAI 2024 - Ding et al.
The encoder is a standard ViT; the decoder is lightweight and reconstructs
masked patches. Only masked positions contribute to the MSE loss.
"""

from typing import Tuple

import torch
import torch.nn as nn

from .encoders import PatchEmbed1D, TransformerBlock


class ECGMAE(nn.Module):
    def __init__(
        self,
        img_size: Tuple[int, int] = (12, 1000),
        patch_size: Tuple[int, int] = (1, 20),
        embed_dim: int = 768,
        encoder_depth: int = 12,
        encoder_num_heads: int = 12,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        mask_ratio: float = 0.75,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        self.patch_len = patch_size[0] * patch_size[1]

        # Encoder
        self.patch_embed = PatchEmbed1D(
            img_size=img_size, patch_size=patch_size, in_chans=1, embed_dim=embed_dim
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.encoder_blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, encoder_num_heads, mlp_ratio=4.0) for _ in range(encoder_depth)]
        )
        self.encoder_norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # Decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, decoder_embed_dim))
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

        self.decoder_blocks = nn.ModuleList(
            [
                TransformerBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio=4.0)
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.reconstruction_head = nn.Linear(decoder_embed_dim, self.patch_len)

    def random_masking(self, x: torch.Tensor):
        """Random masking. Returns visible tokens, mask, restore indices, kept indices."""
        B, L, D = x.shape
        num_masked = int(L * self.mask_ratio)
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, : L - num_masked]
        x_visible = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

        mask = torch.ones([B, L], device=x.device)
        mask[:, : L - num_masked] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_visible, mask, ids_restore, ids_keep

    def forward(self, x: torch.Tensor):
        """
        x: [B, C, T]
        returns:
            pred: [B, C, T] reconstructed signal
            mask: [B, L] binary mask (1 = masked)
            latent: [B, Lv, D] encoder output on visible tokens
        """
        B, C, T = x.shape
        x_patches = self.patch_embed(x.unsqueeze(1))  # [B, L, D]
        x_patches = x_patches + self.pos_embed

        # Masking
        x_visible, mask, ids_restore, ids_keep = self.random_masking(x_patches)

        # Encoder on visible patches
        for block in self.encoder_blocks:
            x_visible = block(x_visible)
        latent = self.encoder_norm(x_visible)

        # Decoder
        x_decoder = self.decoder_embed(latent)
        mask_tokens = self.mask_token.expand(B, self.num_patches - x_visible.shape[1], -1)
        x_decoder = torch.cat([x_decoder, mask_tokens], dim=1)
        x_decoder = torch.gather(
            x_decoder,
            dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x_decoder.shape[2]),
        )
        x_decoder = x_decoder + self.decoder_pos_embed

        for block in self.decoder_blocks:
            x_decoder = block(x_decoder)
        x_decoder = self.decoder_norm(x_decoder)

        pred_patches = self.reconstruction_head(x_decoder)  # [B, L, patch_len]
        pred = self.unpatchify(pred_patches, (B, C, T))
        return pred, mask, latent

    def encoder_state_dict(self):
        """Return state dict containing only encoder parameters."""
        keys = ["patch_embed", "pos_embed", "encoder_blocks", "encoder_norm"]
        return {k: v for k, v in self.state_dict().items() if any(k.startswith(p) for p in keys)}

    def unpatchify(self, patches: torch.Tensor, x_shape: Tuple[int, int, int]) -> torch.Tensor:
        """Convert patch predictions back to [B, C, T]."""
        B, C, T = x_shape
        pC, pT = self.patch_size
        nC = C // pC
        nT = T // pT
        patches = patches.reshape(B, nC, nT, pC, pT)
        patches = patches.permute(0, 1, 3, 2, 4).contiguous()  # [B, nC, pC, nT, pT]
        reconstructed = patches.reshape(B, C, T)
        return reconstructed

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [B, C, T] to patches [B, L, patch_len]."""
        B, C, T = x.shape
        pC, pT = self.patch_size
        nC = C // pC
        nT = T // pT
        x = x.reshape(B, nC, pC, nT, pT)
        x = x.permute(0, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, nC * nT, pC * pT)
        return x
