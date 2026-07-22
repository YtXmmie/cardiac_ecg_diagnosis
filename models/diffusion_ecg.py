"""Latent Diffusion Model for ECG (ECG-LDM).

Uses ECGMAE as the VAE backbone (encoder + decoder) and adds a lightweight
diffusion transformer in the latent space. After pretraining the encoder
weights can be extracted into an ECGEncoder(strategy='mae') for downstream
tasks — identical interface to the existing MAE strategy.

Reference design:
- Stable Diffusion (Rombach et al., CVPR 2022): latent diffusion with VAE
- Diffusion with masked representation (ICML 2023)
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import PatchEmbed1D, TransformerBlock
from .mae import ECGMAE


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion time steps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] integer time steps
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)  # [B, half_dim]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # [B, dim]
        return emb


class TimestepEmbedder(nn.Module):
    """MLP that converts a time-step embedding into a conditioning vector."""

    def __init__(self, embed_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_embed(t)  # [B, hidden_dim]
        return self.mlp(emb)       # [B, embed_dim]


class LatentDiffusionTransformer(nn.Module):
    """Lightweight diffusion transformer that operates in latent space.

    Similar to a TransformerBlock stack but conditioned on diffusion time step.
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.time_embedder = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.use_checkpoint = use_checkpoint

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: noisy latent [B, L, D]
            t: time steps [B]
        Returns:
            predicted noise [B, L, D]
        """
        t_cond = self.time_embedder(t).unsqueeze(1)  # [B, 1, D]
        x = z + t_cond  # broadcast time conditioning to all tokens
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.norm(x)
        return x


class ECGDiffusion(nn.Module):
    """Latent Diffusion Model for ECG signals.

    Reuses ECGMAE as the VAE backbone. Training:
      1. Encode x -> latent z via ECGMAE encoder
      2. Add noise to z according to diffusion schedule
      3. Diffusion transformer predicts noise
      4. ECGMAE decoder reconstructs x from denoised latent

    After pretraining the encoder weights (patch_embed, pos_embed, encoder_blocks,
    encoder_norm) are extracted into an ECGEncoder(strategy='mae') exactly like
    the standard MAE strategy.

    Args:
        img_size: (leads, time) — default (12, 1000)
        patch_size: (lead_patch, time_patch) — default (1, 20)
        embed_dim: encoder dimension (768)
        encoder_depth: number of encoder Transformer blocks (12)
        encoder_num_heads: encoder attention heads (12)
        decoder_embed_dim: decoder dimension (512)
        decoder_depth: decoder Transformer blocks (8)
        decoder_num_heads: decoder attention heads (16)
        diffusion_depth: diffusion transformer blocks (6)
        diffusion_num_heads: diffusion attention heads (12)
        num_timesteps: diffusion steps (1000)
        beta_schedule: 'cosine' or 'linear'
    """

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
        diffusion_depth: int = 6,
        diffusion_num_heads: int = 12,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        self.patch_len = patch_size[0] * patch_size[1]

        # ---- VAE backbone (reuses ECGMAE architecture) ----
        # We instantiate a full ECGMAE so we can reuse its encoder/decoder
        self.mae = ECGMAE(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            encoder_depth=encoder_depth,
            encoder_num_heads=encoder_num_heads,
            decoder_embed_dim=decoder_embed_dim,
            decoder_depth=decoder_depth,
            decoder_num_heads=decoder_num_heads,
            mask_ratio=0.0,  # diffusion does not use MAE masking
        )

        # Expose encoder components for easy access
        self.patch_embed = self.mae.patch_embed
        self.pos_embed = self.mae.pos_embed
        self.encoder_blocks = self.mae.encoder_blocks
        self.encoder_norm = self.mae.encoder_norm
        self.decoder_embed = self.mae.decoder_embed
        self.decoder_pos_embed = self.mae.decoder_pos_embed
        self.decoder_blocks = self.mae.decoder_blocks
        self.decoder_norm = self.mae.decoder_norm
        self.reconstruction_head = self.mae.reconstruction_head

        # ---- Diffusion transformer in latent space ----
        self.diffusion_model = LatentDiffusionTransformer(
            dim=embed_dim,
            depth=diffusion_depth,
            num_heads=diffusion_num_heads,
            use_checkpoint=use_checkpoint,
        )

        # ---- Noise schedule ----
        self.register_buffer("betas", self._get_beta_schedule(beta_schedule, num_timesteps))
        alphas = 1.0 - self.betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    # ------------------------------------------------------------------
    # Noise schedule helpers
    # ------------------------------------------------------------------
    def _get_beta_schedule(self, schedule: str, timesteps: int) -> torch.Tensor:
        if schedule == "linear":
            beta_start = 0.0001
            beta_end = 0.02
            return torch.linspace(beta_start, beta_end, timesteps)
        elif schedule == "cosine":
            return self._cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule}")

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule as in Improved DDPM (Nichol & Dhariwal, 2021)."""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    # ------------------------------------------------------------------
    # Forward diffusion (training)
    # ------------------------------------------------------------------
    def q_sample(self, z_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        """Forward diffusion: z_t = sqrt(ᾱ_t) z_0 + sqrt(1-ᾱ_t) ε."""
        if noise is None:
            noise = torch.randn_like(z_0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_alpha * z_0 + sqrt_one_minus * noise, noise

    # ------------------------------------------------------------------
    # Encoder / Decoder (reuse MAE parts)
    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ECG [B, C, T] -> latent [B, L, D]."""
        x = x.unsqueeze(1)  # [B, 1, C, T]
        x = self.patch_embed(x)  # [B, L, D]
        x = x + self.pos_embed
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)
        return x

    def decode(self, z: torch.Tensor, x_shape: Tuple[int, int, int]) -> torch.Tensor:
        """Decode latent [B, L, D] -> ECG [B, C, T]."""
        x = self.decoder_embed(z)  # [B, L, decoder_dim]
        x = x + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)
        pred_patches = self.reconstruction_head(x)  # [B, L, patch_len]
        return self.unpatchify(pred_patches, x_shape)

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

    # ------------------------------------------------------------------
    # Forward pass (training)
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, t: torch.Tensor = None, return_pred_x: bool = True):
        """
        Training forward pass:
          x: [B, C, T]
          t: [B] time steps (optional; sampled internally if None)
          return_pred_x: if False, skip the signal-space decoder (saves memory/time
                         when the auxiliary signal loss weight is 0).
        Returns:
          pred_noise: [B, L, D] — predicted noise in latent space
          true_noise: [B, L, D] — ground-truth noise
          z_0: [B, L, D] — clean latent encoding
          pred_x: [B, C, T] — reconstructed signal (None if return_pred_x=False)
          t: [B] sampled time steps
        """
        B, C, T = x.shape
        z_0 = self.encode(x)  # [B, L, D]

        if t is None:
            t = torch.randint(0, self.num_timesteps, (B,), device=x.device)

        # Add noise to latent
        z_t, true_noise = self.q_sample(z_0, t)  # [B, L, D]

        # Predict noise
        pred_noise = self.diffusion_model(z_t, t)  # [B, L, D]

        if not return_pred_x:
            return pred_noise, true_noise, z_0, None, t

        # Optional: one-step denoised reconstruction for auxiliary signal loss
        # z_pred = (z_t - sqrt(1-ᾱ_t) * pred_noise) / sqrt(ᾱ_t)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        z_pred = (z_t - sqrt_one_minus * pred_noise) / sqrt_alpha
        pred_x = self.decode(z_pred, (B, C, T))

        return pred_noise, true_noise, z_0, pred_x, t

    # ------------------------------------------------------------------
    # Inference / sampling (DDPM-style, not used during training)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, x_noisy: torch.Tensor, steps: int = None) -> torch.Tensor:
        """Denoise a noisy ECG signal. Not used for feature extraction."""
        if steps is None:
            steps = self.num_timesteps
        B, C, T = x_noisy.shape
        z = self.encode(x_noisy)
        for t in reversed(range(steps)):
            t_tensor = torch.full((B,), t, device=x_noisy.device, dtype=torch.long)
            pred_noise = self.diffusion_model(z, t_tensor)
            # Simplified DDPM update (full implementation would use posterior variance)
            alpha = self.alphas[t]
            alpha_cumprod = self.alphas_cumprod[t]
            z = (z - (1 - alpha) / torch.sqrt(1 - alpha_cumprod) * pred_noise) / torch.sqrt(alpha)
        return self.decode(z, (B, C, T))

    # ------------------------------------------------------------------
    # Encoder weight extraction (identical interface to ECGMAE)
    # ------------------------------------------------------------------
    def encoder_state_dict(self):
        """Return state dict containing only encoder parameters for downstream tasks."""
        keys = ["patch_embed", "pos_embed", "encoder_blocks", "encoder_norm"]
        return {k: v for k, v in self.state_dict().items() if any(k.startswith(p) for p in keys)}
