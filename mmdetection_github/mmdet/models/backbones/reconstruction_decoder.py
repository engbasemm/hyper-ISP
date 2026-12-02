"""
reconstruction_decoder.py
─────────────────────────────────────────────────────────────────────────────
JICP Y-Structure — Branch B: Reconstruction Decoder

Pipeline:
    HyperISP output (3ch) → AnalysisTransform → z (M ch, H/8 × W/8)
                                                  │
                                            EntropyBottleneck
                                            (quantisation + rate)
                                                  │
                                         SynthesisTransform → x_rec (3ch)

Design choices
──────────────
• AnalysisTransform / SynthesisTransform mirror each other (3 stages,
  total factor-8 spatial compression).
• GDN/IGDN activations are used when CompressAI is present; otherwise a
  GroupNorm + LeakyReLU fallback is used so the module runs without it.
• EntropyBottleneck has two implementations:
    – CompressAIBottleneck  (preferred, accurate rate via learned CDFs)
    – SimpleEntropyBottleneck (fallback, Laplacian rate proxy)
• VGGPerceptualLoss is an LPIPS proxy using frozen VGG-16 features up to
  relu3_3. It is optional (heavy) and disabled by default.
• The module is fully self-contained: call decoder(x_isp) during training
  to get (x_rec, rate), then decoder.compute_losses(...) for the loss dict.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Optional CompressAI ───────────────────────────────────────────────────────
try:
    from compressai.entropy_models import EntropyBottleneck as _CAEntropyBN
    from compressai.layers import GDN as _GDN
    HAS_COMPRESSAI = True
except ImportError:
    HAS_COMPRESSAI = False
    print("[ReconDecoder] CompressAI not found — using fallback GDN & simple entropy model.")


# =============================================================================
# Activation Layers
# =============================================================================

class GDNFallback(nn.Module):
    """GroupNorm + LeakyReLU stand-in for GDN/IGDN."""
    def __init__(self, channels: int, inverse: bool = False):
        super().__init__()
        num_groups = min(8, channels)
        self.norm = nn.GroupNorm(num_groups, channels, affine=True)
        self.act  = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x))


def _make_gdn(channels: int, inverse: bool = False, use_gdn: bool = True) -> nn.Module:
    """Factory that returns GDN/IGDN or the GroupNorm fallback."""
    if HAS_COMPRESSAI and use_gdn:
        return _GDN(channels, inverse=inverse)
    return GDNFallback(channels, inverse=inverse)


# =============================================================================
# Building Blocks
# =============================================================================

class ResidualBlock(nn.Module):
    """Standard residual block (no stride change)."""
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DownsampleBlock(nn.Module):
    """
    Strided conv (factor-2) → GDN → ResidualBlock.
    Used in AnalysisTransform.
    """
    def __init__(self, in_ch: int, out_ch: int, use_gdn: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 5, stride=2, padding=2)
        self.gdn  = _make_gdn(out_ch, inverse=False, use_gdn=use_gdn)
        self.res  = ResidualBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.gdn(self.conv(x)))


class UpsampleBlock(nn.Module):
    """
    Conv → PixelShuffle (factor-2) → IGDN → ResidualBlock.
    Used in SynthesisTransform. PixelShuffle avoids checkerboard artefacts
    common with ConvTranspose2d.
    """
    def __init__(self, in_ch: int, out_ch: int, use_gdn: bool = True):
        super().__init__()
        self.conv    = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)          # channels /4, H/W ×2
        self.igdn    = _make_gdn(out_ch, inverse=True, use_gdn=use_gdn)
        self.res     = ResidualBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.igdn(self.shuffle(self.conv(x))))


# =============================================================================
# Entropy Bottlenecks
# =============================================================================

class SimpleEntropyBottleneck(nn.Module):
    """
    Lightweight quantisation surrogate + Laplacian rate proxy.

    Training  : y_hat = y + U(-0.5, 0.5)  (enables gradients)
    Inference : y_hat = round(y)

    Rate      : estimated via per-channel Laplacian entropy model
                whose log-scale is a learnable parameter.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, y: torch.Tensor):
        """
        Returns
        -------
        y_hat : quantised / noisy latent  [B, C, H, W]
        rate  : total estimated bits per batch item  (scalar)
        """
        if self.training:
            y_hat = y + torch.empty_like(y).uniform_(-0.5, 0.5)
        else:
            y_hat = torch.round(y)

        scale = torch.exp(self.log_scale).clamp(min=1e-4)
        # -log₂ p(y_hat) under Laplacian(0, scale)
        log_p   = -torch.abs(y_hat) / scale - torch.log(2.0 * scale)
        rate    = -log_p.sum() / (y.shape[0] * math.log(2))
        return y_hat, rate

    def aux_loss(self) -> torch.Tensor:
        return torch.tensor(0.0)


class CompressAIBottleneck(nn.Module):
    """
    Wraps CompressAI's EntropyBottleneck.
    Provides the same (y_hat, rate) interface as SimpleEntropyBottleneck.
    """
    def __init__(self, channels: int):
        super().__init__()
        assert HAS_COMPRESSAI, "CompressAI is required for CompressAIBottleneck."
        self.bn = _CAEntropyBN(channels)

    def forward(self, y: torch.Tensor):
        y_hat, likelihoods = self.bn(y)
        rate = -torch.log(likelihoods).sum() / (math.log(2) * y.shape[0])
        return y_hat, rate

    def aux_loss(self) -> torch.Tensor:
        """Must be added to total loss; updates the quantile network inside CompressAI."""
        return self.bn.loss()


# =============================================================================
# Analysis Transform  (Encoder side of Branch B)
# =============================================================================

class AnalysisTransform(nn.Module):
    """
    Maps HyperISP RGB output → latent z.

    Stages: in_ch → N  (×2 DS) → N  (×2 DS) → M  (×2 DS)
    Total spatial downsampling: 8×
    """
    def __init__(
        self,
        in_channels: int = 3,
        N: int = 64,
        M: int = 16,
        use_gdn: bool = True,
    ):
        super().__init__()
        self.transform = nn.Sequential(
            DownsampleBlock(in_channels, N, use_gdn=use_gdn),
            DownsampleBlock(N, N, use_gdn=use_gdn),
            nn.Conv2d(N, M, 5, stride=2, padding=2),
            _make_gdn(M, inverse=False, use_gdn=use_gdn),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.transform(x)


# =============================================================================
# Synthesis Transform  (Decoder side of Branch B)
# =============================================================================

class SynthesisTransform(nn.Module):
    """
    Maps latent z → reconstructed RGB.

    Mirror of AnalysisTransform:
    Stages: M → N  (×2 US) → N  (×2 US) → N  (×2 US) → out_ch
    Total spatial upsampling: 8×

    Final Sigmoid ensures output is in [0, 1].
    """
    def __init__(
        self,
        out_channels: int = 3,
        N: int = 64,
        M: int = 16,
        use_gdn: bool = True,
    ):
        super().__init__()
        self.transform = nn.Sequential(
            UpsampleBlock(M, N, use_gdn=use_gdn),
            UpsampleBlock(N, N, use_gdn=use_gdn),
            UpsampleBlock(N, N, use_gdn=use_gdn),
            nn.Conv2d(N, out_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.transform(z)


# =============================================================================
# Perceptual Loss  (VGG-16 LPIPS proxy)
# =============================================================================

class VGGPerceptualLoss(nn.Module):
    """
    LPIPS proxy: L2 distance in VGG-16 relu3_3 feature space.
    Weights are permanently frozen — no gradient flows back through VGG.

    NOTE: VGG-16 is ~138 M parameters. Keep use_perceptual_loss=False unless
    you have sufficient GPU memory.
    """
    def __init__(self):
        super().__init__()
        import torchvision.models as _tvm
        vgg = _tvm.vgg16(weights=None)
        # relu3_3 is the 16th module (0-indexed) in vgg.features
        self.features = nn.Sequential(*list(vgg.features)[:16]).eval()
        for p in self.parameters():
            p.requires_grad_(False)

        # VGG expects ImageNet-normalised input
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self.features(self._normalise(x)),
                          self.features(self._normalise(target.detach())))


# =============================================================================
# ReconstructionDecoder  (Full Branch B module)
# =============================================================================

class ReconstructionDecoder(nn.Module):
    """
    Full JICP Branch B: ISP output → latent → reconstructed RGB.

    Parameters
    ----------
    in_channels      : channels of HyperISP output (3 for RGB)
    out_channels     : channels of reconstruction target (usually 3)
    N                : internal feature channels in analysis/synthesis transforms
    M                : latent channels (bottleneck width, controls compression)
    use_compressai   : use CompressAI EntropyBottleneck if available
    use_gdn          : use GDN/IGDN activations (requires CompressAI)
    use_perceptual   : attach VGGPerceptualLoss (heavy, off by default)

    Typical usage during training
    -----------------------------
        x_rec, rate = decoder(x_isp)
        losses = decoder.compute_losses(x_rec, target, rate, (H, W))
        # losses = {'mse': ..., 'bpp': ..., 'perceptual': ...}
    """

    def __init__(
        self,
        in_channels: int  = 3,
        out_channels: int = 3,
        N: int            = 64,
        M: int            = 16,
        use_compressai: bool   = True,
        use_gdn: bool          = True,
        use_perceptual: bool   = False,
    ):
        super().__init__()
        self.M = M

        self.analysis  = AnalysisTransform(in_channels, N, M, use_gdn)
        self.synthesis = SynthesisTransform(out_channels, N, M, use_gdn)

        # Entropy bottleneck selection
        if use_compressai and HAS_COMPRESSAI:
            self.bottleneck = CompressAIBottleneck(M)
            self._has_ca_bn  = True
        else:
            self.bottleneck = SimpleEntropyBottleneck(M)
            self._has_ca_bn  = False

        # Optional perceptual loss
        self.use_perceptual = use_perceptual
        if use_perceptual:
            self.perceptual = VGGPerceptualLoss()

    # ──────────────────────────────────────────────────────────────────────────

    def forward(self, x_isp: torch.Tensor):
        """
        Parameters
        ----------
        x_isp : HyperISP output [B, 3, H, W] in [0, 1]

        Returns
        -------
        x_rec : reconstructed RGB [B, 3, H, W] in [0, 1]
        rate  : estimated total bits per sample (scalar, differentiable)
        """
        z           = self.analysis(x_isp)
        z_hat, rate = self.bottleneck(z)
        x_rec       = self.synthesis(z_hat)
        return x_rec, rate

    # ──────────────────────────────────────────────────────────────────────────

    def aux_loss(self) -> torch.Tensor:
        """
        CompressAI auxiliary loss for updating the quantile networks.
        Must be added to the total loss (independently of the main loss).
        Returns 0.0 when using SimpleEntropyBottleneck.
        """
        return self.bottleneck.aux_loss()

    # ──────────────────────────────────────────────────────────────────────────

    def compute_losses(
        self,
        x_rec: torch.Tensor,
        x_target: torch.Tensor,
        rate: torch.Tensor,
        image_size: tuple | None = None,
    ) -> dict:
        """
        Compute all reconstruction-branch losses.

        Parameters
        ----------
        x_rec       : decoder output [B, 3, H, W]
        x_target    : reference image (ISP output or GT RGB) [B, 3, H, W]
        rate        : estimated bits from entropy bottleneck
        image_size  : (H, W) for bpp normalisation; falls back to x_rec dims

        Returns
        -------
        dict with keys: 'mse', 'bpp', 'perceptual'
        """
        H, W = image_size if image_size else x_rec.shape[2:]
        pixels = H * W

        losses = {
            "mse":        F.mse_loss(x_rec, x_target.detach()),
            "bpp":        rate / pixels,
            "perceptual": torch.zeros(1, device=x_rec.device, dtype=x_rec.dtype),
        }

        if self.use_perceptual and self.training:
            losses["perceptual"] = self.perceptual(x_rec, x_target)

        return losses
