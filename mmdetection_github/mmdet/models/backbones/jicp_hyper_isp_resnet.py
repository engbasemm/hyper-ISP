"""
jicp_hyper_isp_resnet.py
─────────────────────────────────────────────────────────────────────────────
JICP Y-Structure: JICPHyperISPResNet

Extends HyperISPResNet with Branch B (Reconstruction Decoder), implementing
the full "Y-Structure" from the JICP paper:

                  ┌─── RAW Input ───┐
                  ▼                 
          HyperISPAdapter           
          (Neural ISP Stem)         
                  │                 
       ┌──────────┴──────────┐      
       │ Branch A            │ Branch B
       │ (Perception)        │ (Reconstruction)
       ▼                     ▼
    ResNet                AnalysisTransform
    + FPN / Head          → z (latent, H/8 × W/8)
    → Det. Losses         → EntropyBottleneck (rate)
                          → SynthesisTransform
                          → x_rec (reconstructed RGB)

Training Flow
─────────────
1. RAW → HyperISP → x_isp  (shared stem, always runs)
2. Branch B: x_isp → decode → x_rec  (runs during training only by default)
3. Branch A: x_isp → ResNet → feature maps  (always runs)
4. Reconstruction losses are stored in self.jicp_loss_dict / _jicp_loss_tensor
5. The training script (or a custom detector hook) calls get_jicp_loss() and
   adds it to the detection loss before .backward()

Inference Flow
──────────────
Branch B is disabled at inference (recon_train_only=True default).
Zero latency overhead vs. HyperISPResNet.

mmdet Config Example
────────────────────
model = dict(
    type='FCOS',  # or FasterRCNN, YOLOX, etc.
    backbone=dict(
        type='JICPHyperISPResNet',
        depth=18,
        bit_depth=14,
        # Reconstruction decoder
        use_reconstruction=True,
        recon_N=64,
        recon_M=16,
        recon_use_compressai=True,
        recon_target='isp_output',    # self-supervised (no GT RGB needed)
        recon_loss_weight=0.1,        # scale vs. detection loss
        # Joint loss
        use_uncertainty_weighting=True,
        # Visualisation
        vis_subdir='jicp_r18',
        vis_interval=200,
        ...
    ),
    ...
)

Custom Training Loop Integration
─────────────────────────────────
See `training_hook_example` at the bottom of this file for how to retrieve
and combine JICP losses with mmdet's standard detection losses.
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import torchvision.utils as vutils

try:
    from mmdet.registry import MODELS
except ImportError:
    from mmdet.models.builder import BACKBONES as MODELS

from mmdet.models.backbones.resnet import ResNet
from .hyper_isp_adapter       import HyperISPAdapter
from .reconstruction_decoder  import ReconstructionDecoder
from .jicp_loss               import JICPLoss


# =============================================================================
# JICPHyperISPResNet
# =============================================================================

@MODELS.register_module()
class JICPHyperISPResNet(ResNet):
    """
    JICP Y-Structure backbone.

    Parameters — Neural ISP
    ───────────────────────
    bit_depth        : sensor bit depth (default 14)
    isp_out_channels : HyperISP output channels (default 3, RGB)
    depth            : ResNet depth (default 18)

    Parameters — Reconstruction Decoder (Branch B)
    ───────────────────────────────────────────────
    use_reconstruction  : enable Branch B  (default True)
    recon_N             : internal channels of analysis/synthesis (default 64)
    recon_M             : latent channels — controls compression (default 16)
    recon_use_compressai: use CompressAI EntropyBottleneck if available
    recon_use_gdn       : use GDN/IGDN activations
    recon_use_perceptual: enable VGG perceptual loss (heavy, off by default)
    recon_train_only    : skip Branch B at inference (default True)
    recon_loss_weight   : scalar multiplier on total reconstruction loss
    recon_target        : 'isp_output' (self-supervised, no GT RGB needed)
                          'rgb_gt'     (supervised, requires rgb_gt in forward)

    Parameters — Joint Loss
    ───────────────────────
    use_uncertainty_weighting : Kendall auto-weighting (default True)
    lambda_rate  : fixed rate weight  (used when not uncertainty-weighting)
    lambda_dist  : fixed distortion weight
    lambda_perc  : fixed perceptual weight
    bpp_target   : optional soft bits-per-pixel constraint (float or None)

    Parameters — Visualisation
    ──────────────────────────
    vis_subdir   : sub-directory name under debug_vis/
    vis_interval : save comparison image every N steps
    """

    # ──────────────────────────────────────────────────────────────────────────
    # Init
    # ──────────────────────────────────────────────────────────────────────────

    def __init__(
        self,
        # ISP / ResNet
        bit_depth: int        = 14,
        isp_out_channels: int = 3,
        depth: int            = 18,
        # Reconstruction decoder
        use_reconstruction: bool   = True,
        recon_N: int               = 64,
        recon_M: int               = 16,
        recon_use_compressai: bool = True,
        recon_use_gdn: bool        = True,
        recon_use_perceptual: bool = False,
        recon_train_only: bool     = True,
        recon_loss_weight: float   = 0.1,
        recon_target: str          = "isp_output",
        # Joint loss
        use_uncertainty_weighting: bool = True,
        lambda_rate: float   = 0.01,
        lambda_dist: float   = 1.0,
        lambda_perc: float   = 0.1,
        bpp_target: float | None = None,
        # Visualisation
        vis_subdir: str | None = None,
        vis_interval: int      = 200,
        **kwargs,
    ):
        # ── Strip legacy / ISP-specific keys ──────────────────────────────────
        _legacy = [
            "light_mode", "lut_dim", "ada_c_s", "fea_c_s", "mid_c_s",
            "k_size", "merge_ratio", "w_lut", "isp_mode", "use_camera_rgb",
        ]
        for k in _legacy:
            kwargs.pop(k, None)

        # ── ResNet base ───────────────────────────────────────────────────────
        super().__init__(depth=depth, in_channels=isp_out_channels, **kwargs)

        # ── Branch A stem: HyperISP ───────────────────────────────────────────
        self.hyper_isp = HyperISPAdapter(
            bit_depth=bit_depth,
            output_channels=isp_out_channels,
        )

        # ── Branch B: Reconstruction Decoder ─────────────────────────────────
        self.use_reconstruction = use_reconstruction
        self.recon_train_only   = recon_train_only
        self.recon_target       = recon_target
        self.recon_loss_weight  = recon_loss_weight

        if use_reconstruction:
            assert recon_target in ("isp_output", "rgb_gt"), (
                f"recon_target must be 'isp_output' or 'rgb_gt', got {recon_target!r}"
            )

            self.recon_decoder = ReconstructionDecoder(
                in_channels    = isp_out_channels,
                out_channels   = isp_out_channels,
                N              = recon_N,
                M              = recon_M,
                use_compressai = recon_use_compressai,
                use_gdn        = recon_use_gdn,
                use_perceptual = recon_use_perceptual,
            )

            self.jicp_loss_fn = JICPLoss(
                use_uncertainty_weighting = use_uncertainty_weighting,
                lambda_rate = lambda_rate,
                lambda_dist = lambda_dist,
                lambda_perc = lambda_perc,
                bpp_target  = bpp_target,
            )

        # ── Internal loss state (reset each forward) ──────────────────────────
        self._jicp_loss_tensor: torch.Tensor | None = None
        self.jicp_loss_dict: dict = {}

        # ── Visualisation ─────────────────────────────────────────────────────
        self.vis_count    = 0
        self.vis_interval = vis_interval
        self.vis_dir      = os.path.join(
            "debug_vis",
            vis_subdir if vis_subdir else f"jicp_resnet{depth}"
        )
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            os.makedirs(self.vis_dir, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        rgb_gt: torch.Tensor | None = None,
    ):
        """
        Parameters
        ----------
        x      : RAW tensor  [B, C_raw, H, W]
        rgb_gt : ground-truth RGB [B, 3, H, W], required only when
                 recon_target='rgb_gt'. Ignored otherwise.

        Returns
        -------
        Feature map tuple from ResNet (identical contract to HyperISPResNet).
        Auxiliary reconstruction losses are stored in instance attributes;
        retrieve them with get_jicp_loss() after each forward call.
        """

        # ─── Shared stem: Neural ISP ──────────────────────────────────────────
        x_isp: torch.Tensor = self.hyper_isp(x)[0]   # [B, 3, H, W]

        # ─── Branch B: Reconstruction ─────────────────────────────────────────
        run_recon = (
            self.use_reconstruction
            and (self.training or not self.recon_train_only)
        )

        x_rec: torch.Tensor | None = None

        if run_recon:
            x_rec, rate = self.recon_decoder(x_isp)

            # Select reconstruction target
            if self.recon_target == "rgb_gt" and rgb_gt is not None:
                target = rgb_gt
            else:
                # Self-supervised: reconstruct the ISP output itself.
                # No GT RGB required — works with any RAW-only dataset.
                target = x_isp.detach()

            H, W = x_isp.shape[2:]
            rec_losses = self.recon_decoder.compute_losses(
                x_rec, target, rate, image_size=(H, W)
            )

            recon_scalar, log_dict = self.jicp_loss_fn(rec_losses)

            # Scale and store
            self._jicp_loss_tensor = recon_scalar * self.recon_loss_weight

            # Add CompressAI auxiliary loss if applicable
            aux = self.recon_decoder.aux_loss()
            if aux.item() > 0.0:
                self._jicp_loss_tensor = self._jicp_loss_tensor + aux
                log_dict["loss_entropy_aux"] = aux.item()

            self.jicp_loss_dict = log_dict

        else:
            # Inference or reconstruction disabled — zero cost
            self._jicp_loss_tensor = None
            self.jicp_loss_dict    = {}

        # ─── Visualisation (rank-0 only) ──────────────────────────────────────
        if self.training and int(os.environ.get("LOCAL_RANK", 0)) == 0:
            self._maybe_visualize(x, x_isp, x_rec)

        # ─── Branch A: ResNet ─────────────────────────────────────────────────
        return super().forward(x_isp)

    # ──────────────────────────────────────────────────────────────────────────
    # Loss Interface for Training Loop
    # ──────────────────────────────────────────────────────────────────────────

    def get_jicp_loss(self) -> torch.Tensor | None:
        """
        Returns the JICP reconstruction loss for the current step.

        Call this after backbone.forward() in your training loop:

            feats     = backbone(raw, rgb_gt=optional_gt)
            jicp_loss = backbone.get_jicp_loss()
            det_losses = detector_head(feats, ...)
            total      = sum(det_losses.values())
            if jicp_loss is not None:
                total = total + jicp_loss
            total.backward()

        Returns None when reconstruction is disabled or not run (inference).
        """
        return self._jicp_loss_tensor

    def get_jicp_log_dict(self) -> dict:
        """
        Returns a flat dict of JICP loss components (floats) for the logger.
        Empty dict at inference.
        """
        return self.jicp_loss_dict

    def get_sigma_values(self) -> dict[str, float]:
        """
        Returns current uncertainty σ values for all reconstruction tasks.
        Useful for monitoring how the auto-weighter evolves during training.
        """
        if self.use_reconstruction and hasattr(self.jicp_loss_fn, "get_sigma_values"):
            return self.jicp_loss_fn.get_sigma_values()
        return {}

    # ──────────────────────────────────────────────────────────────────────────
    # Visualisation
    # ──────────────────────────────────────────────────────────────────────────

    def _maybe_visualize(
        self,
        raw:   torch.Tensor,
        isp:   torch.Tensor,
        recon: torch.Tensor | None,
    ) -> None:
        """
        Saves a side-by-side comparison image:
            [ RAW (normalised) | ISP output | Reconstructed (if available) ]

        Triggered every vis_interval steps, rank-0 only.
        """
        if self.vis_count % self.vis_interval == 0:
            with torch.no_grad():
                def _norm(t: torch.Tensor) -> torch.Tensor:
                    t = t[0].detach().cpu().float()
                    lo, hi = t.min(), t.max()
                    return (t - lo) / (hi - lo + 1e-6)

                panels = [_norm(raw), _norm(isp)]
                if recon is not None:
                    panels.append(_norm(recon))

                # Concatenate panels horizontally (width axis = dim 2)
                grid  = torch.cat(panels, dim=2)
                fname = os.path.join(self.vis_dir, f"step_{self.vis_count:07d}.png")
                vutils.save_image(grid, fname)

        self.vis_count += 1


# =============================================================================
# training_hook_example
# =============================================================================

def training_hook_example():
    """
    Illustrative snippet — not imported by any module.

    Shows how to wire JICPHyperISPResNet losses into an mmdet-based
    training loop (e.g. custom runner or EpochBasedRunner override).

    ┌───────────────────────────────────────────────────────────────────┐
    │  for raw_batch, gt in dataloader:                                 │
    │      # Standard mmdet forward (calls backbone internally)         │
    │      det_losses = detector(raw_batch, gt_bboxes=gt["boxes"], ...) │
    │                                                                   │
    │      # Retrieve JICP auxiliary loss from the backbone             │
    │      backbone   = detector.backbone                               │
    │      jicp_loss  = backbone.get_jicp_loss()                        │
    │      jicp_logs  = backbone.get_jicp_log_dict()                    │
    │                                                                   │
    │      # Combine losses                                             │
    │      total_loss = sum(det_losses.values())                        │
    │      if jicp_loss is not None:                                    │
    │          total_loss = total_loss + jicp_loss                      │
    │                                                                   │
    │      optimizer.zero_grad()                                        │
    │      total_loss.backward()                                        │
    │      optimizer.step()                                             │
    │                                                                   │
    │      # Log everything                                             │
    │      logger.log({**det_losses, **jicp_logs,                       │
    │                  **backbone.get_sigma_values()})                  │
    └───────────────────────────────────────────────────────────────────┘
    """
    pass  # This function is documentation only
