"""
jicp_loss.py
─────────────────────────────────────────────────────────────────────────────
JICP Joint Loss  —  Rate · Distortion · Perception

Implements the unified objective from the R-D-P paper:

    L = λ_rate · L_rate  +  λ_dist · L_dist  +  λ_perc · L_perc  [+  L_task]

Optionally, λ values are replaced by Homoscedastic Uncertainty Weighting
(Kendall et al., CVPR 2018):

    L_i_weighted = L_i / (2·σ_i²)  +  log(σ_i)

where σ_i is a per-task learnable noise parameter. This removes the need to
hand-tune individual λ values for reconstruction tasks.

Notes
─────
• Detection losses (L_task) are passed through unchanged with a fixed scalar
  weight, because mmdet already normalises them internally.
• The module stores no state between forward calls — all information lives
  in the returned tensors and log dict.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# =============================================================================
# Homoscedastic Uncertainty Weighting  (Kendall et al.)
# =============================================================================

class HomoscedasticUncertaintyWeighting(nn.Module):
    """
    Automatic multi-task loss weighting via learned task-noise variances.

    For each registered task i:
        L_weighted_i = L_i / (2·exp(2·log_σ_i))  +  log_σ_i

    Parameters
    ----------
    task_names : list of str
        Names of tasks to weight. Each gets its own log_σ parameter.
    init_log_sigma : float
        Initial value for all log_σ (0.0 → σ=1.0, equal initial weighting).
    """

    def __init__(self, task_names: list[str], init_log_sigma: float = 0.0):
        super().__init__()
        self.task_names = task_names
        self.log_sigmas = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(init_log_sigma))
            for name in task_names
        })

    def forward(self, losses: dict[str, torch.Tensor]):
        """
        Parameters
        ----------
        losses : dict  name → scalar loss tensor

        Returns
        -------
        total      : weighted sum (scalar tensor, differentiable)
        sigma_info : dict name → σ value (float) for logging
        """
        device = next(iter(losses.values())).device
        total      = torch.zeros(1, device=device)
        sigma_info = {}

        for name, loss in losses.items():
            if name not in self.log_sigmas:
                total = total + loss          # unregistered task: weight=1
                continue

            log_s    = self.log_sigmas[name]
            sigma_sq = torch.exp(2.0 * log_s)
            total    = total + loss / (2.0 * sigma_sq) + log_s
            sigma_info[f"sigma_{name}"] = torch.exp(log_s).item()

        return total, sigma_info

    def get_sigmas(self) -> dict[str, float]:
        """Current σ values for all registered tasks."""
        return {k: torch.exp(v).item() for k, v in self.log_sigmas.items()}


# =============================================================================
# JICP Joint Loss
# =============================================================================

class JICPLoss(nn.Module):
    """
    Joint Image Compression & Perception loss module.

    Combines:
    ┌──────────────┬───────────────────────────────────────────────────────┐
    │ Component    │ Purpose                                               │
    ├──────────────┼───────────────────────────────────────────────────────┤
    │ L_rate (bpp) │ Minimise bits sent over V2X or stored                │
    │ L_dist (MSE) │ Pixel-level fidelity for human tele-op display       │
    │ L_perc (VGG) │ Perceptual/texture realism                           │
    │ L_task       │ Detection mAP (passed through from mmdet, fixed wt.) │
    └──────────────┴───────────────────────────────────────────────────────┘

    Parameters
    ----------
    use_uncertainty_weighting : bool
        If True, uses HomoscedasticUncertaintyWeighting for rate/dist/perc.
        If False, uses fixed scalar lambdas.
    lambda_rate   : fixed rate loss weight  (ignored if uncertainty weighting)
    lambda_dist   : fixed distortion weight
    lambda_perc   : fixed perceptual weight
    lambda_task   : fixed detection loss weight (always fixed, not auto-tuned)
    bpp_target    : optional soft bitrate constraint (bits/pixel). Penalises
                    any excess BPP above this value.
    """

    def __init__(
        self,
        use_uncertainty_weighting: bool = True,
        lambda_rate: float  = 0.01,
        lambda_dist: float  = 1.0,
        lambda_perc: float  = 0.1,
        lambda_task: float  = 1.0,
        bpp_target:  float | None = None,
    ):
        super().__init__()
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.lambda_task = lambda_task
        self.bpp_target  = bpp_target

        if use_uncertainty_weighting:
            # Only reconstruction sub-losses are auto-weighted.
            # Detection loss is always fixed (mmdet normalises it).
            self.weighter = HomoscedasticUncertaintyWeighting(
                task_names=["rate", "dist", "perc"]
            )
        else:
            self.lambda_rate = lambda_rate
            self.lambda_dist = lambda_dist
            self.lambda_perc = lambda_perc

    # ──────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        rec_losses:  dict[str, torch.Tensor],
        task_loss:   torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Parameters
        ----------
        rec_losses : dict from ReconstructionDecoder.compute_losses()
                     Expected keys: 'bpp', 'mse', 'perceptual'
        task_loss  : scalar detection loss from mmdet (optional)

        Returns
        -------
        total_loss : combined scalar tensor (differentiable)
        log_dict   : flat dict of named float values for logging
        """
        log: dict[str, float] = {}

        # ── Map rec_losses to canonical names used by weighter ────────────────
        component_losses: dict[str, torch.Tensor] = {
            "rate": rec_losses.get("bpp",        _zero(rec_losses)),
            "dist": rec_losses.get("mse",        _zero(rec_losses)),
            "perc": rec_losses.get("perceptual", _zero(rec_losses)),
        }

        for k, v in component_losses.items():
            log[f"loss_recon_{k}"] = _item(v)

        # ── Reconstruction sub-total ──────────────────────────────────────────
        if self.use_uncertainty_weighting:
            rec_total, sigma_info = self.weighter(component_losses)
            log.update(sigma_info)
        else:
            rec_total = (
                self.lambda_rate * component_losses["rate"] +
                self.lambda_dist * component_losses["dist"] +
                self.lambda_perc * component_losses["perc"]
            )

        # ── Soft BPP constraint ───────────────────────────────────────────────
        if self.bpp_target is not None:
            bpp_excess = torch.clamp(component_losses["rate"] - self.bpp_target, min=0.0)
            rec_total  = rec_total + bpp_excess
            log["bpp_excess"] = _item(bpp_excess)

        # ── Detection task loss (fixed weight) ───────────────────────────────
        total = rec_total
        if task_loss is not None:
            total = total + self.lambda_task * task_loss
            log["loss_task"] = _item(task_loss)

        log["loss_recon_total"] = _item(rec_total)
        log["loss_total"]       = _item(total)

        return total, log

    # ──────────────────────────────────────────────────────────────────────────

    def get_sigma_values(self) -> dict[str, float]:
        """Current uncertainty σ for all reconstruction tasks (logging helper)."""
        if self.use_uncertainty_weighting:
            return self.weighter.get_sigmas()
        return {}


# =============================================================================
# Helpers
# =============================================================================

def _zero(ref_dict: dict) -> torch.Tensor:
    """Return a zero scalar on the same device as the first value in ref_dict."""
    for v in ref_dict.values():
        return torch.zeros(1, device=v.device, dtype=v.dtype)
    return torch.zeros(1)


def _item(t) -> float:
    if isinstance(t, torch.Tensor):
        return t.item()
    return float(t)
