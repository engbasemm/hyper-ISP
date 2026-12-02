"""muZone-v2: content-adaptive mu-law companding and zone tone mapping for RAW object detection.

Extends the 7-parameter adapter (hyper_isp_adapter.HyperISPAdapter, "v1") with optional components. Every added component is
initialised so that its output equals v1 at the start of training (zero-initialised residuals), so v1 is the first row of the
ablation ladder and each flag adds one component:

    colour      learned 3x3 colour matrix (identity + delta, 9 parameters) before companding
    predictor   a small CNN on a 64x64 log thumbnail predicts per-image residuals of rho, the zone gains, beta, eta and three
                per-channel illumination gains (global, content-adaptive)
    local       the predictor also outputs an 8x8 grid of per-zone log-gain residuals, upsampled bilinearly (spatially varying
                zone gains for high dynamic range scenes); requires predictor
    learned_dn  the 3x3 smoothing kernel becomes trainable (initialised to the box filter of v1)
    quant_bits  quantise the companded signal to b bits (straight-through gradient). The model is then split at the link:
                the sensor side is only the mu-law with the global mu (a fixed sensor setting) and the quantiser; everything
                else runs after the link, and the predictor reads the quantised signal x_hat. The rate is exactly b bits per
                pixel with no per-image side information (review N1, 28 Nov 2026).
    identity    True: no front end at all (the direct-RAW baseline), same code path
    mulaw       False removes stage 1 (with quant_bits: the uniform-quantisation baseline on linear RAW)

With every flag False the forward pass is numerically the v1 forward pass (tested in paper_tools/test_muzone.py).

Loaded through the config (custom_imports), so the v1 code path used by running experiments is not touched.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.models.backbones.resnet import ResNet

ZONES = ((0.00, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.00))   # v1 zone boundaries
GAIN_INIT = (1.5, 1.1, 1.1, 0.8)                                    # v1 initial zone gains


class MuZoneAdapter(nn.Module):

    def __init__(self, bit_depth=14, colour=False, predictor=False, local=False, learned_dn=False,
                 quant_bits=None, mulaw=True, identity=False, thumb=64, grid=8, width=(16, 32, 32), tau=0.05,
                 init_rho=1.3, init_gain=GAIN_INIT, init_beta=1.2, init_eta=0.3):
        super().__init__()
        assert not local or predictor, "local zone gains need the predictor"
        self.max_value = float(2 ** bit_depth - 1)
        self.colour, self.predictor, self.local = colour, predictor, local
        self.thumb, self.grid, self.tau = thumb, grid, tau
        self.quant_bits, self.mulaw, self.identity = quant_bits, mulaw, identity
        k = len(ZONES)

        # v1 parameters (same initial values and constraints as HyperISPAdapter)
        # starting values (defaults = the first implementation; paper_tools/tune_init.py chooses them on a validation fold)
        self.rho = nn.Parameter(torch.tensor([float(init_rho)]))        # mu = exp(rho)
        self.gain = nn.Parameter(torch.tensor([float(g) for g in init_gain]))   # clipped to [0.5, 3]
        self.beta = nn.Parameter(torch.tensor([float(init_beta)]))      # clipped to [0.8, 2]
        self.eta = nn.Parameter(torch.tensor([float(init_eta)]))        # lambda = min(sigmoid(eta), 0.8)
        self.blur = nn.Conv2d(3, 3, 3, padding=1, groups=3, bias=False)
        nn.init.constant_(self.blur.weight, 1.0 / 9.0)
        self.blur.weight.requires_grad = learned_dn

        if colour:
            self.colour_delta = nn.Parameter(torch.zeros(3, 3))         # M = I + delta

        if predictor:
            c1, c2, c3 = width
            self.enc = nn.Sequential(
                nn.Conv2d(3, c1, 3, stride=2, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(grid))
            self.n_global = 1 + k + 1 + 1 + 3                           # rho, zone gains, beta, eta, 3 illumination gains
            self.head_global = nn.Linear(c3, self.n_global)
            nn.init.zeros_(self.head_global.weight)
            nn.init.zeros_(self.head_global.bias)
            if local:
                self.head_local = nn.Conv2d(c3, k, 1)
                nn.init.zeros_(self.head_local.weight)
                nn.init.zeros_(self.head_local.bias)

    # ------------------------------------------------------------------
    def _masks(self, x):
        m = [torch.sigmoid((x - lo) / self.tau) * torch.sigmoid((hi - x) / self.tau) for lo, hi in ZONES]
        total = sum(m) + 1e-7
        return [mi / total for mi in m]

    def _forward_link(self, x, b, k, rho, log_gain, beta, eta):
        """Quantised mode: sensor side = mu-law (global mu) + b-bit quantiser; receiver side = everything else on x_hat."""
        if self.mulaw:
            mu = torch.exp(torch.clamp(rho, -3.0, 6.0)).view(b, 1, 1, 1)
            x = torch.log1p(mu * x) / torch.log1p(mu)
        levels = float(2 ** self.quant_bits - 1)
        x = x + (torch.round(x * levels) / levels - x).detach()             # ---- the link: exactly b bits per pixel ----
        local = None
        if self.predictor:                                                   # receiver side: predictor reads x_hat
            f = self.enc(F.adaptive_avg_pool2d(x, self.thumb))
            d = self.head_global(f.mean(dim=(2, 3)))
            log_gain = log_gain + d[:, 1:1 + k]                              # rho and the illumination gains are sensor-side:
            beta = beta + d[:, 1 + k]                                        # their outputs (d[:, 0], d[:, 3+k:]) are unused
            eta = eta + d[:, 2 + k]
            if self.local:
                local = F.interpolate(self.head_local(f), size=x.shape[-2:], mode="bilinear", align_corners=False)
        if self.colour:                                                      # receiver-side 3x3 mixing of the companded signal
            m = torch.eye(3, device=x.device, dtype=x.dtype) + self.colour_delta
            x = torch.clamp(torch.einsum("ij,bjhw->bihw", m, x), 0.0, 1.0)
        out = 0.0
        for i, mi in enumerate(self._masks(x)):
            lg = log_gain[:, i].view(b, 1, 1, 1)
            if local is not None:
                lg = lg + local[:, i:i + 1]
            out = out + x * torch.clamp(torch.exp(lg), 0.5, 3.0) * mi
        x = torch.clamp(out, 0.0, 1.0)
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = torch.clamp((x - mean) * torch.clamp(beta, 0.8, 2.0).view(b, 1, 1, 1) + mean, 0.0, 1.0)
        lam = torch.clamp(torch.sigmoid(eta), 0.0, 0.8).view(b, 1, 1, 1)
        x = x + (self.blur(x) - x) * lam
        return torch.clamp(x, 0.0, 1.0)

    def forward(self, x):
        if self.max_value > 1.0 and x.max() > 1.0:
            x = x / self.max_value
        x = torch.clamp(x, 0.0, 1.0)
        if self.identity:                                                 # direct-RAW baseline: no front end
            return [x]
        b = x.shape[0]
        k = len(ZONES)

        rho = self.rho.expand(b)
        log_gain = torch.log(torch.clamp(self.gain, 0.5, 3.0)).unsqueeze(0).expand(b, k)
        beta = self.beta.expand(b)
        eta = self.eta.expand(b)
        local = None

        if self.quant_bits:
            return [self._forward_link(x, b, k, rho, log_gain, beta, eta)]

        if self.predictor:
            t = F.adaptive_avg_pool2d(x, self.thumb)
            t = torch.log(t + 1e-4) / 9.2103 + 1.0                        # log thumbnail, ~[0, 1]
            f = self.enc(t)
            d = self.head_global(f.mean(dim=(2, 3)))
            rho = rho + d[:, 0]
            log_gain = log_gain + d[:, 1:1 + k]
            beta = beta + d[:, 1 + k]
            eta = eta + d[:, 2 + k]
            illum = torch.exp(d[:, 3 + k:6 + k]).view(b, 3, 1, 1)
            x = torch.clamp(x * illum, 0.0, 1.0)
            if self.local:
                local = F.interpolate(self.head_local(f), size=x.shape[-2:], mode="bilinear", align_corners=False)

        if self.colour:
            m = torch.eye(3, device=x.device, dtype=x.dtype) + self.colour_delta
            x = torch.clamp(torch.einsum("ij,bjhw->bihw", m, x), 0.0, 1.0)

        # stage 1: mu-law companding
        if self.mulaw:
            mu = torch.exp(torch.clamp(rho, -3.0, 6.0)).view(b, 1, 1, 1)
            x = torch.log1p(mu * x) / torch.log1p(mu)


        # stage 2: (spatially varying) zone gains
        out = 0.0
        for i, mi in enumerate(self._masks(x)):
            lg = log_gain[:, i].view(b, 1, 1, 1)
            if local is not None:
                lg = lg + local[:, i:i + 1]
            g = torch.clamp(torch.exp(lg), 0.5, 3.0)
            out = out + x * g * mi
        x = torch.clamp(out, 0.0, 1.0)

        # stage 3: contrast
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = torch.clamp((x - mean) * torch.clamp(beta, 0.8, 2.0).view(b, 1, 1, 1) + mean, 0.0, 1.0)

        # stage 4: smoothing with a learned strength
        lam = torch.clamp(torch.sigmoid(eta), 0.0, 0.8).view(b, 1, 1, 1)
        x = x + (self.blur(x) - x) * lam
        return [torch.clamp(x, 0.0, 1.0)]


@MODELS.register_module()
class MuZoneResNet(ResNet):
    """ResNet whose input is the muZone adapter's output. `adapter` holds the MuZoneAdapter flags."""

    def __init__(self, bit_depth=14, adapter=None, **kwargs):
        super().__init__(in_channels=3, **kwargs)
        self.muzone = MuZoneAdapter(bit_depth=bit_depth, **(adapter or {}))

    def forward(self, x):
        return super().forward(self.muzone(x)[0])


@MODELS.register_module()
class MuZoneBackbone(nn.Module):
    """Any registered backbone (e.g. SwinTransformer) behind the muZone adapter: backbone=dict(type=...), adapter=flags."""

    def __init__(self, backbone, bit_depth=14, adapter=None, init_cfg=None):
        super().__init__()
        self.muzone = MuZoneAdapter(bit_depth=bit_depth, **(adapter or {}))
        self.backbone = MODELS.build(backbone)

    def init_weights(self):
        self.backbone.init_weights()

    def forward(self, x):
        return self.backbone(self.muzone(x)[0])
