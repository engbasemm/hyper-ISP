"""Equal-budget RAW front ends (action 19), each a global point-wise curve with a handful of parameters, input and output in [0, 1]:

    gamma   y = x ** (1 / g), one global g = softplus-free positive via exp, init g = 2.2              (1 parameter)
    gge     SimROD's global gamma enhancement (SimROD/models/rggb_module.py, SimpleRGGBGamma): per-channel
            y = x ** (1 / g_c), g_c = tanh-mapped into [1, 4], init 0 -> 2.5. SimROD uses four RGGB channels; our input is
            packed to three channels, so three gammas                                                (3 parameters)
    yj      learnable Yeo-Johnson transform (Yeo & Johnson 2000; used for RAW detection by Ljungbergh et al. 2023):
            for x >= 0, T(x) = ((x + 1) ** lam - 1) / lam, normalised by T(1) so that y(1) = 1, init lam = 0 (log)   (1 parameter)
    lut7    monotone piecewise-linear curve with 7 learnable increments on knots spaced log-uniformly in x
            (0, 2^-6, ..., 2^-1, 1), softmax-normalised so y(0) = 0, y(1) = 1; init = identity            (7 parameters)

Loaded through the config (custom_imports). Used by FrontEndResNet(frontend=<name>).
"""
import math

import torch
import torch.nn as nn

from mmdet.registry import MODELS
from mmdet.models.backbones.resnet import ResNet


class SmallFrontEnd(nn.Module):

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gamma":
            self.log_g = nn.Parameter(torch.tensor([math.log(2.2)]))
        elif kind == "gge":
            self.bias = nn.Parameter(torch.zeros(1, 3))
        elif kind == "yj":
            self.lam = nn.Parameter(torch.tensor([0.0]))
        elif kind == "lut7":
            knots = torch.tensor([0.0] + [2.0 ** -k for k in range(6, 0, -1)] + [1.0])   # 8 knots, 7 segments
            self.register_buffer("knots", knots)
            seg = knots[1:] - knots[:-1]
            self.logits = nn.Parameter(torch.log(seg / seg.sum()))                       # identity at init
        else:
            raise ValueError(kind)

    def forward(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        if self.kind == "gamma":
            return torch.clamp(x, 1e-6, 1.0) ** (1.0 / torch.exp(self.log_g))
        if self.kind == "gge":
            g = (torch.tanh(self.bias) * 0.5 + 0.5) * 3.0 + 1.0                         # [1, 4]
            return torch.clamp(x, 1e-6, 1.0) ** (1.0 / g[..., None, None])
        if self.kind == "yj":
            lam = self.lam
            if lam.abs().item() < 1e-4:
                return torch.log1p(x) / math.log(2.0)
            return ((x + 1.0) ** lam - 1.0) / ((2.0 ** lam) - 1.0)
        # lut7: piecewise-linear interpolation between knot heights
        h = torch.cat([x.new_zeros(1), torch.cumsum(torch.softmax(self.logits, 0), 0)])
        idx = torch.clamp(torch.bucketize(x.detach(), self.knots[1:-1]), 0, 6)
        x0, x1 = self.knots[idx], self.knots[idx + 1]
        y0, y1 = h[idx], h[idx + 1]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@MODELS.register_module()
class FrontEndResNet(ResNet):
    """ResNet behind one of the equal-budget front ends."""

    def __init__(self, frontend, **kwargs):
        super().__init__(in_channels=3, **kwargs)
        self.frontend = SmallFrontEnd(frontend)

    def forward(self, x):
        return super().forward(self.frontend(x))
