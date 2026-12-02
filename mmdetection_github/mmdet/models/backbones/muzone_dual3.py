"""muZone-E (author, 2 Dec 2026, amendment 11): muZone-D + three classic ISP steps that work from the first iteration.

Diagnostics on the fold-0 validation images (paper_tools/diag/, evidence/bus_colour_2026-12-02.txt, size_ap_2026-12-02.txt):
RAW-Adapter's image is white-balanced and its chroma noise is smoothed; muZone-D keeps the green sensor cast and the purple/green
chroma speckle of the darkest frames, and the zero-initialised parts that could fix this (the predictor's illumination gains)
barely move at the protocol's learning rate. muZone-E puts the fixes in front, with no learning needed for them to act:

  wb   gray-world white balance per image, PARAMETER-FREE: gain_c = mean_Y / mean_c over the valid pixels
       (0.002 < value < 0.95; padding and clipped pixels excluded), clamped to [0.25, 4]. Applied to the linear RAW.
  cnr  chroma noise reduction: Y = channel mean, C = x - Y; C <- C + kappa * (G_sigma * C - C), G = 9x9 Gaussian, sigma 2
       (detector resolution). kappa = sigmoid(k), ONE parameter, k starts at 2.2 (kappa 0.90: on from the start).
  aa   anti-aliased side path: a 3x3 binomial blur ([1,2,1] x [1,2,1] / 16, reflect padding) before each of the four stride-2
       convolutions (BlurPool, Zhang 2019). No parameters.
The side path and the muZone front end both read the cleaned linear image. Everything else is muZone-D (muzone_dual.py).
Trainable parameters: muZone-D's 87,665 + 1 (kappa) when cnr is on.
direct_e (control) = the same three steps, side path and calibration, with no muZone front end.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.models.backbones.muzone_dual import MuZoneDualResNet, SidePath


def _gauss(sigma, k):
    t = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return g


class SidePathAA(SidePath):
    """SidePath with a binomial low-pass before every stride-2 convolution."""

    def __init__(self, **kw):
        super().__init__(**kw)
        b = torch.tensor([1.0, 2.0, 1.0]); b = torch.outer(b, b) / 16
        self.register_buffer("binom", b.view(1, 1, 3, 3), persistent=False)

    def lp(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.binom.expand(x.shape[1], 1, 3, 3), groups=x.shape[1])

    def forward(self, s):
        e1 = F.relu(self.c1(self.lp(F.relu(self.c0(self.lp(s))))))
        e2 = F.relu(self.c2(self.lp(e1)))
        e3 = F.relu(self.c3(self.lp(e2)))
        return [p(e) for p, e in zip(self.proj, (e1, e2, e3))]


@MODELS.register_module()
class MuZoneDual3ResNet(MuZoneDualResNet):

    def __init__(self, isp=None, **kwargs):
        super().__init__(**kwargs)
        isp = {**dict(wb=True, cnr=True, aa=True), **(isp or {})}
        self.wb, self.cnr, self.aa = isp["wb"], isp["cnr"], isp["aa"]
        if self.aa:
            chans = [self.block.expansion * self.base_channels * 2 ** i for i in range(3)]
            self.side = SidePathAA(out_ch=chans)
        if self.cnr:
            self.cnr_k = nn.Parameter(torch.tensor([2.2]))
            g = _gauss(2.0, 9)
            self.register_buffer("g_row", g.view(1, 1, 1, 9), persistent=False)
            self.register_buffer("g_col", g.view(1, 1, 9, 1), persistent=False)

    def white_balance(self, x):
        y = x.mean(1, keepdim=True)
        valid = ((y > 0.002) & (y < 0.95)).float()
        n = valid.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        m_c = (x * valid).sum(dim=(2, 3), keepdim=True) / n                 # per-channel mean over valid pixels
        gain = (m_c.mean(1, keepdim=True) / m_c.clamp_min(1e-6)).clamp(0.25, 4.0).detach()
        return torch.clamp(x * gain, 0.0, 1.0)

    def chroma_nr(self, x):
        y = x.mean(1, keepdim=True)
        c = x - y
        cb = F.conv2d(F.pad(c, (4, 4, 0, 0), mode="reflect"), self.g_row.expand(3, 1, 1, 9), groups=3)
        cb = F.conv2d(F.pad(cb, (0, 0, 4, 4), mode="reflect"), self.g_col.expand(3, 1, 9, 1), groups=3)
        return torch.clamp(y + c + torch.sigmoid(self.cnr_k) * (cb - c), 0.0, 1.0)

    def pre_isp(self, x):
        mz = self.muzone
        if mz.max_value > 1.0 and x.max() > 1.0:
            x = x / mz.max_value
        x = torch.clamp(x, 0.0, 1.0)
        if self.wb:
            x = self.white_balance(x)
        if self.cnr:
            x = self.chroma_nr(x)
        return x

    def forward(self, x):
        return super().forward(self.pre_isp(x))
