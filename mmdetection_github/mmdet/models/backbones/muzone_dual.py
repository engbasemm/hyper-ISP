"""muZone-D (author, 2 Dec 2026, amendment 8): correct AND add.

The feature-statistics diagnostic (paper_tools/feature_stats.py, fold-0 validation images) showed that muZone brings the frozen
ResNet-50's features closer to their ImageNet statistics at every stage, while RAW-Adapter does not (it moves stage 4 further away)
and yet scores ~10 mAP higher: its model-level adapters ADD information (features of its own ISP stages, injected into stages 1-3).
muZone-D keeps the correction (muZone front end + the per-stage calibration of muZone-F) and adds a light side path:

    side input (10 channels, the detector's resolution): log linear RAW (3), the muZone output y (3), the four zone masks of y's
    luminance (4)  ->  conv3x3 s2 (16) -> conv3x3 s2 (16) [stride 4] -> conv3x3 s2 (24) [stride 8] -> conv3x3 s2 (32) [stride 16]
    each scale -> 1x1 projection to the stage's channels (zero-initialised), ADDED to the calibrated output of stages 1, 2, 3.

At initialisation the projections are zero, so muZone-D equals muZone-F exactly (checked). Side path: 65,144 parameters; with the
muZone front end (14,841) and the calibration (7,680): 87,665 trainable, ~6.6x fewer than RAW-Adapter's adapters (574,581).
direct_d (control) = the same side path and calibration with no front end (y = the linear input): tells whether the correction
adds anything once information is injected.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.models.backbones.muzone_film import MuZoneFiLMResNet


class SidePath(nn.Module):
    def __init__(self, cin=10, widths=(16, 16, 24, 32), out_ch=(256, 512, 1024)):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.c0 = nn.Conv2d(cin, w0, 3, stride=2, padding=1)
        self.c1 = nn.Conv2d(w0, w1, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(w2, w3, 3, stride=2, padding=1)
        self.proj = nn.ModuleList(nn.Conv2d(c, o, 1) for c, o in zip((w1, w2, w3), out_ch))
        for p in self.proj:
            nn.init.zeros_(p.weight); nn.init.zeros_(p.bias)

    def forward(self, s):
        e1 = F.relu(self.c1(F.relu(self.c0(s))))
        e2 = F.relu(self.c2(e1))
        e3 = F.relu(self.c3(e2))
        return [p(e) for p, e in zip(self.proj, (e1, e2, e3))]


@MODELS.register_module()
class MuZoneDualResNet(MuZoneFiLMResNet):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        chans = [self.block.expansion * self.base_channels * 2 ** i for i in range(3)]
        self.side = SidePath(out_ch=chans)

    def side_input(self, x, y):
        lin = torch.clamp(x, 0.0, 1.0)
        if self.muzone.max_value > 1.0 and lin.max() > 1.0:                  # same scaling as the adapter
            lin = torch.clamp(x / self.muzone.max_value, 0.0, 1.0)
        loglin = torch.log(lin + 1e-4) / 9.2103 + 1.0
        masks = self.muzone._masks(y.mean(1, keepdim=True))
        return torch.cat([loglin, y] + masks, 1)

    def forward(self, x):
        y = self.muzone(x)[0]
        inj = self.side(self.side_input(x, y))
        if self.deep_stem:
            h = self.stem(y)
        else:
            h = self.relu(self.norm1(self.conv1(y)))
        h = self.maxpool(h)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            h = self.calib[i](getattr(self, layer_name)(h))
            if i < 3:
                a = inj[i]
                if a.shape[-2:] != h.shape[-2:]:
                    a = F.interpolate(a, size=h.shape[-2:], mode="bilinear", align_corners=False)
                h = h + a
            if i in self.out_indices:
                outs.append(h)
        return tuple(outs)
