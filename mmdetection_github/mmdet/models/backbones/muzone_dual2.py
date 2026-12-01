"""muZone-D2 (author, 2 Dec 2026, amendment 9; the last architecture variant): spatially varying correction from the side path.

muZone-D adds side-path features to the stage outputs and corrects them with one scale / shift per channel for the whole image.
D2 lets the side path (log linear RAW, muZone output, 4 zone masks -> strided convs, as in muZone-D) produce a PER-PIXEL scale and
shift for the outputs of stages 1, 2, 3 and, in addition, halfway through stage 3 (after its third block; ResNet-50 stage 3 has six):

    h <- h * (1 + tanh(G(e))) + B(e)        G, B: 1x1 convs from the side features e at the stage's resolution, zero-initialised

so dark and bright zones of the scene are corrected differently inside the frozen network (muZone's zone idea moved into the
features). The per-channel calibration of muZone-F stays on all four stages. At initialisation D2 equals muZone-F exactly (checked).
Loaded through the config (custom_imports); earlier modules are not changed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.models.backbones.muzone_dual import MuZoneDualResNet


class SpatialMod(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        self.g = nn.Conv2d(cin, c, 1)
        self.b = nn.Conv2d(cin, c, 1)
        for m in (self.g, self.b):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, h, e):
        if e.shape[-2:] != h.shape[-2:]:
            e = F.interpolate(e, size=h.shape[-2:], mode="bilinear", align_corners=False)
        return h * (1.0 + torch.tanh(self.g(e))) + self.b(e)


@MODELS.register_module()
class MuZoneDual2ResNet(MuZoneDualResNet):
    MID_BLOCK = 3                                                              # stage 3: modulate after block 3 of 6

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        del self.side.proj                                                     # D's additive projections are replaced
        widths = (self.side.c1.out_channels, self.side.c2.out_channels, self.side.c3.out_channels)
        chans = [self.block.expansion * self.base_channels * 2 ** i for i in range(3)]
        self.mod = nn.ModuleList(SpatialMod(w, c) for w, c in zip(widths, chans))
        self.mod_mid = SpatialMod(widths[2], chans[2])

    def side_feats(self, s):
        sp = self.side
        e1 = F.relu(sp.c1(F.relu(sp.c0(s))))
        e2 = F.relu(sp.c2(e1))
        e3 = F.relu(sp.c3(e2))
        return e1, e2, e3

    def forward(self, x):
        y = self.muzone(x)[0]
        e = self.side_feats(self.side_input(x, y))
        if self.deep_stem:
            h = self.stem(y)
        else:
            h = self.relu(self.norm1(self.conv1(y)))
        h = self.maxpool(h)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            layer = getattr(self, layer_name)
            if i == 2:
                for j, blk in enumerate(layer):
                    h = blk(h)
                    if j == self.MID_BLOCK - 1:
                        h = self.mod_mid(h, e[2])
            else:
                h = layer(h)
            h = self.calib[i](h)
            if i < 3:
                h = self.mod[i](h, e[i])
            if i in self.out_indices:
                outs.append(h)
        return tuple(outs)
