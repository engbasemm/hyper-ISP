"""muZone-F (author, 1 Dec 2026, amendment 7): the muZone front end plus a per-channel feature calibration after each ResNet stage.

Reason: with a frozen backbone, RAW-Adapter's gain comes largely from its model-level adapters (they act on the backbone features);
an input-only front end cannot reach them. Here each stage output h (C channels) becomes h * (1 + g) + b, with g, b in R^C
zero-initialised (identity at the start), applied before the next stage, so later stages see the calibrated features.
Trainable: 2 * (256 + 512 + 1024 + 2048) = 7,680 scalars (ResNet-50) on top of the front end.

The control is the same calibration with no front end (adapter identity=True): it tells whether muZone adds anything beyond it.
Loaded through the config (custom_imports); muzone_adapter.py is not changed.
"""
import torch
import torch.nn as nn

from mmdet.registry import MODELS
from mmdet.models.backbones.muzone_adapter import MuZoneResNet


class StageCalib(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, h):
        return h * (1.0 + self.g) + self.b


@MODELS.register_module()
class MuZoneFiLMResNet(MuZoneResNet):
    """MuZoneResNet + StageCalib after every residual stage (mmdet ResNet.forward with one added line)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        chans = [self.block.expansion * self.base_channels * 2 ** i for i in range(len(self.res_layers))]
        self.calib = nn.ModuleList(StageCalib(c) for c in chans)

    def forward(self, x):
        x = self.muzone(x)[0]
        if self.deep_stem:
            x = self.stem(x)
        else:
            x = self.relu(self.norm1(self.conv1(x)))
        x = self.maxpool(x)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            x = self.calib[i](getattr(self, layer_name)(x))
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
