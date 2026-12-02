"""Native-resolution learned sensor codec (review: the learned-mu arm `:qB` quantises AFTER the resize, so it cannot be compared with
the fixed-curve rows, which quantise at native resolution in CompandQuantise). Here the learned sensor side runs at native resolution:

    native RAW x in [0, 1] (1200x800 on LOD)
      -> sensor:   y_c = ln(1 + mu_c x_c) / ln(1 + mu_c), one mu per colour channel (mu_c = exp(rho_c))
                   [levels="learned"] y <- g(y), g a monotone piecewise-linear curve with 2^b segments on [0, 1]
                   (knot heights = normalised cumulative softplus increments; identity at initialisation)
                   b-bit uniform quantiser, straight-through gradient            ---- the link: exactly b bits per sample ----
      -> resize:   bilinear to the detector's size (the size mmdet's Resize would give), then zero padding to a multiple of 32
      -> receiver: the muZone-S core with its mu-law stage off (4 zone gains, contrast, smoothing), or nothing ("direct")

The image pipeline uses DeferredResize (mmdet/datasets/transforms/native_resize.py): boxes, img_shape and scale_factor are those of
the usual Resize, the image stays native. NativeDetDataPreprocessor then writes the resized/padded shapes into the metadata, so
anchors and test-time rescaling are as in every other run. With equal mu per channel and levels="uniform" the codec equals
CompandQuantise -> Resize -> padding -> receiver (tested in paper_tools/test_codec.py).
Loaded through the config (custom_imports); muzone_adapter.py and raw_quant.py are not changed.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.image import rescale_size

from mmdet.registry import MODELS
from mmdet.models.backbones.resnet import ResNet
from mmdet.models.backbones.muzone_adapter import MuZoneAdapter
from mmdet.models.data_preprocessors import DetDataPreprocessor


class _PiecewiseLinear(torch.autograd.Function):
    """g(y) = sum_{i<j} d_i + frac d_j with t = clamp(y, 0, 1) K, j = min(floor(t), K - 1), frac = t - j; d >= 0 sums to 1.
    Backward: dg/dy = K d_j inside [0, 1] (0 outside, as clamp); dg/dd_k = clamp(t - k, 0, 1)."""

    @staticmethod
    def forward(ctx, y, d):
        k = d.numel()
        t = torch.clamp(y, 0.0, 1.0) * k
        j = torch.clamp(t.floor(), 0, k - 1)
        v = torch.cat([d.new_zeros(1), torch.cumsum(d, 0)])
        jl = j.long()
        ctx.save_for_backward(y, d)
        return v[jl] + (t - j) * d[jl]

    @staticmethod
    def backward(ctx, g):
        y, d = ctx.saved_tensors
        k = d.numel()
        t = torch.clamp(y, 0.0, 1.0) * k
        gy = gd = None
        if ctx.needs_input_grad[0]:
            jl = torch.clamp(t.floor(), 0, k - 1).long()
            gy = g * (k * d[jl]) * ((y >= 0) & (y <= 1)).to(g.dtype)
        if ctx.needs_input_grad[1]:
            gd = torch.stack([(g * torch.clamp(t - i, 0.0, 1.0)).sum() for i in range(k)])
        return gy, gd


class SensorCodec(nn.Module):
    """Sensor side: per-channel mu-law, optional learned monotone curve, b-bit quantiser (STE). Trainable: 3 rho (+ 2^b increments)."""

    def __init__(self, bits, init_rho=1.3, levels="uniform", per_channel=True):
        super().__init__()
        assert levels in ("uniform", "learned"), levels
        self.bits, self.levels = int(bits), levels
        self.rho = nn.Parameter(torch.full((3 if per_channel else 1,), float(init_rho)))
        if levels == "learned":
            k = 2 ** self.bits
            self.inc = nn.Parameter(torch.full((k,), math.log(math.e - 1.0)))   # softplus = 1: equal increments = identity

    def mu(self):
        return torch.exp(torch.clamp(self.rho, -3.0, 6.0))

    def curve(self, y):
        """g: piecewise linear through (j / K, v_j), v = [0, cumsum(softplus(inc)) / sum]; monotone, g(0) = 0, g(1) = 1."""
        # Same function as before (table lookup v[j] + frac d[j], d = normalised segment heights), with a hand-written backward:
        # autograd's backward of the lookup scatter-adds every pixel into K+1 entries (~1.7 s per batch at native resolution);
        # here the gradient for d is K reductions and the one for y a gather (1 Dec 2026; checked in test_codec.py).
        s = F.softplus(self.inc)
        return _PiecewiseLinear.apply(y, s / s.sum())

    def forward(self, x):
        mu = self.mu().view(1, -1, 1, 1)
        y = torch.log1p(mu * x) / torch.log1p(mu)
        if self.levels == "learned":
            y = self.curve(y)
        n = float(2 ** self.bits - 1)
        return y + (torch.round(y * n) / n - y).detach()                    # forward: the codes; backward: identity


class CodecFrontEnd(nn.Module):
    """sensor (native) -> bilinear resize to mmdet's keep-ratio size -> zero pad to `pad` -> receiver."""

    def __init__(self, bits, scale=(667, 400), pad=32, receiver="muzone_s", init_rho=1.3, levels="uniform", per_channel=True,
                 receiver_cfg=None):
        super().__init__()
        self.scale, self.pad = tuple(scale), pad
        self.sensor = SensorCodec(bits, init_rho=init_rho, levels=levels, per_channel=per_channel)
        assert receiver in ("muzone_s", "direct"), receiver
        rc = dict(receiver_cfg or {})
        rc.pop("init_rho", None)                                            # the receiver has no mu-law: rho belongs to the sensor
        self.receiver = MuZoneAdapter(bit_depth=0, mulaw=False, identity=(receiver == "direct"), **rc)
        self.receiver.rho.requires_grad_(False)                              # unused (mu-law off): mu lives in the sensor

    def resized_size(self, h, w):
        nw, nh = rescale_size((w, h), self.scale)                           # the size mmcv.imrescale (mmdet Resize) produces
        return nh, nw

    def forward(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        x = self.sensor(x)
        h, w = x.shape[-2:]
        nh, nw = self.resized_size(h, w)
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        ph, pw = -(-nh // self.pad) * self.pad, -(-nw // self.pad) * self.pad
        x = F.pad(x, (0, pw - nw, 0, ph - nh))
        return self.receiver(x)[0]


@MODELS.register_module()
class MuZoneCodecResNet(ResNet):
    """ResNet behind the native-resolution codec. `codec` holds CodecFrontEnd's arguments; `adapter` the receiver's flags."""

    def __init__(self, codec=None, adapter=None, **kwargs):
        super().__init__(in_channels=3, **kwargs)
        self.codec = CodecFrontEnd(receiver_cfg=adapter, **(codec or {}))

    def forward(self, x):
        return super().forward(self.codec(x))


@MODELS.register_module()
class NativeDetDataPreprocessor(DetDataPreprocessor):
    """Native-size batch (no padding here: every LOD frame is 1200x800); the metadata get the shapes of the resized, padded tensor
    that CodecFrontEnd builds, so anchors (pad_shape) and rescaling (img_shape, scale_factor from DeferredResize) are unchanged."""

    def __init__(self, model_pad=32, **kwargs):
        kwargs["pad_size_divisor"] = 1
        super().__init__(**kwargs)
        self.model_pad = model_pad

    def forward(self, data, training=False):
        data = super().forward(data, training)
        shapes = {tuple(s.img_shape) for s in data["data_samples"]}
        assert len({tuple(t.shape[-2:]) for t in data["inputs"]}) == 1, "native batch must share one size"
        p = self.model_pad
        hmax = max(-(-h // p) * p for h, _ in shapes); wmax = max(-(-w // p) * p for _, w in shapes)
        assert len(shapes) == 1, f"one resized size per batch expected, got {shapes}"
        for s in data["data_samples"]:
            s.set_metainfo({"batch_input_shape": (hmax, wmax), "pad_shape": (hmax, wmax)})
        return data
