"""Uniform b-bit quantisation of a linear RAW image at load time (the baseline of the learned companded quantiser):
x -> round(x / full * (2^b - 1)) * full / (2^b - 1), with full = 65535 for 16-bit reads and 255 for 8-bit reads. Applied after
LoadImageFromFile, before resizing, so the detector and any front end see only 2^b levels, as from a sensor that drops low bits.
Loaded through the config (custom_imports)."""
import numpy as np
from mmcv.transforms import BaseTransform

from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class QuantiseRAW(BaseTransform):

    def __init__(self, bits, full=65535.0):
        self.bits, self.full = int(bits), float(full)

    def transform(self, results):
        img = results["img"].astype(np.float32)
        levels = float(2 ** self.bits - 1)
        results["img"] = np.round(img / self.full * levels) * (self.full / levels)
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(bits={self.bits}, full={self.full})"


@TRANSFORMS.register_module()
class CompandQuantise(BaseTransform):
    """Sensor model for the rate-accuracy study (review N3, M2): at NATIVE resolution, before any resizing, apply a fixed mu-law
    compander y = ln(1 + mu x) / ln(1 + mu) (mu = 0: linear) and a b-bit quantiser, x = value / full. The image passed on holds the
    2^b companded codes, scaled back to `full` so the usual normalisation (std = full) gives codes in [0, 1]. The rate is exactly b
    bits per pixel; the compander is a fixed curve, as in a sensor (a learned mu is learned elsewhere and then fixed here)."""

    # other fixed sensor curves (review v3.5, item 8.3), parameters fixed before any run (PREDECLARED.md):
    #   log   : y = log2(max(x, 2^-16) * 2^16) / 16             (pure logarithm over the 16-bit range)
    #   gamma : y = x^(1/2.2)                                      (display-style power law)
    #   knee  : slope 8 up to x = 1/16, which fills the lower half of the codes; linear above (sensor knee)
    CURVES = ("mulaw", "log", "gamma", "knee")

    def __init__(self, bits, mu=0.0, full=65535.0, curve="mulaw"):
        assert curve in self.CURVES, curve
        self.bits, self.mu, self.full, self.curve = int(bits), float(mu), float(full), curve

    def transform(self, results):
        x = np.clip(results["img"].astype(np.float32) / self.full, 0.0, 1.0)
        if self.curve == "log":
            x = np.log2(np.maximum(x, 2.0 ** -16) * 2.0 ** 16) / 16.0
        elif self.curve == "gamma":
            x = np.power(x, 1.0 / 2.2)
        elif self.curve == "knee":
            k, h = 1.0 / 16.0, 0.5
            x = np.where(x < k, x / k * h, h + (x - k) / (1.0 - k) * (1.0 - h))
        elif self.mu > 0:
            x = np.log1p(self.mu * x) / np.log1p(self.mu)
        levels = float(2 ** self.bits - 1)
        results["img"] = (np.round(x * levels) / levels * self.full).astype(np.float32)
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(bits={self.bits}, mu={self.mu}, full={self.full}, curve={self.curve})"
