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
