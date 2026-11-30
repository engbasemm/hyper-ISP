"""DeferredResize: mmdet's Resize for everything except the image. Boxes are rescaled, and img_shape / scale_factor / keep_ratio are
set exactly as Resize sets them, but the image keeps its native size; the model resizes it after the sensor codec
(mmdet/models/backbones/muzone_codec.py). Place it AFTER RandomFlip: RandomFlip flips boxes with the image's own width, so it must
see native image and native boxes together (a horizontal flip commutes with the 2x bilinear downscale on LOD's even widths).
Tested in paper_tools/test_codec.py. Loaded through the config (custom_imports)."""
from mmcv.image import rescale_size

from mmdet.registry import TRANSFORMS
from mmdet.datasets.transforms.transforms import Resize


@TRANSFORMS.register_module()
class DeferredResize(Resize):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.keep_ratio and self.scale, "only the keep-ratio, fixed-scale Resize of the LOD configs is supported"

    def _resize_img(self, results):
        if results.get("img", None) is None:
            return
        h, w = results["img"].shape[:2]
        nw, nh = rescale_size((w, h), results["scale"])                   # what mmcv.imrescale would return
        results["img_shape"] = (nh, nw)
        results["scale_factor"] = (nw / w, nh / h)                           # as Resize: new size / old size, per axis
        results["keep_ratio"] = self.keep_ratio
