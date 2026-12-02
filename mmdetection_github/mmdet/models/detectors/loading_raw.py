# Copyright (c) OpenMMLab. All rights reserved.
"""
loading_raw.py
─────────────────────────────────────────────────────────────────────────────
Custom data loading pipeline component for RAW sensor images.
"""

import numpy as np
import rawpy
from mmdet.registry import TRANSFORMS
from mmcv.transforms.base import BaseTransform


@TRANSFORMS.register_module()
class LoadRAWFromFile(BaseTransform):
    """
    Load a RAW image from file.

    Required Keys:
    - img_path

    Modified Keys:
    - img
    - img_shape
    - ori_shape

    This loader is designed for the JICPHyperISPResNet backbone. It performs
    the following steps:
    1. Opens a RAW file (e.g., .nef, .dng, .arw) using rawpy.
    2. Extracts the raw Bayer mosaic.
    3. Performs linearization by subtracting the black level and scaling to
       the sensor's maximum value (white level).
    4. Packs the 2x2 RGGB Bayer pattern into a 4-channel tensor. This avoids
       demosaicing artifacts and preserves the original sensor data.
    """

    def __init__(self, to_float32: bool = True, **kwargs):
        super().__init__()
        self.to_float32 = to_float32

    def transform(self, results: dict) -> dict:
        """
        Functions to load RAW image.
        """
        filename = results['img_path']
        with rawpy.imread(filename) as raw:
            # 1. Extract mosaic and metadata
            mosaic = raw.raw_image_visible.astype(np.float32)
            black_level = raw.black_level_per_channel[0]  # Assuming uniform black level
            white_level = raw.white_level

            # 2. Linearization
            mosaic = (mosaic - black_level) / (white_level - black_level)
            mosaic = np.clip(mosaic, 0, 1)

            # 3. Pack Bayer pattern (RGGB) into 4 channels
            # H, W -> H/2, W/2, 4
            img = np.expand_dims(mosaic, axis=-1)
            img = np.concatenate((img[0::2, 0::2, :], img[0::2, 1::2, :],
                                  img[1::2, 0::2, :], img[1::2, 1::2, :]), axis=2)

            if self.to_float32:
                img = img.astype(np.float32)

        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        results['img_info'] = {'img_shape': img.shape[:2], 'ori_shape': img.shape[:2]}

        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(to_float32={self.to_float32})'