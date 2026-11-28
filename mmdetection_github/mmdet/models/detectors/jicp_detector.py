# Copyright (c) OpenMMLab. All rights reserved.
"""
jicp_detector.py
─────────────────────────────────────────────────────────────────────────────
JICPDetector Wrapper

This module provides a generic detector wrapper that solves the problem of
integrating backbone-level auxiliary losses into the mmdetection training
framework.

Problem:
The standard `train_step` in `BaseDetector` computes losses from the detector's
components (neck, head) but is unaware of losses computed inside the backbone,
such as the reconstruction loss from `JICPHyperISPResNet`.

Solution:
`JICPDetector` acts as a proxy. It is configured in place of a standard
detector (e.g., RetinaNet, FCOS). Internally, it builds the specified
detector. It then overrides `train_step` to:

1. Call the wrapped detector's `train_step` to get the standard detection
   losses.
2. Access the backbone (`self.detector.backbone`).
3. Call `get_jicp_loss()` and `get_jicp_log_dict()` to retrieve the
   reconstruction loss and associated log variables.
4. Add the JICP loss to the total loss dictionary.
5. Merge the JICP log dictionary for proper logging.

This approach is clean, requires no modification to mmdet's core training
loop, and is fully compatible with distributed training.

Config Example:
----------------
model = dict(
    type='JICPDetector',  # Use the wrapper
    detector=dict(       # Define the actual detector inside
        type='RetinaNet',
        backbone=dict(
            type='JICPHyperISPResNet',
            ...
        ),
        neck=...,
        bbox_head=...
    )
)
"""
from mmdet.registry import MODELS
from .base import BaseDetector


@MODELS.register_module()
class JICPDetector(BaseDetector):
    """Wrapper for detectors using JICPHyperISPResNet to handle auxiliary loss."""

    def __init__(self, detector: dict, **kwargs):
        super().__init__(**kwargs)
        self.detector = MODELS.build(detector)

    @property
    def with_neck(self):
        return hasattr(self.detector, 'neck') and self.detector.neck is not None

    # ... (forward methods simply pass through to self.detector)
    def forward(self, inputs, data_samples=None, mode='tensor'):
        return self.detector(inputs, data_samples, mode)

    def train_step(self, data, optim_wrapper):
        # Get standard detection losses from the wrapped detector
        losses = self.detector.train_step(data, optim_wrapper)

        # Get JICP auxiliary loss from the backbone
        jicp_loss = self.detector.backbone.get_jicp_loss()
        if jicp_loss is not None:
            losses['loss_jicp'] = jicp_loss
            losses.update(self.detector.backbone.get_jicp_log_dict())

        return losses