# Copyright (c) OpenMMLab. All rights reserved.

# Please refer to https://mmengine.readthedocs.io/en/latest/advanced_tutorials/config.html#a-pure-python-style-configuration-file-beta for more details. # noqa
# mmcv >= 2.0.1
# mmengine >= 0.8.0

from mmengine.config import read_base

with read_base():
    from .._base_.models.retinanet_r50_fpn import *
    from .._base_.datasets.coco_detection import *
    from ..common.ms_3x_coco import *
    from .._base_.default_runtime import *

# model settings
model.update(
    backbone=dict(
        _delete_=True,  # Remove the ResNet-50 definition from the base config
        type='JICPHyperISPResNet',
        # --- ResNet settings ---
        depth=18,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet18'),
        # --- HyperISP settings ---
        bit_depth=14,
        isp_out_channels=3,
        # --- JICP Reconstruction Decoder (Branch B) ---
        use_reconstruction=True,
        recon_N=64,  # Internal channels of analysis/synthesis transforms
        recon_M=16,  # Latent channels (bottleneck width)
        recon_use_compressai=True,
        recon_use_gdn=True,
        recon_use_perceptual=False,  # VGG loss is heavy, enable if needed
        recon_train_only=True,  # No overhead at inference
        recon_loss_weight=0.1,  # Initial weight for the reconstruction loss
        recon_target='isp_output',  # Self-supervised: reconstructs ISP output
        # --- JICP Joint Loss settings ---
        use_uncertainty_weighting=True,  # Auto-tunes rate/dist/perc losses
        bpp_target=0.15,  # Optional: soft constraint on bits-per-pixel
        # --- Visualization settings ---
        vis_subdir='jicp_retinanet_r18',
        vis_interval=500  # Save a [RAW|ISP|Recon] grid every 500 steps
    ),
    neck=dict(in_channels=[64, 128, 256, 512]))

# The custom training loop logic is required to handle the JICP loss.
# The example below shows how you might define a custom runner in your config.
# This assumes you have created a `JICPEpochBasedTrainLoop` in your codebase.

# from mmdet.engine.runner import JICPEpochBasedTrainLoop
# train_cfg.update(type=JICPEpochBasedTrainLoop)

# If not using a custom runner, you must implement a hook to inject the loss.
# The 'training_hook_example' in 'jicp_hyper_isp_resnet.py' shows how.

# NOTE: This config assumes your dataset provides RAW images.
# You will need to adjust the data pipeline to load RAW data instead of RGB.
# For example, change `LoadImageFromFile` to a custom `LoadRAWFromFile`.