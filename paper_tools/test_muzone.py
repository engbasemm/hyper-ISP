"""Checks for muzone_adapter.py: (1) all flags off == v1 (HyperISPAdapter) forward; (2) at initialisation every added component
is a no-op; (3) gradients reach every trainable parameter after a perturbation; (4) trainable parameter count per configuration.
Run from mmdetection_github/:  python ../paper_tools/test_muzone.py"""
import torch
from mmdet.models.backbones.hyper_isp_adapter import HyperISPAdapter
from mmdet.models.backbones.muzone_adapter import MuZoneAdapter

torch.manual_seed(0)
x = (torch.rand(2, 3, 96, 128) ** 3) * 16383.0                  # dark-skewed 14-bit input
v1 = HyperISPAdapter(bit_depth=14, enable_diagnostics=False).eval()
ref = v1(x.clone())[0]
CFG = {"v1 (all off)": {}, "+colour": dict(colour=True), "+predictor": dict(colour=True, predictor=True),
       "+local": dict(colour=True, predictor=True, local=True),
       "+learned_dn (full)": dict(colour=True, predictor=True, local=True, learned_dn=True)}
for name, cfg in CFG.items():
    m = MuZoneAdapter(bit_depth=14, **cfg).eval()
    out = m(x.clone())[0]
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{name:22s} trainable {n:6d}   max |out - v1| at init = {(out - ref).abs().max().item():.2e}")
    assert (out - ref).abs().max().item() < 1e-6, name
# gradients reach every parameter once the zero-initialised heads are perturbed
m = MuZoneAdapter(bit_depth=14, colour=True, predictor=True, local=True, learned_dn=True).train()
with torch.no_grad():
    for p in m.parameters():
        if p.requires_grad: p.add_(1e-2 * torch.randn_like(p))
m(x.clone())[0].mean().backward()
missing = [k for k, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
print("parameters without gradient:", missing or "none")
assert not missing
print("OK")

# the generic wrapper builds with a Swin-T backbone and runs forward
from mmdet.models.backbones.muzone_adapter import MuZoneBackbone
w = MuZoneBackbone(backbone=dict(type="SwinTransformer", embed_dims=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                                 window_size=7, out_indices=(1, 2, 3)),
                   adapter=dict(colour=True, predictor=True, local=True, learned_dn=True)).eval()
with torch.no_grad():
    print("Swin-T wrapper outputs:", [tuple(o.shape) for o in w(x[:1].clone())])
print("OK wrapper")
