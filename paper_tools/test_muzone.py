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

# quantisation: b-bit output of stage 1 has at most 2^b levels, the gradient passes (straight-through), and mulaw=False works
for bits in (8, 6, 4):
    q = MuZoneAdapter(bit_depth=14, quant_bits=bits)
    q.gain.data.fill_(1.0); q.beta.data.fill_(1.0); q.eta.data.fill_(-20.0)     # make stages 2-4 near-identity to count levels
    with torch.no_grad():
        n_levels = torch.unique(torch.round(q(x.clone())[0] * 1e6)).numel()   # 1e-6 bins: above float noise of stages 2-4
    print(f"quant {bits} bits: {n_levels} distinct output values (<= {2 ** bits})")
    assert n_levels <= 2 ** bits
q = MuZoneAdapter(bit_depth=14, quant_bits=4, predictor=True)
q(x.clone())[0].mean().backward()
assert q.rho.grad is not None and q.rho.grad.abs().item() > 0, "no gradient through quantiser"
u = MuZoneAdapter(bit_depth=14, quant_bits=6, mulaw=False)(x.clone())[0]
print("OK quantisation (STE gradient to rho:", f"{q.rho.grad.item():.3e})")

# ---- review N1: in quantised mode nothing below the link may reach the output (no full-precision side information)
torch.manual_seed(1)
full_q = MuZoneAdapter(bit_depth=14, colour=True, predictor=True, local=True, learned_dn=True, quant_bits=4).eval()
with torch.no_grad():
    for p in full_q.parameters():
        if p.requires_grad: p.add_(0.05 * torch.randn_like(p))         # non-trivial heads, so a leak would show
    xin = torch.rand(1, 3, 96, 128)                                     # already in [0, 1]
    mu = torch.exp(full_q.rho.clamp(-3, 6)); lv = 15.0
    code = torch.round(torch.log1p(mu * xin) / torch.log1p(mu) * lv)    # the 4-bit code each pixel sends
    # a different input that sends the SAME codes: move every pixel inside its own quantisation cell
    lo = (torch.expm1((code - 0.49) / lv * torch.log1p(mu)) / mu).clamp(0, 1)
    hi = (torch.expm1((code + 0.49) / lv * torch.log1p(mu)) / mu).clamp(0, 1)
    xin2 = lo + (hi - lo) * torch.rand_like(xin)
    same = (torch.round(torch.log1p(mu * xin2) / torch.log1p(mu) * lv) == code).all().item()
    d = (full_q(xin)[0] - full_q(xin2)[0]).abs().max().item()
print(f"N1: inputs with identical 4-bit codes ({same}) -> max output difference {d:.2e}")
assert same and d < 1e-6, "information below the quantisation step reaches the output"
core_q = MuZoneAdapter(bit_depth=14, quant_bits=4).eval()
fresh = MuZoneAdapter(bit_depth=14, colour=True, predictor=True, local=True, learned_dn=True, quant_bits=4).eval()
with torch.no_grad():
    print(f"N1: full model == core at init in quantised mode: max diff {(fresh(xin)[0] - core_q(xin)[0]).abs().max().item():.2e}")
    assert (fresh(xin)[0] - core_q(xin)[0]).abs().max().item() < 1e-6
g = MuZoneAdapter(bit_depth=14, quant_bits=4, predictor=True)
g(xin)[0].mean().backward(); assert g.rho.grad.abs().item() > 0
print("OK N1 (rho gradient via STE:", f"{g.rho.grad.item():.3e})")
