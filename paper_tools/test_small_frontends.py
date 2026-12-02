"""Checks for small_frontends.py: parameter count, output in [0, 1], monotone in x, y(0)~0 and y(1)=1, gradient to every parameter,
lut7 == identity at init. Run from mmdetection_github/:  python ../paper_tools/test_small_frontends.py"""
import torch
from mmdet.models.backbones.small_frontends import SmallFrontEnd
torch.manual_seed(0)
x = torch.linspace(0, 1, 1001).view(1, 1, 1, -1).repeat(1, 3, 1, 1)
for kind, n_expected in (("gamma", 1), ("gge", 3), ("yj", 1), ("lut7", 7)):
    m = SmallFrontEnd(kind)
    with torch.no_grad():
        for p in m.parameters(): p.add_(0.05 * torch.randn_like(p))       # away from the init point
    y = m(x)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    mono = bool((y[..., 1:] - y[..., :-1] >= -1e-6).all())
    y.mean().backward()
    grads = all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    print(f"{kind:6s} params {n}  y in [{y.min().item():.4f}, {y.max().item():.4f}]  y(1)={y[..., -1].mean().item():.4f}  monotone {mono}  grads {grads}")
    assert n == n_expected and mono and grads and y.min() >= -1e-6 and abs(y[..., -1].mean().item() - 1) < 1e-4
lut = SmallFrontEnd("lut7")
assert (lut(x) - x).abs().max() < 1e-5, "lut7 is not the identity at init"
print("OK")
