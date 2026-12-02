"""Unit tests for muZone-E (amendment 11).  cd mmdetection_github; python ../paper_tools/test_muzone_e.py"""
import sys, torch
sys.path.insert(0, "../paper_tools")
from mmdet.utils import register_all_modules; register_all_modules()
import mmdet.models.backbones.muzone_adapter, mmdet.models.backbones.muzone_film, mmdet.models.backbones.muzone_dual  # noqa
import mmdet.models.backbones.muzone_dual3  # noqa
from mmdet.registry import MODELS
import preeval
ok = 0
def check(c, msg):
    global ok
    assert c, msg; ok += 1; print("ok", msg)
preeval.OUT = "/tmp/claude-1000/-media-basem-Collection-Work-Academic-PHDWork-PHD-Topics-DualNeuralCVISP/a789de19-1624-40a7-85be-91cc6a43c0af/scratchpad/cfgtest"
from mmengine.config import Config
models = {}
for m in ("muzone_d", "muzone_e", "direct_e", "muzone_enowb", "muzone_enocnr", "muzone_enoaa"):
    n, p = preeval.make_config(m, 16, 12, seed=0, split="fold0", lr_decay=True, frozen=True)
    c = Config.fromfile(p); mod = MODELS.build(c.model.backbone); mod.init_weights(); mod.train(); models[m] = mod
tr = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)
check(tr(models["muzone_e"]) == tr(models["muzone_d"]) + 1 == 87666, f"muZone-E trainable = D + 1 = {tr(models['muzone_e'])}")
check(tr(models["muzone_enocnr"]) == 87665, "no-CNR variant = D's count")
e = models["muzone_e"]
check(abs(torch.sigmoid(e.cnr_k).item() - 0.9) < 0.01, "kappa starts at 0.90")
# gray world: a cast image becomes neutral on average
x = torch.rand(2, 3, 64, 96) * 0.3 + 0.05; x[:, 1] *= 2.0; x[:, 2] *= 0.6
w = e.white_balance(x); mc = w.mean(dim=(2, 3))
check(((mc.max(1).values - mc.min(1).values) / mc.mean(1)).max() < 0.02, "gray world removes a colour cast")
check(torch.allclose(e.white_balance(torch.full((1, 3, 8, 8), 0.2)), torch.full((1, 3, 8, 8), 0.2)), "neutral image unchanged")
# CNR keeps luminance, reduces chroma variance
x = torch.rand(1, 3, 64, 64) * 0.5 + 0.1
y = e.chroma_nr(x)
check(torch.allclose(y.mean(1), x.mean(1), atol=1e-5), "CNR keeps the luminance")
cvar = lambda t: (t - t.mean(1, keepdim=True)).var().item()
check(cvar(y) < 0.3 * cvar(x), f"CNR cuts chroma variance ({cvar(x):.4f} -> {cvar(y):.4f})")
# AA side path: same output shapes as D's
s = torch.rand(1, 10, 128, 192)
oa, od = e.side(s), models["muzone_d"].side(s)
check(all(a.shape == b.shape for a, b in zip(oa, od)), "AA side path: same shapes as D")
# full forward + gradient to kappa and the side path
inp = torch.rand(2, 3, 128, 192) * 0.2
out = e(inp); loss = sum(o.mean() for o in out); loss.backward()
check(len(out) == 4 and e.cnr_k.grad is not None and e.cnr_k.grad.abs() > 0, "forward runs; gradient reaches kappa")
check(e.side.c0.weight.grad is not None, "gradient reaches the side path")
check(models["direct_e"].muzone.identity, "direct_e has no muZone front end")
print(f"{ok} checks passed")
