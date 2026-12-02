"""Diagnostic (author, 2 Dec 2026; explanatory, not a declared test): how far each front end leaves the frozen ResNet-50's features
from the statistics the network was pretrained for, stage by stage.

With a frozen backbone (frozen_stages = 4, norm_eval) every BatchNorm keeps its ImageNet running mean / variance. For each BN in the
stem and stages 1-4 we measure, over N validation images (LOD fold 0 validation list, never the test set), the per-channel mean m and
variance v of the BN's INPUT, and compare with its running statistics (mu_r, s2_r):
    KL  = 0.5 * (log(s2_r / v) + (v + (m - mu_r)^2) / s2_r - 1)     (Gaussian, per channel; averaged over channels and layers)
    shift = |m - mu_r| / s_r        logstd = |log(sqrt(v) / s_r)|
Small = the features look like the ones the pretrained network expects. Also: linear CKA of each model's pooled stage outputs with
RAW-Adapter's (N x C), and the learned per-stage scale / shift of muZone-F and its control.
"none" = raw linear input straight into the frozen network (muZone-S config with the front end set to identity).

    cd mmdetection_github; python ../paper_tools/feature_stats.py [--n 200] [--device cuda:0]
Writes paper_hyper_isp/evidence/feature_stats.txt.
"""
import argparse, os, re, sys, time
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.runner import load_checkpoint
from torch.nn.modules.batchnorm import _BatchNorm

HERE = os.path.dirname(os.path.abspath(__file__))
PRE = os.path.join(HERE, "runs_preeval")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
RUNS = [("none", "muzone_s_frz_16bit_f0_s0_e12d"), ("muZone-S", "muzone_s_frz_16bit_f0_s0_e12d"),
        ("full muZone", "muzone_frz_16bit_f0_s0_e12d"), ("control (calib only)", "direct_f_frz_16bit_f0_s0_e12d"),
        ("muZone-F", "muzone_f_frz_16bit_f0_s0_e12d"), ("RAW-Adapter", "raw_adapter_frz_16bit_f0_s0_e12d")]
STAGE = re.compile(r"^(bn1|norm1|layer([1-4])\.)")


def stage_of(name):
    m = STAGE.match(name)
    return None if m is None else (0 if m.group(2) is None else int(m.group(2)))


def build(label, run, device):
    from mmdet.utils import register_all_modules
    from mmdet.registry import MODELS
    register_all_modules()
    d = os.path.join(PRE, run)
    cfg = Config.fromfile(os.path.join(d, "config.py"))
    if cfg.get("custom_imports"):
        import importlib
        for m in cfg.custom_imports["imports"]:
            importlib.import_module(m)
    if label == "none":
        cfg.model.backbone.adapter = dict(identity=True)
    cfg.model.backbone.pop("init_cfg", None)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, os.path.join(d, "epoch_12.pth"), map_location="cpu", strict=(label != "none"), logger="silent")
    return cfg, model.to(device).eval()


def dataset(cfg, n):
    from mmdet.registry import DATASETS
    ds = DATASETS.build(cfg.test_dataloader.dataset)
    return [ds[i] for i in range(min(n, len(ds)))]


@torch.no_grad()
def measure(model, items, device):
    bb = model.backbone
    acc, hooks = {}, []
    for name, mod in bb.named_modules():
        if isinstance(mod, _BatchNorm) and stage_of(name) is not None:
            def hook(m, inp, name=name):
                x = inp[0].double()
                s = acc.setdefault(name, [0.0, 0.0, 0])
                s[0] = s[0] + x.sum((0, 2, 3)); s[1] = s[1] + (x * x).sum((0, 2, 3)); s[2] += x.numel() // x.shape[1]
            hooks.append(mod.register_forward_pre_hook(hook))
    pooled = None
    for it in items:
        b = model.data_preprocessor(pseudo_collate([it]), False)
        outs = bb(b["inputs"].to(device))
        p = [o.mean((2, 3)).double().cpu() for o in outs]
        pooled = p if pooled is None else [torch.cat([a, q]) for a, q in zip(pooled, p)]
    for h in hooks:
        h.remove()
    per_stage = {}
    mods = dict(bb.named_modules())
    for name, (s1, s2, n) in acc.items():
        bn = mods[name]
        m = s1 / n; v = (s2 / n - m * m).clamp_min(1e-12)
        mr, vr = bn.running_mean.double(), bn.running_var.double().clamp_min(1e-12)
        kl = 0.5 * (torch.log(vr / v) + (v + (m - mr) ** 2) / vr - 1)
        shift = (m - mr).abs() / vr.sqrt(); lstd = (0.5 * torch.log(v / vr)).abs()
        per_stage.setdefault(stage_of(name), []).append((kl.mean().item(), shift.mean().item(), lstd.mean().item()))
    return per_stage, pooled


def cka(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    return ((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(EVID, "feature_stats.txt"))
    g = ap.parse_args()
    res, pooled, calib, ref_bn = {}, {}, {}, None
    items = None
    for label, run in RUNS:
        if not os.path.exists(os.path.join(PRE, run, "epoch_12.pth")):
            print(f"skip {label}: {run} has no checkpoint"); continue
        cfg, model = build(label, run, g.device)
        if items is None:
            items = dataset(cfg, g.n)
        bn = model.backbone.layer2[0].bn1.running_mean.cpu()        # every frozen model must carry the same ImageNet statistics
        ref_bn = bn if ref_bn is None else ref_bn
        assert torch.equal(bn, ref_bn), f"{label}: BN running statistics differ from the other models"
        res[label], pooled[label] = measure(model, items, g.device)
        if hasattr(model.backbone, "calib"):
            calib[label] = [(c.g.abs().mean().item(), c.b.abs().mean().item(), c.g.abs().max().item()) for c in model.backbone.calib]
        print(f"done {label}", flush=True)
        del model; torch.cuda.empty_cache()
    names = ["stem", "stage 1", "stage 2", "stage 3", "stage 4"]
    L = [f"# produced by paper_tools/feature_stats.py at {time.strftime('%F %T')} on {len(items)} LOD fold-0 VALIDATION images",
         "# (never the test set); models: the frozen-backbone pilot runs (seed 0, epoch 12). Diagnostic, not a declared test.",
         "# Input statistics of every BatchNorm in the frozen ResNet-50 vs its ImageNet running statistics, averaged per stage.",
         "", "## Gaussian KL to the ImageNet statistics (lower = closer to what the pretrained network expects)",
         f"{'front end':22s} " + " ".join(f"{n:>9s}" for n in names)]
    for k, v in res.items():
        L.append(f"{k:22s} " + " ".join(f"{sum(a[0] for a in v[s]) / len(v[s]):9.3f}" for s in range(5)))
    L += ["", "## mean shift |m - mu_r| / s_r   (same layout)"]
    for k, v in res.items():
        L.append(f"{k:22s} " + " ".join(f"{sum(a[1] for a in v[s]) / len(v[s]):9.3f}" for s in range(5)))
    L += ["", "## spread mismatch |log(s / s_r)|   (same layout)"]
    for k, v in res.items():
        L.append(f"{k:22s} " + " ".join(f"{sum(a[2] for a in v[s]) / len(v[s]):9.3f}" for s in range(5)))
    if "RAW-Adapter" in pooled:
        L += ["", "## linear CKA with RAW-Adapter's pooled stage outputs (1 = same representation up to rotation/scale)",
              f"{'front end':22s} " + " ".join(f"{n:>9s}" for n in names[1:])]
        for k, p in pooled.items():
            L.append(f"{k:22s} " + " ".join(f"{cka(p[s], pooled['RAW-Adapter'][s]):9.3f}" for s in range(4)))
    if calib:
        L += ["", "## learned per-stage calibration h * (1 + g) + b: mean |g|, mean |b|, max |g|"]
        for k, c in calib.items():
            L.append(f"{k:22s} " + "  ".join(f"S{i + 1}: {a:.3f} {b:.3f} {m:.3f}" for i, (a, b, m) in enumerate(c)))
    os.makedirs(os.path.dirname(g.out), exist_ok=True)
    open(g.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
