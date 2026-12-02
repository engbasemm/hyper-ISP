"""Gradient at the first convolution (manuscript §7.4). Does stage 1 (mu-law companding) change how much training signal reaches
the dark pixels, and does batch normalisation remove the effect?

For each trained model (seed 0, epoch 12, fine-tuned, 16-bit) and N fold-0 TRAINING images (never the test set), the detection loss
is back-propagated to the RAW input x (the tensor the backbone receives, in [0, 1]). |dL/dx| is averaged over the three channels per
pixel and then per bin of the pixel's linear level (channel mean of x; bins = deciles of that level over the chosen images). Conditions:
  muZone-S                 as trained
  muZone-S, no stage 1     the same weights with the mu-law switched off (identity), everything else unchanged
  no front end             its own trained model
each with batch normalisation as trained (running statistics; the protocol trains with norm_eval) and with batch statistics of the
image (BN in training mode). Reported per bin: mean |dL/dx| relative to the same condition's mean over all pixels, so the curves
compare where the gradient goes, not its overall scale; the absolute mean is also written.
CPU only (4 threads); the detector's weights are not changed.

    cd mmdetection_github && python ../paper_tools/gradient.py [--n 40]
Outputs: paper_hyper_isp/evidence/gradient_first_conv.txt, paper_hyper_isp/revision/figures/fig_gradient.{pdf,png}
"""
import argparse, copy, os, time
import numpy as np, torch
torch.set_num_threads(4)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs_main")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence", "gradient_first_conv.txt")
FIG = os.path.join(HERE, "..", "..", "paper_hyper_isp", "revision", "figures")
EDGES, LAB = None, None                                   # deciles of the pixel level on the chosen images (set in main)
C = ["#257de0", "#f47230", "#00b894"]; LS = ["-", "--", ":"]; MK = ["o", "s", "^"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def load(run):
    cfg = Config.fromfile(os.path.join(RUNS, run, "config.py"))
    cfg.model.backbone.init_cfg = None
    m = MODELS.build(cfg.model)
    sd = torch.load(os.path.join(RUNS, run, "epoch_12.pth"), map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd, strict=True)
    return cfg, m


def dataset(cfg):
    ds = DATASETS.build(copy.deepcopy(cfg.test_dataloader.dataset))
    return ds, {os.path.splitext(os.path.basename(ds.get_data_info(i)["img_path"]))[0]: i for i in range(len(ds))}


def levels(cfg, model, ids):
    ds, pos = dataset(cfg); L = []
    for i in ids:
        d = ds[pos[i]]; h, w = d["data_samples"].img_shape
        x = model.data_preprocessor({"inputs": [d["inputs"]], "data_samples": [d["data_samples"]]}, False)["inputs"]
        L.append(x[0, :, :h, :w].clamp(0, 1).mean(0).flatten().numpy())
    return np.concatenate(L)


def measure(cfg, model, ids, bn_batch, stage1=True):
    model = copy.deepcopy(model).eval()
    if not stage1:
        model.backbone.muzone.mulaw = False
    if bn_batch:
        for mod in model.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.train()
    for p in model.parameters():
        p.requires_grad_(False)
    ds, pos = dataset(cfg)
    s, n, tot, cnt = np.zeros(len(LAB)), np.zeros(len(LAB)), 0.0, 0
    for i in ids:
        d = ds[pos[i]]
        b = model.data_preprocessor({"inputs": [d["inputs"]], "data_samples": [d["data_samples"]]}, False)
        x = b["inputs"].clone().requires_grad_(True)
        loss = model.loss(x, b["data_samples"])
        L = sum((sum(t.sum() for t in v) if isinstance(v, (list, tuple)) else v.sum()) for k, v in loss.items() if "loss" in k)
        g, = torch.autograd.grad(L, x)
        h, w = d["data_samples"].img_shape
        g = g[0, :, :h, :w].abs().mean(0).numpy(); lv = x[0, :, :h, :w].detach().clamp(0, 1).mean(0).numpy()
        k = np.clip(np.digitize(lv, EDGES) - 1, 0, len(LAB) - 1)
        s += np.bincount(k.ravel(), g.ravel(), len(LAB))[:len(LAB)]; n += np.bincount(k.ravel(), None, len(LAB))[:len(LAB)]
        tot += g.sum(); cnt += g.size
    return s / np.maximum(n, 1) / (tot / cnt), tot / cnt, n / n.sum()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); a = ap.parse_args()
    register_all_modules(); init_default_scope("mmdet")
    rng = np.random.RandomState(0)
    ids = list(rng.choice(open(os.path.join(HERE, "splits", "lod_f0_train.txt")).read().split(), a.n, replace=False))
    conds = []
    cfg_s, m_s = load("muzone_s_16bit_test_s0_e12d"); cfg_d, m_d = load("direct_16bit_test_s0_e12d")
    # the test-split config loads test images; point it at the training images (same pipeline, same annotations format)
    for cfg in (cfg_s, cfg_d):
        cfg.test_dataloader.dataset.ann_file = os.path.join(HERE, "splits", "lod_f0_train.txt")
    global EDGES, LAB
    EDGES = np.quantile(levels(cfg_s, m_s, ids), np.linspace(0, 1, 11)); EDGES[-1] += 1e-6
    LAB = [f"{EDGES[j]:.3f}" for j in range(10)]
    out = [f"# produced by paper_tools/gradient.py at {time.strftime('%F %T')}; seed-0 fine-tuned 16-bit models (epoch 12), "
           f"{a.n} LOD fold-0 TRAINING images (seed 0 draw), CPU. |dL/dx| at the RAW input, per linear-level bin, relative to the "
           "condition's mean over all pixels.", f"# images: {' '.join(ids)}", ""]
    res = {}
    for bn in (False, True):
        for name, cfg, m, st in (("muZone-S", cfg_s, m_s, True), ("muZone-S, no stage 1", cfg_s, m_s, False),
                                 ("no front end", cfg_d, m_d, True)):
            r, absm, frac = measure(cfg, m, ids, bn, st); res[(bn, name)] = r
            out.append(f"BN {'batch' if bn else 'as trained'} | {name:22s} | mean|g| {absm:.3e} | " +
                       " ".join(f"{v:6.2f}" for v in r))
            print(out[-1], flush=True)
    out.insert(3, "pixel share per bin: " + " ".join(f"{l}:{f:.3f}" for l, f in zip(LAB, frac)))
    out.insert(4, "decile bins, lower edges (linear level): " + " ".join(LAB) + f" (top {EDGES[-1]:.3f})")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, bn in zip(axes, (False, True)):
        for i, name in enumerate(("muZone-S", "muZone-S, no stage 1", "no front end")):
            lab = name.replace("muZone", r"$\mu$Zone")
            ax.plot(range(len(LAB)), res[(bn, name)], color=C[i], ls=LS[i], marker=MK[i], ms=3, lw=1.4, label=lab)
        ax.set_yscale("log"); ax.set_xticks(range(len(LAB))); ax.set_xticklabels(LAB, rotation=45, fontsize=5.5)
        ax.set_xlabel("linear level of the pixel (decile, lower edge)"); ax.axhline(1, color=AXIS, lw=0.6)
        ax.set_title("batch norm. as trained" if not bn else "batch norm. on image statistics", fontsize=8, color=INK)
    axes[0].set_ylabel(r"$|\partial L/\partial x|$ / mean")
    axes[1].legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout(); os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_gradient.pdf")); fig.savefig(os.path.join(FIG, "fig_gradient.png"), dpi=200)
    open(EVID, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
