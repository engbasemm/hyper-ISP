"""Paper figures that need no trained model (replacing the AI-generated images of the SIVP version). Everything is computed here:
analytic curves, the zone masks from the code (muzone_adapter.MuZoneAdapter._masks), and statistics of LOD *training* images
(fold-0 training list, never the test set). Numbers shown in the figures are written to paper_hyper_isp/evidence/.

    cd mmdetection_github && python ../paper_tools/make_figures.py
Outputs: paper_hyper_isp/revision/figures/fig_{companding,zones,quantisation,size}.pdf (+ .png previews)
         paper_hyper_isp/evidence/{lod_intensity_stats,quant_levels,quant_illustration}.txt
"""
import math, os, random, sys, time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
FIG = os.path.join(ROOT, "paper_hyper_isp", "revision", "figures")
EVID = os.path.join(ROOT, "paper_hyper_isp", "evidence")
IMG = os.path.join(HERE, "..", "data", "LOD_BMVC2021", "RAW_dark")
TRAIN_F0 = os.path.join(HERE, "splits", "lod_f0_train.txt")
N_STATS, STRIDE, SEED = 200, 8, 0
MUS = (3.7, 20.0, 255.0)                                  # 3.7 = muZone initial value (rho = 1.3); 20 and 255 for reference

# reference palette (dataviz skill, light surface), fixed order; identity also carried by line style / marker / direct labels
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def comp(x, mu):
    return np.log1p(mu * x) / math.log1p(mu)


def comp_inv(y, mu):
    return ((1.0 + mu) ** y - 1.0) / mu


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def evidence(name, lines):
    os.makedirs(EVID, exist_ok=True)
    head = f"# produced by paper_tools/make_figures.py at {time.strftime('%F %T')}\n"
    open(os.path.join(EVID, name), "w").write(head + "".join(l + "\n" for l in lines))


def load16(i):
    a = cv2.imread(os.path.join(IMG, f"{i}.png"), cv2.IMREAD_UNCHANGED)
    assert a is not None and a.dtype == np.uint16, i
    return a.astype(np.float64) / 65535.0


# ---------------------------------------------------------------- data statistics (fold-0 training images)
ids = [l.strip() for l in open(TRAIN_F0) if l.strip()]
sample = sorted(random.Random(SEED).sample(ids, N_STATS), key=int)
px = np.concatenate([load16(i)[::STRIDE, ::STRIDE].ravel() for i in sample])
q = {p: float(np.percentile(px, p)) for p in (50, 90, 99, 99.9)}
frac = {t: float((px < t).mean()) for t in (0.01, 0.05, 0.10, 0.25)}
evidence("lod_intensity_stats.txt", [
    f"# {N_STATS} LOD images drawn with seed {SEED} from the fold-0 TRAINING list (paper_tools/splits/lod_f0_train.txt), every "
    f"{STRIDE}th pixel per row and column, all three channels; x = 16-bit value / 65535",
    f"pixels: {px.size}",
    *(f"percentile {p}: {v:.5f}" for p, v in q.items()),
    *(f"fraction below {t}: {v:.4f}" for t, v in frac.items()),
    f"8-bit code of the median (as the default 8-bit read): {int(q[50] * 65535) >> 8}"])

# code levels that fall inside the dark half of the data, [0, median], per bit depth
bits = (4, 6, 8)
levels = {"uniform": [int(math.floor(q[50] * (2 ** b - 1))) + 1 for b in bits]}
for mu in MUS:
    levels[f"mu={mu:g}"] = [int(math.floor(comp(q[50], mu) * (2 ** b - 1))) + 1 for b in bits]
evidence("quant_levels.txt", [
    f"# quantisation levels inside [0, median] of LOD training pixels (median x = {q[50]:.5f}); uniform = b-bit quantiser on linear x,",
    "# mu=... = b-bit quantiser after mu-law companding; count = floor(c(median) * (2^b - 1)) + 1",
    "bits: " + " ".join(str(b) for b in bits),
    *(f"{k}: " + " ".join(str(v) for v in vs) for k, vs in levels.items())])

# ---------------------------------------------------------------- Figure: companding
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.05), gridspec_kw=dict(wspace=0.42))
x = np.linspace(0, 1, 2001)
a = ax[0]
a.plot(x, x, color=C[0], lw=1.5, ls=(0, (1, 1.5)), label="linear")
for k, (mu, ls) in enumerate(zip(MUS, ("-", "--", "-."))):
    a.plot(x, comp(x, mu), color=C[k + 1], lw=1.5, ls=ls, label=f"μ = {mu:g}" + (" (init.)" if k == 0 else ""))
a.axvline(q[50], color=INK2, lw=0.8, ls=":")
a.legend(fontsize=6, loc="lower right", handlelength=2.2)
a.set(xlabel="linear RAW value x", ylabel="companded value c(x)", xlim=(0, 1), ylim=(0, 1), title="(a) μ-law companding")
a.title.set_fontsize(8)

a = ax[1]
bins = np.logspace(-4, 0, 61)
h, _ = np.histogram(np.clip(px, 1e-4, 1), bins=bins)
a.bar(bins[:-1], h / h.sum() * 100, width=np.diff(bins) * 0.85, align="edge", color=C[0], edgecolor="none")
a.set_xscale("log")
top = (h / h.sum() * 100).max()
a.set_ylim(0, top * 1.25)
for p, ls in ((50, ":"), (99, "--")):
    a.axvline(q[p], color=INK2, lw=0.8, ls=ls)
    a.text(q[p], top * 1.22, f"p{p}", color=INK2, fontsize=6.5, va="top", ha="center",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
z0 = float((px == 0).mean()) * 100
a.annotate(f"x = 0\n({z0:.1f} %)", xy=(1.1e-4, (h[0] / h.sum()) * 100), xytext=(3e-4, top * 0.8), fontsize=6, color=INK2,
           arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
a.set(xlabel="linear RAW value x (log scale)", ylabel="share of pixels (%)", title="(b) LOD training pixels")
a.title.set_fontsize(8)

a = ax[2]
w = 0.2
keys = list(levels)
marks = ["", "//", "..", "xx"]
for k, key in enumerate(keys):
    xs = np.arange(len(bits)) + (k - 1.5) * w
    a.bar(xs, levels[key], width=w * 0.9, color=C[k], edgecolor="white", linewidth=0.6, hatch=marks[k],
          label="uniform" if key == "uniform" else key.replace("mu=", "μ-law, μ = "))
    for xi, v in zip(xs, levels[key]):
        a.text(xi, v * 1.08, str(v), ha="center", va="bottom", fontsize=5.5, color=INK2)
a.set_yscale("log")
a.set_xticks(np.arange(len(bits)), [f"{b} bits" for b in bits])
a.set(ylabel="levels in [0, median]", title="(c) codes given to the dark half")
a.title.set_fontsize(8)
a.legend(fontsize=6, loc="upper left", handlelength=1.2)
a.set_ylim(0.8, max(max(v) for v in levels.values()) * 8)
save(fig, "fig_companding")

# ---------------------------------------------------------------- Figure: zone masks (from the code)
sys.path.insert(0, os.path.join(HERE, "..", "mmdetection_github"))
from mmdet.models.backbones.muzone_adapter import MuZoneAdapter, GAIN_INIT, ZONES
m = MuZoneAdapter()
xt = torch.linspace(0, 1, 1001)
masks = [mk.numpy() for mk in m._masks(xt)]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 1.95), gridspec_kw=dict(wspace=0.3))
a = ax[0]
for k, (mk, ls) in enumerate(zip(masks, ("-", "--", "-.", ":"))):
    a.plot(xt.numpy(), mk, color=C[k], lw=1.5, ls=ls)
    lo, hi = ZONES[k]
    a.text((lo + hi) / 2, 1.04, f"zone {k + 1}", ha="center", fontsize=6.5, color=INK)
a.set(xlabel="companded value", ylabel="normalised mask", ylim=(0, 1.15), xlim=(0, 1),
      title="(a) soft intensity zones, τ = 0.05 (from the code)")
a.title.set_fontsize(8)
a = ax[1]
xc = xt.numpy()
a.plot(xc, xc, color=C[0], lw=1.5, ls=(0, (1, 1.5)), label="identity (start)")
lp = os.path.join(EVID, "learned_params_main.txt")                 # learned gains of muZone-S, read from the checkpoints
learned = [l.split() for l in open(lp) if l.split() and l.split()[0].isdigit()] if os.path.exists(lp) else []
for k, f in enumerate(learned):
    g = [float(v) for v in f[2:6]]
    yz = np.clip(sum(gi * xc * mk for gi, mk in zip(g, masks)), 0, 1)
    a.plot(xc, yz, color=C[1], lw=1.2, ls=("-", "--", "-.")[k % 3], label=f"learned, seed {f[0]}")
a.legend(fontsize=6, frameon=False, loc="lower right")
a.set(xlabel="companded value", ylabel="after zone gains", xlim=(0, 1), ylim=(0, 1),
      title="(b) stage 2 as a tone curve")
a.title.set_fontsize(8)
save(fig, "fig_zones")

# ---------------------------------------------------------------- Figure: quantisation on a real LOD training frame
fid = sorted(ids, key=int)[0]                       # selection rule fixed in advance: the first id of the fold-0 training list
x16 = load16(fid)
x8 = cv2.imread(os.path.join(IMG, f"{fid}.png"), cv2.IMREAD_COLOR).astype(np.float64) / 255.0   # the old 8-bit pipeline read
mu_q, b_q = 20.0, 4
xu4 = np.round(x16 * (2 ** b_q - 1)) / (2 ** b_q - 1)
xm4 = comp_inv(np.round(comp(x16, mu_q) * (2 ** b_q - 1)) / (2 ** b_q - 1), mu_q)
ref = float(np.percentile(x16, 99.5))


def disp(z):                                         # one display mapping for every tile: scale by the frame's p99.5, gamma 1/2.2
    return np.clip(z / ref, 0, 1) ** (1 / 2.2)


dark = x16 < np.median(x16)
def psnr_dark(z):
    mse = float(((z - x16)[dark] ** 2).mean())
    return 10 * math.log10(float(np.median(x16)) ** 2 / mse) if mse > 0 else float("inf")


tiles = [("16-bit RAW (reference)", x16), ("8-bit read (earlier pipeline)", x8),
         (f"{b_q}-bit uniform", xu4), (f"{b_q}-bit after μ-law (μ = {mu_q:g})", xm4)]
rows = [f"# LOD frame {fid} (first id of the fold-0 training list; chosen by that rule, not by look). Display for every tile: "
        f"clip(x / p99.5) ** (1/2.2), p99.5 = {ref:.5f}",
        "# distinct values = number of distinct pixel values in the frame; PSNR on pixels below the frame median, peak = median"]
H, W = 160, 240                                       # crop rule fixed in advance: the H x W window with the lowest mean
lum = x16.mean(axis=2)
ii = cv2.integral(lum)
sums = ii[H:, W:] - ii[:-H, W:] - ii[H:, :-W] + ii[:-H, :-W]
r0, c0 = np.unravel_index(np.argmin(sums[::8, ::8]), sums[::8, ::8].shape); r0, c0 = r0 * 8, c0 * 8
rows.append(f"# second row: absolute error against the 16-bit frame in the {H}x{W} window with the lowest mean (rows {r0}-{r0 + H}, cols {c0}-{c0 + W}); one colour scale, 0 to the 99th percentile of the errors")
fig, axs = plt.subplots(2, 4, figsize=(6.6, 2.75), gridspec_kw=dict(wspace=0.04, hspace=0.42))
err = [np.abs(z - x16)[r0:r0 + H, c0:c0 + W].mean(axis=2) for _, z in tiles]
vmax = float(np.percentile(np.concatenate([e.ravel() for e in err[1:]]), 99))
blues = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
for col, e in enumerate(err):
    b = axs[1, col]
    im = b.imshow(e, cmap=blues, vmin=0, vmax=vmax, interpolation="nearest")
    b.set_xticks([]); b.set_yticks([]); b.grid(False)
    for sp in b.spines.values():
        sp.set_edgecolor(AXIS)
    b.set_title(f"mean |error| {e.mean():.4f}" if col else "error = 0 (reference)", fontsize=6, color=INK2, pad=2)
    rows.append(f"{tiles[col][0]}: mean absolute error in the darkest window {e.mean():.5f} (linear units)")
axs[1, 0].set_ylabel("|error|, darkest\nwindow", fontsize=6.5, color=INK2)
cb = fig.colorbar(im, ax=list(axs[1]), fraction=0.015, pad=0.01)
cb.ax.tick_params(labelsize=5.5, colors=INK2); cb.outline.set_edgecolor(AXIS)
cb.set_label("|x - x16| (linear)", fontsize=6, color=INK2)
ax = axs[0]
for a, (t, z) in zip(ax, tiles):
    a.imshow(disp(z)[..., ::-1], interpolation="nearest")
    a.add_patch(matplotlib.patches.Rectangle((c0, r0), W, H, fill=False, edgecolor="white", lw=0.8))
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    nd = int(np.unique(z).size)
    p = psnr_dark(z) if z is not x16 else float("inf")
    a.set_title(t, fontsize=6.5, color=INK)
    a.text(0.5, -0.05, f"{nd} values" + ("" if z is x16 else f"\ndark-pixel PSNR {p:.1f} dB"), transform=a.transAxes,
           ha="center", va="top", fontsize=6, color=INK2)
    rows.append(f"{t}: distinct values {nd}" + ("" if z is x16 else f", dark-pixel PSNR {p:.2f} dB"))
save(fig, "fig_quantisation")
evidence("quant_illustration.txt", rows)

# ---------------------------------------------------------------- Figure: front-end size
names = ["μZone-S (core)", "μZone (full)", "RAW-Adapter", "Dr. RAW (tunable)"]
vals = [7, 14841, 574581, 11.36e6]
src = ["counted", "counted", "counted", "as reported"]
fig, a = plt.subplots(figsize=(3.3, 1.45))
ys = np.arange(len(names))[::-1]
for y, v, s in zip(ys, vals, src):
    a.barh(y, v, height=0.55, color=C[0] if s == "counted" else "#b5b5b5", edgecolor="white",
           hatch="" if s == "counted" else "//")
    a.text(v * 1.3, y, (f"{v:,.0f}" if v < 1e6 else f"{v / 1e6:.2f} M") + ("" if s == "counted" else "  (as reported)"),
           va="center", fontsize=6.5, color=INK2)
a.set_yticks(ys, names)
a.set_xscale("log")
a.set_xlim(1, 1e9)
a.set_xlabel("trainable front-end parameters (log scale)")
a.grid(axis="y", visible=False)
save(fig, "fig_size")
print("figures:", sorted(f for f in os.listdir(FIG) if f.endswith(".pdf")))
print(open(os.path.join(EVID, "quant_levels.txt")).read())
print(open(os.path.join(EVID, "quant_illustration.txt")).read())
print(open(os.path.join(EVID, "lod_intensity_stats.txt")).read())
