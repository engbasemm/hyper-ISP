"""Convergence curves (author's TODO in §7.5 'Efficiency'): test mAP after every epoch of the finished fixed-protocol runs, 16-bit
LOD, RetinaNet-R50, fine-tuned and frozen backbone. Read from the training logs; every seed that has a DONE file and all 12 epochs.
Descriptive only: the reported number of each run is still its LAST epoch (collect.py); nothing here selects an epoch.

    python paper_tools/convergence.py
Outputs: paper_hyper_isp/revision/figures/fig_convergence.{pdf,png}, paper_hyper_isp/evidence/convergence.txt
"""
import glob, os, re, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs_main")
FIG = os.path.join(HERE, "..", "..", "paper_hyper_isp", "revision", "figures")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence", "convergence.txt")
VAL = re.compile(r"Epoch\(val\) \[(\d+)\].*?pascal_voc/mAP: ([0-9.]+)")
METHODS = [("direct", "No front end"), ("raw_adapter", "RAW-Adapter"), ("muzone_s", r"$\mu$Zone-S"), ("muzone", r"$\mu$Zone")]
PANELS = [("", "Fine-tuned backbone"), ("_frz", "Frozen backbone")]
E = 12
# reference palette (as make_figures.py), fixed order; identity also carried by line style and marker
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LS = ["-", "--", "-.", ":"]
MK = ["o", "s", "^", "D"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def curve(run):
    if not os.path.exists(os.path.join(run, "DONE")):
        return None
    logs = sorted(glob.glob(os.path.join(run, "2*", "2*.log")))
    if not logs:
        return None
    v = {int(e): 100 * float(m) for e, m in VAL.findall(open(logs[-1]).read())}
    return [v[e] for e in range(1, E + 1)] if all(e in v for e in range(1, E + 1)) else None


out = [f"# produced by paper_tools/convergence.py at {time.strftime('%F %T')}; test mAP (%) after each epoch, LOD 16-bit, "
       "RetinaNet-R50, protocol recipe a (12 epochs, decay after 8 and 11). Reported results use epoch 12 only.", ""]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=False)
for ax, (tag, title) in zip(axes, PANELS):
    out.append(f"## {title}")
    for i, (m, lab) in enumerate(METHODS):
        runs = sorted(glob.glob(os.path.join(RUNS, f"{m}{tag}_16bit_test_s[0-9]_e12d")))
        cs = [(os.path.basename(r), c) for r in runs if (c := curve(r))]
        if not cs:
            continue
        A = np.array([c for _, c in cs]); mu = A.mean(0); x = np.arange(1, E + 1)
        for n, c in cs:
            out.append(f"{n:40s} " + " ".join(f"{v:5.1f}" for v in c))
        out.append(f"{m + tag + ' mean (' + str(len(cs)) + ' seeds)':40s} " + " ".join(f"{v:5.1f}" for v in mu))
        ax.fill_between(x, A.min(0), A.max(0), color=C[i], alpha=0.12, lw=0)
        ax.plot(x, mu, color=C[i], ls=LS[i], lw=1.4, marker=MK[i], ms=3, label=lab)
    out.append("")
    for e in (8, 11):
        ax.axvline(e + 0.5, color=AXIS, lw=0.6, ls=(0, (2, 2)))
    ax.set_title(title, fontsize=8, color=INK); ax.set_xlabel("epoch"); ax.set_xticks(range(1, E + 1, 1))
    ax.tick_params(labelsize=6.5)
axes[0].set_ylabel("test mAP (%)")
axes[1].legend(fontsize=6, loc="lower right", frameon=False, handlelength=2.6)
fig.tight_layout()
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "fig_convergence.pdf")); fig.savefig(os.path.join(FIG, "fig_convergence.png"), dpi=200)
# Runs started and NOT counted in any result (supplement S8), so that every value S8 quotes is in a released file (v4.2 review, fix 5).
# Not in the figure. Each line: every epoch the log reached, and the log's last write time.
NOT_COUNTED = ["muzone_d_frz_16bit_test_s1_e12d"]       # family H seed 1: lost in the power cut of 2 Dec 08:26 (no checkpoint)
out.append("## Not counted (unfinished; listed for supplement S8 only)")
for n in NOT_COUNTED:
    logs = sorted(glob.glob(os.path.join(RUNS, n, "2*", "2*.log")))
    if not logs:
        continue
    v = {int(e): 100 * float(m) for e, m in VAL.findall(open(logs[-1]).read())}
    last = time.strftime("%F %T", time.localtime(os.path.getmtime(logs[-1])))
    out.append(f"{n:40s} " + " ".join(f"{v[e]:5.1f}" if e in v else "    -" for e in range(1, E + 1))
               + f"   (epochs 1-{max(v) if v else 0} logged; log last written {last})")
out.append("")
open(EVID, "w").write("\n".join(out) + "\n"); print("\n".join(out))
