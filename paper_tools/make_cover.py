"""Cover figure (Fig. 1): one real LOD test frame through the sensor-side coding and the 4-bit muZone-S model, above the accuracy
of every front end against its trainable parameters. Everything is computed here from the data, the code and the logs:
  frame    the darkest (lowest median 16-bit value) of the 6 frames make_supp.py chose by rule (evidence/qualitative_frames.txt);
           rule fixed by the author on 1 Dec 2026 before the figure was made
  panels   (1) the 16-bit RAW shown linearly, as captured; (2) mu-law with mu = 3.63 (where muZone-S ends); (3) its 4-bit codes, exactly as
           CompandQuantise makes them (16 levels per channel); (4) what the backbone sees (the muZone-S receiver output on those
           codes) and the detections (score >= 0.3, the rule of make_supp.py) of muzone_s_16bit_n4mu3.63_test_s0_e12d, with the
           ground truth dashed. Images are shown as they are (no extra enhancement); BGR files converted to RGB.
  plot     mean +- 95 % CI over 5 seeds (evidence/main_runs.json, 12 epochs) against trainable front-end parameters
           (evidence/param_count.txt, evidence/param_count_muzone.txt). The 4-bit muZone-S point is added only once it has 3 seeds.
CPU inference (2 threads), so it can run next to training. Run from mmdetection_github/:  nice python ../paper_tools/make_cover.py
  -> paper_hyper_isp/revision/figures/fig_cover.{pdf,png}, paper_hyper_isp/evidence/cover.txt
"""
import json, math, os, re, sys, time
import xml.etree.ElementTree as ET
os.environ.setdefault("OMP_NUM_THREADS", "2")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs_main")
ROOT = os.path.join(HERE, "..", "..")
FIG = os.path.join(ROOT, "paper_hyper_isp", "revision", "figures")
EVID = os.path.join(ROOT, "paper_hyper_isp", "evidence")
LOD = os.path.join(HERE, "..", "data", "LOD_BMVC2021")
CLASSES = ("bicycle", "car", "motorbike", "chair", "diningtable", "bottle", "tvmonitor", "bus")
RUN4 = os.path.join(RUNS, "muzone_s_16bit_n4mu3.63_test_s0_e12d")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHOW_4BIT = False   # 4 Dec: the figure keeps the reviewed content (16-bit rows, five seeds, as the caption says); the 4-bit row is in Table 5
COL = {"direct": "#257de0", "raw_adapter": "#f47230", "muzone_s": "#00b894", "muzone": "#f2a600"}       # as make_supp.py
plt.rcParams.update({"font.size": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def read_frames():
    txt = open(os.path.join(EVID, "qualitative_frames.txt")).read()
    return re.search(r"^frames: (.+)$", txt, re.M).group(1).split()


def gt_boxes(i):
    root = ET.parse(os.path.join(LOD, "RAW-dark-Annotations", f"{i}.xml")).getroot()
    return [(o.find("name").text, *[float(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
            for o in root.findall("object")]


def params():
    pc = open(os.path.join(EVID, "param_count.txt")).read()
    ra = int(re.search(r"adapter parts ([\d,]+)", pc).group(1).replace(",", ""))
    pm = open(os.path.join(EVID, "param_count_muzone.txt")).read()
    v1 = int(re.search(r"v1 \(all off\)\s+trainable\s+(\d+)", pm).group(1))
    full = int(re.search(r"\+learned_dn \(full\)\s+trainable\s+(\d+)", pm).group(1))
    return {"direct": 0, "muzone_s": v1, "muzone": full, "raw_adapter": ra}


def results():
    rows = json.load(open(os.path.join(EVID, "main_runs.json")))["rows"]
    pick = lambda name, n_min: next((r for r in rows if r["method"] == name and r["epochs"] == 12 and r["n"] >= n_min), None)
    return {m: pick(f"{m}_16bit", 5) for m in ("direct", "muzone_s", "muzone", "raw_adapter")}, pick("muzone_s_16bit_n4mu3.63", 3)


def main():
    frames = read_frames()
    med = {f: float(np.median(cv2.imread(os.path.join(LOD, "RAW_dark", f"{f}.png"), cv2.IMREAD_UNCHANGED))) for f in frames}
    fid = min(med, key=med.get)
    x = cv2.imread(os.path.join(LOD, "RAW_dark", f"{fid}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64) / 65535.0
    cfg = os.path.join(RUN4, "config.py")
    from mmengine.config import Config
    q = next(t for t in Config.fromfile(cfg).test_pipeline if t["type"] == "CompandQuantise")
    mu, bits = float(q["mu"]), int(q["bits"])
    y = np.log1p(mu * x) / math.log1p(mu)                                        # CompandQuantise, before rounding
    codes = np.round(y * (2 ** bits - 1)) / (2 ** bits - 1)                     # the b-bit codes (as CompandQuantise)
    n_levels = [len(np.unique(codes[..., c])) for c in range(3)]

    from mmdet.apis import init_detector, inference_detector
    model = init_detector(cfg, os.path.join(RUN4, "epoch_12.pth"), device="cpu")
    res = inference_detector(model, os.path.join(LOD, "RAW_dark", f"{fid}.png")).pred_instances
    keep = res.scores >= 0.3
    dets = [(CLASSES[int(l)], *b.tolist(), float(s)) for b, l, s in zip(res.bboxes[keep], res.labels[keep], res.scores[keep])]
    h, w = x.shape[:2]
    small = cv2.resize(codes.astype(np.float32), (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)   # as mmdet Resize (x0.5)
    with torch.no_grad():
        seen = model.backbone.muzone(torch.from_numpy(small).permute(2, 0, 1)[None].float())[0][0].permute(1, 2, 0).numpy()
    gts = gt_boxes(fid)

    fig = plt.figure(figsize=(3.35, 3.9))                                       # one column of a two-column page
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.32, wspace=0.05, left=0.02, right=0.98, top=0.97, bottom=0.1)
    n_recv = sum(p.numel() for p in model.backbone.muzone.parameters() if p.requires_grad) - 1     # minus rho: mu-law off here
    panels = [(x, "① 16-bit RAW (linear)"), (y, f"② μ-law, μ = {mu:.3g}"),
              (codes, f"③ {bits}-bit sensor codes"), (seen, f"④ receiver ({n_recv} params) + detector")]
    for k, (img, title) in enumerate(panels):
        a = fig.add_subplot(gs[k // 2, k % 2])
        a.imshow(np.clip(img, 0, 1), interpolation="bilinear" if k != 2 else "nearest")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(title, fontsize=6.3, color=INK, pad=2, loc="left")
        if k == 3:
            sc = seen.shape[1] / w
            for name, x0, y0, x1, y1 in gts:
                a.add_patch(plt.Rectangle((x0 * sc, y0 * sc), (x1 - x0) * sc, (y1 - y0) * sc, fill=False, ec="white", lw=0.7, ls="--"))
            placed = []
            for name, x0, y0, x1, y1, s in sorted(dets, key=lambda d: -d[5]):
                a.add_patch(plt.Rectangle((x0 * sc, y0 * sc), (x1 - x0) * sc, (y1 - y0) * sc, fill=False, ec="#f2a600", lw=1.0))
                ty = min(y1 * sc, seen.shape[0]) - 8                            # label inside the box bottom; shift up if taken
                while any(abs(ty - py) < 14 and abs(x0 * sc - px) < 70 for px, py in placed):
                    ty -= 14
                placed.append((x0 * sc, ty))
                a.text(x0 * sc + 2, ty, f"{name} {s:.2f}", fontsize=4.3, color=INK, va="bottom",
                       bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))

    P = params(); R, r4 = results()
    a = fig.add_subplot(gs[2, :])
    xpos = lambda n: 0.3 if n == 0 else n                                       # 0 parameters drawn at the left edge
    names = {"direct": "No front end", "muzone_s": "μZone-S", "muzone": "μZone", "raw_adapter": "RAW-Adapter"}
    for m, r in R.items():
        if r is None:
            continue
        a.errorbar(xpos(P[m]), r["mean"], yerr=r["ci95"], fmt="o", ms=4, color=COL[m], ecolor=COL[m], elinewidth=1, capsize=2)
        a.annotate(f"{names[m]}\n{P[m]:,} params", (xpos(P[m]), r["mean"] + r["ci95"]), textcoords="offset points",
                   xytext=(0, 3), ha="center", fontsize=5.5, color=INK)
    if r4 is not None and SHOW_4BIT:                                            # only with 3 seeds and when switched on
        a.errorbar(xpos(P["muzone_s"]) * 1.6, r4["mean"], yerr=r4["ci95"], fmt="o", mfc="white", ms=4, color=COL["muzone_s"],
                   elinewidth=1, capsize=2)
        a.annotate(f"μZone-S, {bits}-bit sensor", (xpos(P["muzone_s"]) * 1.6, r4["mean"] - r4["ci95"]), textcoords="offset points",
                   xytext=(0, -9), ha="center", fontsize=5.5, color=INK)
    a.set_xscale("log"); a.set_xlim(0.08, 4e6)                                   # room for the "No front end" label
    a.set_xticks([0.3, 1e1, 1e3, 1e5]); a.set_xticklabels(["0", "10", "10³", "10⁵"])
    lo = min(r["mean"] - r["ci95"] for r in R.values() if r) - 4.0; hi = max(r["mean"] + r["ci95"] for r in R.values() if r) + 3.5   # lo: points lifted off the x axis
    a.set_ylim(lo, hi)
    a.set_xlabel("trainable front-end parameters (log)"); a.set_ylabel("LOD mAP@0.5 (5 seeds)")
    a.grid(color=GRID, lw=0.5, axis="y")
    for sp in ("bottom", "left"):                                              # axes drawn dark enough to print
        a.spines[sp].set_color(INK2); a.spines[sp].set_linewidth(0.8)
    a.tick_params(axis="both", colors=INK2, width=0.8, length=3)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_cover.pdf"), dpi=300); fig.savefig(os.path.join(FIG, "fig_cover.png"), dpi=220)

    L = [f"# produced by paper_tools/make_cover.py at {time.strftime('%F %T')}",
         "# frame rule (author, 1 Dec 2026): the darkest (lowest median 16-bit value) of the frames in evidence/qualitative_frames.txt",
         "median 16-bit value per frame: " + "  ".join(f"{f}:{med[f]:.0f}" for f in frames), f"chosen frame: {fid}",
         f"model: {os.path.basename(RUN4)} (epoch 12); sensor mu {mu:g}, {bits} bits; distinct codes per channel {n_levels}",
         f"receiver trainable parameters (mu-law off): {n_recv}", f"detections (score >= 0.3): " + "; ".join(f"{n} {s:.2f}" for n, *_, s in dets), f"ground truth: " + "; ".join(g[0] for g in gts),
         "plot: " + "; ".join(f"{names[m]} {P[m]} params {R[m]['mean']:.2f} +- {R[m]['ci95']:.2f} (n={R[m]['n']})" for m in R if R[m]),
         "4-bit point: " + ("not drawn (SHOW_4BIT off: the figure shows the 16-bit five-seed rows; the 4-bit row is in Table 5)"
                            if not SHOW_4BIT else (f"{r4['mean']:.2f} +- {r4['ci95']:.2f} (n={r4['n']})" if r4 else "not drawn (fewer than 3 seeds)"))]
    open(os.path.join(EVID, "cover.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
