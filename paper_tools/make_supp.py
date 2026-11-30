"""Supplementary figures and tables from the trained main runs (runs_main, LOD test split). Nothing here is drawn by hand.

    cd mmdetection_github && python ../paper_tools/make_supp.py [--seed 0]

  fig_qualitative.pdf   six LOD test frames, chosen by a rule fixed before looking (evenly spaced through the sorted test list):
                        input with ground truth, then the detections (score >= 0.3) of every front end, same seed
  fig_frontend_out.pdf  what the backbone receives: the input, muZone-S and muZone outputs, RAW-Adapter's input-stage output
  fig_curves.pdf        test mAP after every epoch, mean over the finished seeds, one line per front end
  evidence/learned_params_main.txt   mu, zone gains, beta, lambda of every finished muZone-S run (read from the checkpoint)
  evidence/per_class_main.txt        per-class AP at the last epoch of every finished run (from the logs)
"""
import argparse, json, glob, math, os, re, sys, time
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs_main")
ROOT = os.path.join(HERE, "..", "..")
FIG = os.path.join(ROOT, "paper_hyper_isp", "revision", "figures")
EVID = os.path.join(ROOT, "paper_hyper_isp", "evidence")
LOD = os.path.join(HERE, "..", "data", "LOD_BMVC2021")
CLASSES = ("bicycle", "car", "motorbike", "chair", "diningtable", "bottle", "tvmonitor", "bus")
METHODS = [("direct", "No front end"), ("raw_adapter", "RAW-Adapter"), ("muzone_s", "μZone-S"), ("muzone", "μZone")]
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})
STAMP = time.strftime("%F %T")


def run_dir(m, seed):
    d = os.path.join(RUNS, f"{m}_16bit_test_s{seed}_e12d")
    return d if os.path.exists(os.path.join(d, "DONE")) else None


def evidence(name, lines):
    open(os.path.join(EVID, name), "w").write(f"# produced by paper_tools/make_supp.py at {STAMP}\n" + "".join(l + "\n" for l in lines))


def disp(x16, ref):
    return np.clip(x16 / ref, 0, 1) ** (1 / 2.2)


def gt_boxes(i):
    root = ET.parse(os.path.join(LOD, "RAW-dark-Annotations", f"{i}.xml")).getroot()
    out = []
    for o in root.findall("object"):
        b = o.find("bndbox")
        out.append((o.find("name").text, *[float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=6)
    g = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)

    # ------------------------------------------------ learned parameters of every finished muZone-S run
    ini = json.load(open(os.path.join(os.path.dirname(RUNS), "runs_tune", "chosen_init.json")))
    START = (f"mu {math.exp(ini['init_rho']):.3f}, gains " + " ".join(f"{v:g}" for v in ini["init_gain"])
             + f", beta {ini['init_beta']:g}, lambda {min(1 / (1 + math.exp(-ini['init_eta'])), 0.8):.3f}")
    rows = ["# muZone-S (core, 7 parameters) after the last epoch; mu = exp(rho), gains clipped to [0.5, 3], beta to [0.8, 2],",
            "# lambda = min(sigmoid(eta), 0.8). Starting values (runs_tune/chosen_init.json, used by every run): " + START,
            "seed  mu      gain_1  gain_2  gain_3  gain_4  beta   lambda"]
    for d in sorted(glob.glob(os.path.join(RUNS, "muzone_s_16bit_test_s*_e12d"))):
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        sd = torch.load(os.path.join(d, "epoch_12.pth"), map_location="cpu", weights_only=False)["state_dict"]
        mu = math.exp(sd["backbone.muzone.rho"].item())
        gains = sd["backbone.muzone.gain"].clamp(0.5, 3.0).tolist()
        beta = sd["backbone.muzone.beta"].clamp(0.8, 2.0).item()
        lam = min(torch.sigmoid(sd["backbone.muzone.eta"]).item(), 0.8)
        seed = re.search(r"_s(\d+)_e12d", d).group(1)
        rows.append(f"{seed:4s}  {mu:6.3f}  " + "  ".join(f"{v:6.3f}" for v in gains) + f"  {beta:5.3f}  {lam:6.3f}")
    evidence("learned_params_main.txt", rows)

    # ------------------------------------------------ per-class AP at the last epoch, and per-epoch curves, from the logs
    pc, curves = ["# per-class AP (VOC, IoU 0.5) at the last epoch; columns: " + " ".join(CLASSES) + " mAP"], {}
    for m, _ in METHODS:
        for d in sorted(glob.glob(os.path.join(RUNS, f"{m}_16bit_test_s*_e12d"))):
            if not os.path.exists(os.path.join(d, "DONE")):
                continue
            log = open(sorted(glob.glob(os.path.join(d, "2*", "2*.log")))[-1]).read()
            curves.setdefault(m, []).append([float(v) for v in re.findall(r"Epoch\(val\) \[\d+\].*?pascal_voc/mAP: ([0-9.]+)", log)])
            last = log.rsplit("Epoch(val) [11]", 1)[-1]                          # the table printed for the last (6th) epoch
            ap_cls = {c: float(v) for c, v in re.findall(r"\|\s*(\w+)\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*[0-9.]+\s*\|\s*([0-9.]+)\s*\|", last)}
            pc.append(f"{os.path.basename(d):30s} " + " ".join(f"{100 * ap_cls.get(c, float('nan')):5.1f}" for c in CLASSES)
                      + f"  {100 * curves[m][-1][-1]:5.1f}")
    evidence("per_class_main.txt", pc)
    fig, a = plt.subplots(figsize=(3.4, 2.1))
    for k, (m, name) in enumerate(METHODS):
        if m not in curves:
            continue
        arr = np.array([c for c in curves[m] if len(c) == 12]) * 100
        ep = np.arange(1, 13)
        a.plot(ep, arr.mean(0), color=C[k], lw=1.5, ls=("-", "--", "-", "-.")[k], marker="os^D"[k], ms=3.5,
               label=f"{name} (n={len(arr)})")
        if len(arr) > 1:
            a.fill_between(ep, arr.min(0), arr.max(0), color=C[k], alpha=0.12, lw=0)
    a.set(xlabel="epoch", ylabel="LOD test mAP (%)", xticks=range(1, 13))
    a.grid(color=GRID, lw=0.5); a.legend(fontsize=6, frameon=False, loc="lower right")
    fig.savefig(os.path.join(FIG, "fig_curves.pdf")); fig.savefig(os.path.join(FIG, "fig_curves.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------ qualitative: models of one seed on rule-chosen test frames
    from mmdet.apis import init_detector, inference_detector
    from mmdet.utils import register_all_modules
    register_all_modules()
    ids = sorted((l.strip() for l in open(os.path.join(LOD, "trainval", "val.txt")) if l.strip()), key=int)
    pick = [ids[int(round(i))] for i in np.linspace(0, len(ids) - 1, g.frames)]
    models, captured = {}, {}
    for m, _ in METHODS:
        d = run_dir(m, g.seed)
        if not d:
            continue
        mod = init_detector(os.path.join(d, "config.py"), os.path.join(d, "epoch_12.pth"), device="cuda:0")
        if m in ("muzone_s", "muzone"):
            mod.backbone.muzone.register_forward_hook(lambda _m, _i, o, k=m: captured.__setitem__(k, o[0][0].detach().cpu()))
        if m == "raw_adapter":
            mod.backbone.pre_encoder.register_forward_hook(lambda _m, _i, o, k=m: captured.__setitem__(k, o[-1][0].detach().cpu()))
        models[m] = mod
    have = [(m, n) for m, n in METHODS if m in models]
    if not have:                                     # nothing finished on this schedule yet: keep the existing figures
        print("no finished runs for the qualitative figure; existing figures kept"); return
    fig, axs = plt.subplots(len(pick), 1 + len(have), figsize=(1.75 * (1 + len(have)), 1.22 * len(pick)),
                            gridspec_kw=dict(wspace=0.02, hspace=0.04))
    outs = {}
    for r, fid in enumerate(pick):
        path = os.path.join(LOD, "RAW_dark", f"{fid}.png")
        x16 = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.0
        ref = float(np.percentile(x16, 99.5))
        im = disp(x16, ref)[..., ::-1]
        panels = [("Input + ground truth", [(c, x0, y0, x1, y1, None) for c, x0, y0, x1, y1 in gt_boxes(fid)])]
        for m, name in have:
            det = inference_detector(models[m], path)
            res = det.pred_instances
            h_img, w_img = det.metainfo["img_shape"][:2]
            keep = res.scores >= 0.3
            boxes = [(CLASSES[int(l)], *b.tolist(), float(s)) for b, l, s in
                     zip(res.bboxes[keep].cpu(), res.labels[keep].cpu(), res.scores[keep].cpu())]
            panels.append((name, boxes))
            if m in captured:
                outs.setdefault(fid, {})[m] = captured[m].numpy().transpose(1, 2, 0)[:h_img, :w_img]   # crop padding
        for c, (title, boxes) in enumerate(panels):
            a = axs[r, c]
            a.imshow(im, interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            for cls, x0, y0, x1, y1, sc in boxes:
                gt = sc is None
                strong = gt or sc >= 0.5
                a.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.9 if strong else 0.45,
                                               edgecolor="white" if gt else "#f2a600", ls="--" if gt else "-"))
                if strong:                                             # boxes scoring 0.3-0.5 are drawn thin, without a label
                    a.text(x0 + 3, y0 + 3, cls if gt else f"{cls} {sc:.2f}", fontsize=4.6, color=INK, va="top",
                           bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85))
            if r == 0:
                a.set_title(title, fontsize=6.5, color=INK, pad=3)
            if c == 0:
                a.set_ylabel(f"frame {fid}", fontsize=5.5, color=INK2)
    fig.savefig(os.path.join(FIG, "fig_qualitative.pdf"), dpi=300); fig.savefig(os.path.join(FIG, "fig_qualitative.png"), dpi=200)
    plt.close(fig)

    # ------------------------------------------------ what the backbone receives (first three chosen frames)
    show = [f for f in pick if f in outs][:3]
    cols = [("Input (display)", None)] + [(n, m) for m, n in have if m in ("muzone_s", "muzone", "raw_adapter")]
    if show:
        fig, axs = plt.subplots(len(show), len(cols), figsize=(1.6 * len(cols), 1.1 * len(show)), squeeze=False,
                                gridspec_kw=dict(wspace=0.02, hspace=0.04))
        for r, fid in enumerate(show):
            x16 = cv2.imread(os.path.join(LOD, "RAW_dark", f"{fid}.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.0
            for c, (title, m) in enumerate(cols):
                a = axs[r, c]
                if m is None:
                    img = disp(x16, float(np.percentile(x16, 99.5)))[..., ::-1]
                else:
                    o = outs[fid][m]
                    if m == "raw_adapter":                             # its output is not bounded: min-max for display only
                        o = (o - o.min()) / (o.max() - o.min() + 1e-8)
                    img = np.clip(o, 0, 1)                             # model works in RGB (bgr_to_rgb in preprocessing)
                a.imshow(img, interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
                if r == 0:
                    a.set_title(title + (" (min-max)" if m == "raw_adapter" else ""), fontsize=6.5, color=INK, pad=3)
        fig.savefig(os.path.join(FIG, "fig_frontend_out.pdf"), dpi=300); fig.savefig(os.path.join(FIG, "fig_frontend_out.png"), dpi=200)
        plt.close(fig)
    evidence("qualitative_frames.txt", [f"# seed {g.seed}, last-epoch checkpoints; frames = {g.frames} ids evenly spaced through the sorted "
                                        f"LOD test list (rule fixed before looking)", "frames: " + " ".join(pick),
                                        "models: " + " ".join(m for m, _ in have), "score threshold: 0.3"])
    print("models:", [m for m, _ in have], "| frames:", pick)


if __name__ == "__main__":
    main()
