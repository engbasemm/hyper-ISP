"""Diagnostic (author, 2 Dec 2026; explanatory, not a declared test): why do the side-path models (muZone-D, D2, direct_d) miss
buses, and does colour matter? LOD fold-0 VALIDATION only (never the test set), epoch-12 frozen pilots (seed 0).

Step 1 (GPU): for RAW-Adapter, muZone-D and direct_d, save the image each front end hands the frozen ResNet (detector resolution,
2x downsampled, float16) -> diag/dumps/frontend_<label>.npy. Detections come from size_ap.py's dumps (diag/dumps/*.pkl).
Step 2 (CPU):
  a) per ground-truth object, the best score of a same-class detection with IoU >= 0.5 (0 if none), per method;
  b) object chroma (mean over the box of std_c(I) / mean_c(I) on the linear 16-bit frame) and AP by chroma tercile;
  c) per class: chroma of the linear input vs of each front-end output (colour kept or lost);
  d) a panel of the buses RAW-Adapter finds and muZone-D misses: linear (display gamma), RAW-Adapter's image, muZone-D's image.
Writes paper_hyper_isp/evidence/bus_colour_2026-12-02.txt and paper_tools/diag/bus_panel.png.
    cd mmdetection_github; python ../paper_tools/diag/bus_colour.py [--skip-gpu]"""
import argparse, os, pickle, sys, time
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.dirname(HERE)
PRE = os.path.join(TOOLS, "runs_preeval"); DUMP = os.path.join(HERE, "dumps")
EVID = os.path.join(TOOLS, "..", "..", "paper_hyper_isp", "evidence", "bus_colour_2026-12-02.txt")
RUNS = [("RAW-Adapter", "raw_adapter_frz_16bit_f0_s0_e12d"), ("muZone-D", "muzone_d_frz_16bit_f0_s0_e12d"),
        ("direct_d", "direct_d_frz_16bit_f0_s0_e12d")]
CLASSES = ["bicycle", "car", "motorbike", "chair", "diningtable", "bottle", "tvmonitor", "bus"]
IDS = open(os.path.join(TOOLS, "splits", "lod_f0_val.txt")).read().split()
RAW = lambda i: cv2.cvtColor(cv2.imread(os.path.join(TOOLS, "..", "data", "LOD_BMVC2021", "RAW_dark", f"{i}.png"), -1),
                             cv2.COLOR_BGR2RGB).astype(np.float32) / 65535


def save_frontends():
    from mmengine.config import Config
    from mmengine.runner import Runner
    for lab, run in RUNS:
        cfg = Config.fromfile(os.path.join(PRE, run, "config.py"))
        cfg.work_dir = os.path.join(DUMP, "work"); cfg.load_from = None
        cfg.default_hooks.pop("visualization", None); cfg.log_level = "WARNING"
        r = Runner.from_cfg(cfg)
        sd = torch.load(os.path.join(PRE, run, "epoch_12.pth"), map_location="cpu", weights_only=False)["state_dict"]
        r.model.load_state_dict(sd, strict=True)
        bb = r.model.backbone; st = {}; outs = []
        bb.register_forward_pre_hook(lambda _, inp: st.__setitem__("x", inp[0].detach()))
        if hasattr(bb, "pre_encoder"): bb.pre_encoder.register_forward_hook(lambda _, __, o: st.__setitem__("o", o[-1].detach()))
        elif lab != "direct_d": bb.muzone.register_forward_hook(lambda _, __, o: st.__setitem__("o", o[0].detach()))
        def done(_, __, ___):
            o = st.pop("o", None); x = st.pop("x")
            o = torch.clamp(x, 0, 1) if o is None else o
            for k in range(o.shape[0]):
                outs.append(torch.nn.functional.avg_pool2d(o[k:k + 1, :, :400, :600].float(), 2)[0].permute(1, 2, 0).cpu().half().numpy())
        bb.register_forward_hook(done)
        r.test()
        np.save(os.path.join(DUMP, f"frontend_{lab}.npy"), np.stack(outs))
        print(lab, "front-end images", len(outs), flush=True)


def iou(b, B):
    x0 = np.maximum(b[0], B[:, 0]); y0 = np.maximum(b[1], B[:, 1]); x1 = np.minimum(b[2], B[:, 2]); y1 = np.minimum(b[3], B[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def chroma(im, b):
    x0, y0, x1, y1 = [int(v) for v in b]; p = im[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)].reshape(-1, 3)
    m = p.mean(1); k = m > 1e-4
    return float((p[k].std(1) / m[k]).mean()) if k.any() else 0.0


def analyse():
    from mmdet.evaluation.functional import eval_map
    D = {lab: pickle.load(open(os.path.join(DUMP, run + ".pkl"), "rb")) for lab, run in RUNS}
    anns = [a for a, _ in D["RAW-Adapter"]]
    # a) best matched score per GT
    best = {}
    for lab, d in D.items():
        s = []
        for (a, dets) in d:
            for b, c in zip(a["bboxes"], a["labels"]):
                dd = dets[c]; s.append(float(dd[iou(b, dd[:, :4]) >= 0.5, 4].max()) if len(dd) and (iou(b, dd[:, :4]) >= 0.5).any() else 0.0)
        best[lab] = np.array(s)
    labs = np.concatenate([a["labels"] for a in anns]); img = np.concatenate([[i] * len(a["labels"]) for i, a in enumerate(anns)])
    boxes = np.concatenate([a["bboxes"] for a in anns])
    # b) chroma of every GT on the linear frame; c) chroma on each front-end output
    fe = {lab: np.load(os.path.join(DUMP, f"frontend_{lab}.npy")) for lab, _ in RUNS}
    ch_lin, ch_fe = [], {lab: [] for lab in fe}
    cache = {}
    for g in range(len(labs)):
        i = img[g]
        if i not in cache: cache = {i: RAW(IDS[i])}
        ch_lin.append(chroma(cache[i], boxes[g]))
        for lab in fe:
            ch_fe[lab].append(chroma(fe[lab][i].astype(np.float32), boxes[g] / 4))    # native -> detector (/2) -> stored (/2)
    ch_lin = np.array(ch_lin); ch_fe = {k: np.array(v) for k, v in ch_fe.items()}
    out = [f"# produced by paper_tools/diag/bus_colour.py at {time.strftime('%F %T')}; LOD fold-0 VALIDATION ({len(anns)} images, "
           f"{len(labs)} objects), frozen pilots, seed 0, epoch 12. Diagnostic only (never the test set).", "",
           "## per class: objects | recall@score>=0.3 (RA / D / direct_d) | mean best score | chroma linear -> RA / D / direct_d output"]
    for c, n in enumerate(CLASSES):
        k = labs == c
        out.append(f"{n:12s}{k.sum():5d} | " + " / ".join(f"{(best[l][k] >= 0.3).mean():.2f}" for l in best) + " | " +
                   " / ".join(f"{best[l][k].mean():.2f}" for l in best) + f" | {ch_lin[k].mean():.3f} -> " +
                   " / ".join(f"{ch_fe[l][k].mean():.3f}" for l in ch_fe))
    t1, t2 = np.percentile(ch_lin, [100 / 3, 200 / 3]); bins = [(0, t1), (t1, t2), (t2, 1e9)]
    out += ["", f"## mAP by object chroma on the linear frame (terciles: grey < {t1:.3f} <= mid < {t2:.3f} <= colourful)",
            f"{'':14s}{'grey':>8s}{'mid':>8s}{'colourful':>10s}"]
    per_img = np.split(ch_lin, np.cumsum([len(a["labels"]) for a in anns])[:-1])
    for lab, d in D.items():
        row = []
        for lo, hi in bins:
            A = []
            for (a, _), cc in zip(d, per_img):
                k = (cc >= lo) & (cc < hi)
                A.append(dict(bboxes=a["bboxes"][k], labels=a["labels"][k],
                              bboxes_ignore=np.concatenate([a["bboxes_ignore"].reshape(-1, 4), a["bboxes"][~k]]),
                              labels_ignore=np.concatenate([a["labels_ignore"], a["labels"][~k]])))
            m, _ = eval_map([x for _, x in d], A, iou_thr=0.5, eval_mode="11points", logger="silent", nproc=1); row.append(100 * m)
        out.append(f"{lab:14s}" + "".join(f"{x:8.1f}" for x in row[:2]) + f"{row[2]:10.1f}")
    # bus: who finds what
    kb = labs == 7; ra, dz = best["RAW-Adapter"][kb] >= 0.3, best["muZone-D"][kb] >= 0.3
    out += ["", f"## buses ({kb.sum()}): both find {np.sum(ra & dz)}, only RAW-Adapter {np.sum(ra & ~dz)}, only muZone-D {np.sum(~ra & dz)}, "
            f"neither {np.sum(~ra & ~dz)}",
            "# buses only RAW-Adapter finds: image id, box size (px, native), linear mean, chroma, RA score, D score, direct_d score"]
    gi = np.where(kb)[0][ra & ~dz]
    for g in gi:
        b = boxes[g]; im = RAW(IDS[img[g]]); x0, y0, x1, y1 = [int(v) for v in b]
        out.append(f"  {IDS[img[g]]:>6s} {np.sqrt((b[2] - b[0]) * (b[3] - b[1])):6.0f} {im[y0:y1, x0:x1].mean():.4f} {ch_lin[g]:.3f} "
                   f"{best['RAW-Adapter'][g]:.2f} {best['muZone-D'][g]:.2f} {best['direct_d'][g]:.2f}")
    # d) panel
    tiles = []
    for g in gi[:12]:
        i = img[g]; b = boxes[g]; x0, y0, x1, y1 = [int(v) for v in b]; pad = int(0.15 * max(x1 - x0, y1 - y0))
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(1200, x1 + pad), min(800, y1 + pad)
        lin = RAW(IDS[i]); lin = np.clip(lin / max(np.percentile(lin, 99.5), 1e-4), 0, 1) ** (1 / 2.2)
        row = [lin[Y0:Y1, X0:X1]] + [np.clip(cv2.resize(fe[l][i].astype(np.float32), (1200, 800)), 0, 1)[Y0:Y1, X0:X1] for l in ("RAW-Adapter", "muZone-D")]
        row = [cv2.resize(t, (200, int(200 * (Y1 - Y0) / max(1, X1 - X0))) if (Y1 - Y0) < (X1 - X0) else (int(200 * (X1 - X0) / max(1, Y1 - Y0)), 200)) for t in row]
        row = [cv2.copyMakeBorder(t, 0, 200 - t.shape[0], 0, 200 - t.shape[1] + 4, cv2.BORDER_CONSTANT, value=(1, 1, 1)) for t in row]
        tiles.append(np.concatenate(row, 1))
    if tiles:
        pan = np.concatenate([cv2.copyMakeBorder(t, 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=(1, 1, 1)) for t in tiles], 0)
        cv2.imwrite(os.path.join(HERE, "bus_panel.png"), cv2.cvtColor((pan * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        out.append("# panel: diag/bus_panel.png (columns: linear with display gamma | RAW-Adapter's image | muZone-D's image)")
    txt = "\n".join(out) + "\n"; print(txt); open(EVID, "w").write(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-gpu", action="store_true"); g = ap.parse_args()
    if not g.skip_gpu:
        save_frontends()
    analyse()
