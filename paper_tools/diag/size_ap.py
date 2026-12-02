"""Diagnostic (author, 2 Dec 2026; explanatory, not a declared test): AP by object size on the LOD fold-0 VALIDATION images
(never the test set), epoch-12 frozen pilot checkpoints (seed 0). Why muZone-D misses buses (large objects?).
Step 1 (GPU, inference): dump (annotations, detections) per run -> paper_tools/diag/dumps/<run>.pkl
Step 2 (CPU): size bins = terciles of sqrt(box area) over all validation objects (original resolution); eval_map with
scale_ranges, VOC 11-point, IoU 0.5; per size and per class x size. Writes paper_hyper_isp/evidence/size_ap_2026-12-02.txt.
    cd mmdetection_github; python ../paper_tools/diag/size_ap.py [--limit N] [--device cpu] [--analyse-only]"""
import argparse, os, pickle, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.dirname(HERE)
PRE = os.path.join(TOOLS, "runs_preeval"); DUMP = os.path.join(HERE, "dumps")
EVID = os.path.join(TOOLS, "..", "..", "paper_hyper_isp", "evidence", "size_ap_2026-12-02.txt")
RUNS = [("RAW-Adapter", "raw_adapter_frz_16bit_f0_s0_e12d"), ("muZone-D", "muzone_d_frz_16bit_f0_s0_e12d"),
        ("muZone-D2", "muzone_d2_frz_16bit_f0_s0_e12d"), ("direct_d", "direct_d_frz_16bit_f0_s0_e12d"),
        ("D, no smoothing", "muzone_d_frz_16bit_f0_s0_e12d")]          # inference ablation: lambda = sigmoid(-30) ~ 0
OVERRIDE = {"D, no smoothing": {"backbone.muzone.eta": -30.0}}
EDGE = {}                                                               # label -> {region: [sum G_out, sum G_in, sum O, sum L, n]}
LIN_ROOT = None
CLASSES = ["bicycle", "car", "motorbike", "chair", "diningtable", "bottle", "tvmonitor", "bus"]

def _grad(z):                                                           # mean |gradient| per pixel (forward differences)
    gx = (z[..., :, 1:] - z[..., :, :-1]).abs()[..., :-1, :]; gy = (z[..., 1:, :] - z[..., :-1, :]).abs()[..., :, :-1]
    return gx + gy

def edge_hooks(model, lab):
    """Front-end output image O vs the linear input L (both [0,1]); per image, regions = terciles of L (dark / mid / bright)."""
    bb = model.backbone; st = {}
    def pre(_, inp): st["x"] = inp[0].detach()
    def out_ra(_, __, o): st["o"] = o[-1].detach()
    def out_mz(_, __, o): st["o"] = o[0].detach()
    def done(_, __, ___):
        x, o = st.pop("x", None), st.pop("o", x if "x" in st else None)
        if x is None: return
        if o is None: o = x                                              # direct_d: no front end, O = L
        L = torch.clamp(x, 0, 1).mean(1); O = o.float().mean(1)
        gL, gO = _grad(L), _grad(O); Lc = L[..., :-1, :-1]; Oc = O[..., :-1, :-1]
        acc = EDGE.setdefault(lab, {k: np.zeros(5) for k in ("dark", "mid", "bright")})
        for i in range(L.shape[0]):
            v = Lc[i][Lc[i] > 0]
            if v.numel() < 100: continue
            q1, q2 = torch.quantile(v[::max(1, v.numel() // 100000)], torch.tensor([1 / 3, 2 / 3], device=v.device))
            for k, m in (("dark", (Lc[i] > 0) & (Lc[i] < q1)), ("mid", (Lc[i] >= q1) & (Lc[i] < q2)), ("bright", Lc[i] >= q2)):
                acc[k] += np.array([gO[i][m].sum().item(), gL[i][m].sum().item(), Oc[i][m].sum().item(), Lc[i][m].sum().item(), m.sum().item()])
    bb.register_forward_pre_hook(pre)
    if hasattr(bb, "pre_encoder"): bb.pre_encoder.register_forward_hook(out_ra)
    elif hasattr(bb, "muzone") and getattr(bb.muzone, "training", None) is not None and "direct" not in lab: bb.muzone.register_forward_hook(out_mz)
    bb.register_forward_hook(done)

def dump(run, limit, device, lab=None):
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmdet.registry import METRICS
    from mmdet.evaluation import VOCMetric
    @METRICS.register_module(name="DumpVOC", force=True)
    class DumpVOC(VOCMetric):
        def compute_metrics(self, results):
            pickle.dump(list(results), open(self.out, "wb")); return super().compute_metrics(results)
    cfg = Config.fromfile(os.path.join(PRE, run, "config.py"))
    cfg.work_dir = os.path.join(DUMP, "work"); cfg.load_from = None
    cfg.default_hooks.pop("visualization", None); cfg.log_level = "WARNING"
    cfg.test_evaluator = dict(type="DumpVOC", metric="mAP", eval_mode="11points")
    if limit:
        cfg.test_dataloader.dataset.indices = limit
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    r = Runner.from_cfg(cfg)
    sd = torch.load(os.path.join(PRE, run, "epoch_12.pth"), map_location="cpu", weights_only=False)["state_dict"]
    for k, v in OVERRIDE.get(lab, {}).items():
        sd[k] = torch.full_like(sd[k], v)
    r.model.load_state_dict(sd, strict=True)
    edge_hooks(r.model, lab)
    r.test_evaluator.metrics[0].out = os.path.join(DUMP, run + ("" if lab not in OVERRIDE else "_" + lab.replace(" ", "_").replace(",", "")) + ".pkl")
    return r.test()["pascal_voc/mAP"] * 100

def analyse(limit):
    from mmdet.evaluation.functional import eval_map
    fn = lambda lab, run: os.path.join(DUMP, run + ("" if lab not in OVERRIDE else "_" + lab.replace(" ", "_").replace(",", "")) + ".pkl")
    data = {lab: pickle.load(open(fn(lab, run), "rb")) for lab, run in RUNS if os.path.exists(fn(lab, run))}
    anns0 = next(iter(data.values()))
    wh = np.concatenate([a["bboxes"][:, 2:] - a["bboxes"][:, :2] for a, _ in anns0])
    s = np.sqrt(np.prod(np.clip(wh, 0, None), 1))
    t1, t2 = np.percentile(s, [100 / 3, 200 / 3])
    rng = [(0, t1), (t1, t2), (t2, 1e5)]
    labs = np.concatenate([a["labels"] for a, _ in anns0])
    out = [f"# produced by paper_tools/diag/size_ap.py at {time.strftime('%F %T')}; LOD fold-0 VALIDATION ({len(anns0)} images"
           f"{', LIMITED' if limit else ''}), frozen pilots, seed 0, epoch 12. Diagnostic only (never the test set).",
           f"# size = sqrt(box area) at original resolution; bins = terciles over all {len(s)} validation objects: "
           f"small < {t1:.0f} px <= medium < {t2:.0f} px <= large", "", "## objects per class and size (small / medium / large)"]
    for c, n in enumerate(CLASSES):
        m = labs == c; out.append(f"{n:12s} " + " / ".join(str(int(((s >= lo) & (s < hi) & m).sum())) for lo, hi in rng))
    res = {}
    for lab, (d) in data.items():
        anns = [a for a, _ in d]; dets = [x for _, x in d]
        full, _ = eval_map(dets, anns, iou_thr=0.5, eval_mode="11points", logger="silent", nproc=1)
        ms, er = eval_map(dets, anns, scale_ranges=rng, iou_thr=0.5, eval_mode="11points", logger="silent", nproc=1)
        res[lab] = (full, np.array(ms), np.array([e["ap"] for e in er]), np.array([e["num_gts"] for e in er]))
    out += ["", "## mAP by size (x100; mean over classes that have objects of that size)",
            f"{'':14s}{'all':>8s}{'small':>8s}{'medium':>8s}{'large':>8s}"]
    for lab, (full, ms, _, _) in res.items():
        out.append(f"{lab:14s}{100 * full:8.1f}" + "".join(f"{100 * x:8.1f}" for x in ms))
    out += ["", "## AP by class x size (x100): small / medium / large"]
    out.append(f"{'':12s}" + "".join(f"{lab:>22s}" for lab in res))
    for c, n in enumerate(CLASSES):
        cell = lambda l, k: f"{100 * res[l][2][c][k]:4.1f}" if res[l][3][c][k] > 0 else "  - "
        out.append(f"{n:12s}" + "".join(f"{' / '.join(cell(l, k) for k in range(3)):>22s}" for l in res))
    out += brightness(data, anns0, limit)
    if os.path.exists(os.path.join(DUMP, "edge.pkl")):
        E = pickle.load(open(os.path.join(DUMP, "edge.pkl"), "rb"))
        out += ["", "## edges and contrast of the image the frozen ResNet sees, per brightness region of the linear input (terciles per image)",
                "# edge gain = mean|grad O| / mean|grad L|; level gain = mean O / mean L; relative contrast = edge gain / level gain",
                f"{'':16s}" + "".join(f"{k:>30s}" for k in ("dark", "mid", "bright")),
                f"{'':16s}" + "".join(f"{'edge  level  rel.contrast':>30s}" for _ in range(3))]
        for lab, acc in E.items():
            out.append(f"{lab:16s}" + "".join(f"{a[0] / a[1]:>10.2f}{a[2] / a[3]:>8.2f}{(a[0] / a[1]) / (a[2] / a[3]):>12.2f}" for a in (acc[k] for k in ("dark", "mid", "bright"))))
    txt = "\n".join(out) + "\n"; print(txt)
    if not limit:
        open(EVID, "w").write(txt)

def brightness(data, anns0, limit):
    """AP by object brightness: mean linear luminance inside each ground-truth box (native 16-bit frame), terciles over all
    validation objects. Objects outside a bin become VOC 'ignore' boxes (detections on them neither count nor cost)."""
    import cv2
    from mmdet.evaluation.functional import eval_map
    ids = open(os.path.join(TOOLS, "splits", "lod_f0_val.txt")).read().split()[:len(anns0)]
    br = []
    for i, (a, _) in zip(ids, anns0):
        im = cv2.imread(os.path.join(TOOLS, "..", "data", "LOD_BMVC2021", "RAW_dark", f"{i}.png"), -1).astype(np.float32).mean(2) / 65535
        br.append(np.array([im[max(0, int(y0)):max(int(y0) + 1, int(y1)), max(0, int(x0)):max(int(x0) + 1, int(x1))].mean()
                            for x0, y0, x1, y1 in a["bboxes"]]) if len(a["bboxes"]) else np.zeros(0))
    allb = np.concatenate(br); t1, t2 = np.percentile(allb, [100 / 3, 200 / 3]); bins = [(0, t1), (t1, t2), (t2, 2.0)]
    out = ["", f"## mAP by object brightness (mean linear value in the box; terciles: dark < {t1:.4f} <= mid < {t2:.4f} <= bright)",
           f"{'':16s}{'dark':>8s}{'mid':>8s}{'bright':>8s}"]
    for lab, d in data.items():
        row = []
        for lo, hi in bins:
            anns = []
            for (a, _), b in zip(d, br):
                k = (b >= lo) & (b < hi)
                anns.append(dict(bboxes=a["bboxes"][k], labels=a["labels"][k],
                                 bboxes_ignore=np.concatenate([a["bboxes_ignore"].reshape(-1, 4), a["bboxes"][~k]]),
                                 labels_ignore=np.concatenate([a["labels_ignore"], a["labels"][~k]])))
            m, _ = eval_map([x for _, x in d], anns, iou_thr=0.5, eval_mode="11points", logger="silent", nproc=1)
            row.append(100 * m)
        out.append(f"{lab:16s}" + "".join(f"{x:8.1f}" for x in row))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true"); g = ap.parse_args()
    os.makedirs(DUMP, exist_ok=True)
    if not g.analyse_only:
        for lab, run in RUNS:
            print(lab, "mAP", dump(run, g.limit, g.device, lab), flush=True)
        pickle.dump(EDGE, open(os.path.join(DUMP, "edge.pkl"), "wb"))
    analyse(g.limit)
