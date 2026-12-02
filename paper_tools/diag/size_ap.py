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
        ("muZone-D2", "muzone_d2_frz_16bit_f0_s0_e12d"), ("direct_d", "direct_d_frz_16bit_f0_s0_e12d")]
CLASSES = ["bicycle", "car", "motorbike", "chair", "diningtable", "bottle", "tvmonitor", "bus"]

def dump(run, limit, device):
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
    r.test_evaluator.metrics[0].out = os.path.join(DUMP, run + ".pkl")
    sd = torch.load(os.path.join(PRE, run, "epoch_12.pth"), map_location="cpu", weights_only=False)["state_dict"]
    r.model.load_state_dict(sd, strict=True)
    return r.test()["pascal_voc/mAP"] * 100

def analyse(limit):
    from mmdet.evaluation.functional import eval_map
    data = {lab: pickle.load(open(os.path.join(DUMP, run + ".pkl"), "rb")) for lab, run in RUNS
            if os.path.exists(os.path.join(DUMP, run + ".pkl"))}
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
    txt = "\n".join(out) + "\n"; print(txt)
    if not limit:
        open(EVID, "w").write(txt)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true"); g = ap.parse_args()
    os.makedirs(DUMP, exist_ok=True)
    if not g.analyse_only:
        for lab, run in RUNS:
            print(lab, "mAP", dump(run, g.limit, g.device), flush=True)
    analyse(g.limit)
