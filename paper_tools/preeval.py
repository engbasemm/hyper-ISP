"""Pre-evaluation (author's decision, 28 Nov 2026): short runs on a validation fold carved from LOD's training images, to decide
whether the long schedule is worth running. The LOD test set (trainval/val.txt) is NOT used.

Split: fold 0 of a 5-fold split of trainval/train.txt (seed 0 shuffle): 4/5 train, 1/5 validation (files in paper_tools/splits/).
Runs: RetinaNet-R50, seed 0, --epochs (default 4), the same base config for every method; only the front end and the input bit depth
change. --bits 8 = the pipeline as used so far (cv2 colour read: the 16-bit PNGs are truncated to 8 bits); --bits 16 = the PNGs read
unchanged as float32 and divided by 65535.
Uses protocol.run (temperature watchdog). Results: python ../paper_tools/preeval.py --collect  ->  paper_hyper_isp/evidence/preeval_fold0.txt

    cd mmdetection_github
    python ../paper_tools/preeval.py --runs direct:8 raw_adapter:8 hyper_isp:8 muzone:8 raw_adapter:16 muzone:16
"""
import argparse, glob, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_preeval")
SPLITS = os.path.join(HERE, "splits")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
LOD_TRAIN = os.path.join(HERE, "..", "data", "LOD_BMVC2021", "trainval", "train.txt")
MUZONE_FULL = dict(colour=True, predictor=True, local=True, learned_dn=True)


def make_split(k=5, fold=0, seed=0):
    os.makedirs(SPLITS, exist_ok=True)
    tr, va = os.path.join(SPLITS, f"lod_f{fold}_train.txt"), os.path.join(SPLITS, f"lod_f{fold}_val.txt")
    if not os.path.exists(tr):
        ids = [l.strip() for l in open(LOD_TRAIN) if l.strip()]
        random.Random(seed).shuffle(ids)
        val = sorted(ids[fold::k], key=int)
        train = sorted(set(ids) - set(val), key=int)
        open(tr, "w").write("\n".join(train) + "\n"); open(va, "w").write("\n".join(val) + "\n")
    return tr, va


def make_config(method, bits, epochs, seed=0):
    from mmengine.config import Config
    cfg = Config.fromfile(protocol.BASE["retinanet"])
    base_bb = cfg.model.backbone
    resnet = {k: base_bb[k] for k in ("depth", "num_stages", "out_indices", "frozen_stages", "norm_cfg", "norm_eval", "style", "init_cfg")}
    if method == "raw_adapter":
        bb = Config.fromfile(protocol.RAW_ADAPTER_BACKBONE_FROM["retinanet"]).model.backbone
        bb.depth = base_bb.depth
        cfg.model.backbone = bb
    elif method in ("direct", "muzone"):
        cfg.model.backbone = dict(type="MuZoneResNet", adapter=dict(identity=True) if method == "direct" else MUZONE_FULL, **resnet)
        cfg.custom_imports = dict(imports=["mmdet.models.backbones.muzone_adapter"], allow_failed_imports=False)
    elif method != "hyper_isp":
        raise ValueError(method)
    if bits == 16:
        load = dict(type="LoadImageFromFile", color_type="unchanged", imdecode_backend="cv2", to_float32=True)
        cfg.model.data_preprocessor.std = [65535.0] * 3
        for pl in (cfg.train_pipeline, cfg.test_pipeline):
            pl[0] = load
    tr, va = make_split()
    ds = cfg.train_dataloader.dataset.dataset.datasets[0]
    ds.ann_file, ds.pipeline = tr, cfg.train_pipeline
    for dl in ("val_dataloader", "test_dataloader"):
        cfg[dl].dataset.ann_file, cfg[dl].dataset.pipeline = va, cfg.test_pipeline
        cfg[dl].num_workers, cfg[dl].persistent_workers = 2, True
    cfg.train_dataloader.num_workers, cfg.train_dataloader.persistent_workers = 2, True
    cfg.train_cfg.max_epochs, cfg.train_cfg.val_interval = epochs, 1
    cfg.randomness = dict(seed=seed, deterministic=False)
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=epochs, max_keep_ckpts=1, save_last=True)
    name = f"{method}_{bits}bit_f0_s{seed}_e{epochs}"
    cfg.work_dir = os.path.join(OUT, name)
    os.makedirs(cfg.work_dir, exist_ok=True)
    p = os.path.join(cfg.work_dir, "config.py")
    cfg.dump(p)
    return name, p


def collect():
    rows = []
    for d in sorted(glob.glob(os.path.join(OUT, "*_f0_*"))):
        logs = sorted(glob.glob(os.path.join(d, "*", "*.log")))
        if not logs: continue
        vals = re.findall(r"Epoch\(val\) \[(\d+)\].*?pascal_voc/mAP: ([0-9.]+)", open(logs[-1]).read())
        done = os.path.exists(os.path.join(d, "DONE"))
        rows.append((os.path.basename(d), done, [(int(e), float(m)) for e, m in vals]))
    os.makedirs(EVID, exist_ok=True)
    with open(os.path.join(EVID, "preeval_fold0.txt"), "w") as f:
        f.write(f"# produced by paper_tools/preeval.py --collect at {time.strftime('%F %T')}\n"
                "# LOD fold-0 validation (360 of the 1800 training images), RetinaNet-R50, seed 0. NOT the LOD test set.\n"
                "# One seed: a pre-evaluation to decide on the long schedule; not a result for the paper.\n"
                "# run | finished | mAP (VOC, 11-point) at the last epoch | per-epoch mAP\n")
        for n, done, v in rows:
            f.write(f"{n:34s} {'yes' if done else 'NO ':3s}  last {100 * v[-1][1]:6.2f}   " + " ".join(f"{100 * m:.1f}" for _, m in v) + "\n" if v else f"{n} no evaluation\n")
    print(open(os.path.join(EVID, "preeval_fold0.txt")).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--collect", action="store_true")
    g = ap.parse_args()
    if g.collect:
        return collect()
    protocol.OUT = OUT                                        # protocol.run writes logs under OUT
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "preeval.log"), "a")
    def log(s):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + s; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    log(f"plan: {g.runs}, {g.epochs} epochs, fold 0")
    for r in g.runs:
        m, b = r.split(":")
        name, p = make_config(m, int(b), g.epochs)
        if os.path.exists(os.path.join(OUT, name, "DONE")):
            log(f"{name}: already done"); continue
        claim = os.path.join(OUT, name, "CLAIMED")                 # parallel launchers: one run is trained by one launcher only
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError:
            log(f"{name}: claimed by another launcher, skipped"); continue
        if protocol.run(name, p, log) == 0:
            open(os.path.join(OUT, name, "DONE"), "w").write(json.dumps({"method": m, "bits": int(b), "epochs": g.epochs}))
        collect()


if __name__ == "__main__":
    main()
