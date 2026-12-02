"""Pre-evaluation (author's decision, 28 Nov 2026): short runs on a validation fold carved from LOD's training images, to decide
whether the long schedule is worth running. The LOD test set (trainval/val.txt) is NOT used.

Split: fold 0 of a 5-fold split of trainval/train.txt (seed 0 shuffle): 4/5 train, 1/5 validation (files in paper_tools/splits/).
Runs: RetinaNet-R50, seed 0, --epochs (default 4), the same base config for every method; only the front end and the input bit depth
change. --bits 8 = the pipeline as used so far (cv2 colour read: the 16-bit PNGs are truncated to 8 bits); --bits 16 = the PNGs read
unchanged as float32 and divided by 65535.
Uses protocol.run (temperature watchdog). Results: python ../paper_tools/preeval.py --collect  ->  paper_hyper_isp/evidence/preeval_fold0.txt

    cd mmdetection_github
    python ../paper_tools/preeval.py --runs direct:8 raw_adapter:8 hyper_isp:8 muzone:8 raw_adapter:16 muzone:16

Main runs (author's decision 28 Nov: short schedule for all comparisons, a few long runs to confirm), on the official split
(train.txt -> test set val.txt), seeds given explicitly:
    python ../paper_tools/preeval.py --split test --epochs 6 --seeds 0 1 2 3 4 --runs direct:16 raw_adapter:16 muzone_s:16 muzone:16
Run spec  method:bits[:qB]  -- qB = 4-bit (etc.) quantisation: learned companded quantiser inside muzone / muzone_s,
uniform quantisation of the input (QuantiseRAW) for direct and raw_adapter. muzone_s = MuZoneResNet with every extra off
(numerically the 7-parameter core, tested in test_muzone.py).
Spec method:16:cB[L] (muzone_s or direct receiver) = native-resolution learned sensor codec (muzone_codec.py, test_codec.py):
per-channel mu + b-bit quantiser at native resolution, the resize inside the model; L = learned monotone curve (2^b segments).
"""
import argparse, glob, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_preeval")
OUT_TEST = os.path.join(HERE, "runs_main")
LOD_TEST = os.path.join(HERE, "..", "data", "LOD_BMVC2021", "trainval", "val.txt")
SPLITS = os.path.join(HERE, "splits")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
LOD_TRAIN = os.path.join(HERE, "..", "data", "LOD_BMVC2021", "trainval", "train.txt")
# data-loader workers per job (default 2, the setting of every run up to 1 Dec 2026); a family keeps one value (it changes the
# random-flip draws), set by run_queue.sh through the environment
WORKERS = int(os.environ.get("PREEVAL_WORKERS", "2"))
MUZONE_FULL = dict(colour=True, predictor=True, local=True, learned_dn=True)
# PASCAL RAW as distributed (8-bit demosaiced PNG, three conditions). Common base for every method = RAW-Adapter's own config
# (SGD, lr 1e-3, RetinaNet-R50), only the front end differs (the old Hyper-ISP PASCAL configs used AdamW: not comparable).
PASCAL = {"pascal_low": "configs/PASCALRAW_Res50/Low_Light_raw_adapter_res50.py",
          "pascal_normal": "configs/PASCALRAW_Res50/Normal_Light_raw_adapter_res50.py",
          "pascal_oe": "configs/PASCALRAW_Res50/Over_Exp_raw_adapter_res50.py"}
# Swin-T (ImageNet-1k, official release) for the comparison with Dr. RAW; MMDetection's standard Swin-T RetinaNet recipe
SWIN_T = dict(type="SwinTransformer", embed_dims=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4,
              qkv_bias=True, qk_scale=None, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.2, patch_norm=True,
              out_indices=(1, 2, 3), with_cp=False, convert_weights=True,
              init_cfg=dict(type="Pretrained", checkpoint="https://github.com/SwinTransformer/storage/releases/download/v1.0.0/"
                                                              "swin_tiny_patch4_window7_224.pth"))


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


def make_config(method, bits, epochs, seed=0, split="fold0", qbits=None, backbone="r50", lr_decay=False, native=None, dataset="lod",
                start_rho=None, frozen=False, codec=None, own=False, recipe="a"):
    from mmengine.config import Config
    cfg = Config.fromfile(protocol.BASE["retinanet"] if dataset == "lod" else PASCAL[dataset])
    if own:                                                                   # job 6: RAW-Adapter's LOD config as distributed
        assert method == "raw_adapter" and dataset == "lod" and bits == 8 and not (qbits or native or codec or frozen)
        cfg = Config.fromfile(protocol.RAW_ADAPTER_BACKBONE_FROM["retinanet"])  # its batch 4, 8-bit read, schedule; we set only
                                                                              # seed, epochs, last epoch, workers, test list
    if dataset != "lod":
        assert bits == 8 and split == "test", "PASCAL RAW exists only as 8-bit files; official split only"
    base_bb = cfg.model.backbone
    resnet = {k: base_bb[k] for k in ("depth", "num_stages", "out_indices", "frozen_stages", "norm_cfg", "norm_eval", "style", "init_cfg")
              if k in base_bb}
    if method == "raw_adapter" and dataset != "lod":
        pass                                                                  # the PASCAL base already is RAW-Adapter
    elif method == "raw_adapter":
        bb = Config.fromfile(protocol.RAW_ADAPTER_BACKBONE_FROM["retinanet"]).model.backbone
        bb.depth = base_bb.depth
        cfg.model.backbone = bb
    elif method in ("direct", "muzone", "muzone_s"):
        ad = {"direct": dict(identity=True), "muzone": dict(MUZONE_FULL), "muzone_s": {}}[method]
        if qbits and method != "direct":
            ad["quant_bits"] = qbits                                        # learned companded quantisation
        cfg.model.backbone = dict(type="MuZoneResNet", adapter=ad, **resnet)
        cfg.custom_imports = dict(imports=["mmdet.models.backbones.muzone_adapter"], allow_failed_imports=False)
    elif method in ("muzone_f", "direct_f", "muzone_d", "direct_d", "muzone_d2", "direct_d2"):  # amendment 7: + per-stage
        assert not qbits and backbone == "r50"                                # calibration; 8 (_d): + side path; 9 (_d2): spatial
        ad = dict(MUZONE_FULL) if method.startswith("muzone") else dict(identity=True)   # modulation from the side path
        kind = method.split("_", 1)[1]
        cfg.model.backbone = dict(type={"f": "MuZoneFiLMResNet", "d": "MuZoneDualResNet", "d2": "MuZoneDual2ResNet"}[kind],
                                  adapter=ad, **resnet)
        cfg.custom_imports = dict(imports=["mmdet.models.backbones.muzone_adapter", "mmdet.models.backbones.muzone_film"] +
                                  (["mmdet.models.backbones.muzone_dual"] if kind in ("d", "d2") else []) +
                                  (["mmdet.models.backbones.muzone_dual2"] if kind == "d2" else []), allow_failed_imports=False)
    elif method in ("muzone_e", "direct_e", "muzone_enowb", "muzone_enocnr", "muzone_enoaa"):   # amendment 11: muZone-E (+ ISP steps)
        assert not qbits and backbone == "r50"
        ad = dict(MUZONE_FULL) if method.startswith("muzone") else dict(identity=True)
        off = method.split("_", 1)[1][1:]                                     # "", "nowb", "nocnr", "noaa"
        isp = dict(wb=off != "nowb", cnr=off != "nocnr", aa=off != "noaa")
        cfg.model.backbone = dict(type="MuZoneDual3ResNet", adapter=ad, isp=isp, **resnet)
        cfg.custom_imports = dict(imports=["mmdet.models.backbones.muzone_adapter", "mmdet.models.backbones.muzone_film",
                                           "mmdet.models.backbones.muzone_dual", "mmdet.models.backbones.muzone_dual3"],
                                  allow_failed_imports=False)
    elif method != "hyper_isp":
        raise ValueError(method)
    if backbone == "swin_t":                                                  # same detector; Swin-T backbone, its standard optimiser
        assert method in ("direct", "muzone", "muzone_s"), "RAW-Adapter's model-level adapters are ResNet-specific"
        ad = cfg.model.backbone.get("adapter", {})
        cfg.model.backbone = dict(type="MuZoneBackbone", backbone=SWIN_T, adapter=ad)
        cfg.model.neck.in_channels = [192, 384, 768]
        cfg.model.neck.start_level = 0
        cfg.optim_wrapper = dict(type="OptimWrapper",
                                 optimizer=dict(type="AdamW", lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
                                 paramwise_cfg=dict(custom_keys={"absolute_pos_embed": dict(decay_mult=0.0),
                                                                 "relative_position_bias_table": dict(decay_mult=0.0),
                                                                 "norm": dict(decay_mult=0.0)}),
                                 clip_grad=dict(max_norm=35, norm_type=2))
    if bits == 16:
        load = dict(type="LoadImageFromFile", color_type="unchanged", imdecode_backend="cv2", to_float32=True)
        cfg.model.data_preprocessor.std = [65535.0] * 3
        for pl in (cfg.train_pipeline, cfg.test_pipeline):
            pl[0] = load
    if qbits and method in ("direct", "raw_adapter"):                         # uniform quantisation of the input
        q = dict(type="QuantiseRAW", bits=qbits, full=65535.0 if bits == 16 else 255.0)
        for pl in (cfg.train_pipeline, cfg.test_pipeline):               # after Resize: quantised at the resolution the
            i = [t["type"] for t in pl].index("Resize") + 1               # detector sees, the same point as muZone's quantiser
            pl.insert(i, q)
        imps = cfg.get("custom_imports", dict(imports=[], allow_failed_imports=False))
        imps["imports"] = list(imps["imports"]) + ["mmdet.datasets.transforms.raw_quant"]
        cfg.custom_imports = imps
    if codec:                                                                 # native-resolution learned sensor codec
        cb, clev = codec
        assert dataset == "lod" and bits == 16 and backbone == "r50" and method in ("muzone_s", "direct") and not (qbits or native)
        rs = next(t for t in cfg.train_pipeline if t["type"] == "Resize")
        assert rs.get("keep_ratio") and next(t for t in cfg.test_pipeline if t["type"] == "Resize")["scale"] == rs["scale"]
        cfg.model.backbone = dict(type="MuZoneCodecResNet", adapter={},
                                  codec=dict(bits=cb, levels=clev, receiver=method, scale=tuple(rs["scale"])), **resnet)
        dp = dict(cfg.model.data_preprocessor); dp.pop("pad_size_divisor", None)
        cfg.model.data_preprocessor = dict(dp, type="NativeDetDataPreprocessor", model_pad=32)
        dr = dict(type="DeferredResize", scale=tuple(rs["scale"]), keep_ratio=True)
        tp = [t for t in cfg.train_pipeline if t["type"] != "Resize"]        # flip native image + native boxes, then rescale
        tp.insert([t["type"] for t in tp].index("RandomFlip") + 1, dr)       # the boxes (DeferredResize docstring)
        cfg.train_pipeline = tp
        cfg.test_pipeline = [dr if t["type"] == "Resize" else t for t in cfg.test_pipeline]
        cfg.custom_imports = dict(imports=["mmdet.models.backbones.muzone_codec", "mmdet.datasets.transforms.native_resize"],
                                  allow_failed_imports=False)
    if frozen:                                                                # frozen backbone (Dr. RAW's setting): stem and all four
        cfg.model.backbone.frozen_stages = 4                                  # ResNet stages fixed; front end, adapters, neck, head train
    if native:                                                                # rate study: compand + quantise at native resolution
        nb, nmu, ncurve = native
        q = dict(type="CompandQuantise", bits=nb, mu=nmu, curve=ncurve, full=65535.0 if bits == 16 else 255.0)
        for pl in (cfg.train_pipeline, cfg.test_pipeline):
            pl.insert(1, q)                                                   # right after loading, BEFORE Resize
        imps = cfg.get("custom_imports", dict(imports=[], allow_failed_imports=False))
        imps["imports"] = list(imps["imports"]) + ["mmdet.datasets.transforms.raw_quant"]
        cfg.custom_imports = imps
        if method in ("muzone", "muzone_s"):                                  # input is already companded: no second mu-law
            cfg.model.backbone.adapter = dict(cfg.model.backbone.adapter, mulaw=False)
    if dataset != "lod":                                                      # keep PASCAL's own official lists
        tr = cfg.train_dataloader.dataset.dataset.datasets[0].ann_file; va = cfg.val_dataloader.dataset.ann_file
    elif split == "test":
        tr, va = os.path.abspath(LOD_TRAIN), os.path.abspath(LOD_TEST)
    else:
        tr, va = make_split()
    ds = cfg.train_dataloader.dataset.dataset.datasets[0]
    ds.ann_file, ds.pipeline = tr, cfg.train_pipeline
    for dl in ("val_dataloader", "test_dataloader"):
        cfg[dl].dataset.ann_file, cfg[dl].dataset.pipeline = va, cfg.test_pipeline
        cfg[dl].num_workers, cfg[dl].persistent_workers = WORKERS, True
    cfg.train_dataloader.num_workers, cfg.train_dataloader.persistent_workers = WORKERS, True
    cfg.train_cfg.max_epochs, cfg.train_cfg.val_interval = epochs, 1
    if lr_decay:                                                              # review M3: step decay x0.1 at 2/3 and 11/12
        ms = [round(epochs * 2 / 3), round(epochs * 11 / 12)]               # of the schedule (12 epochs: 8 and 11)
        cfg.param_scheduler = [s_ for s_ in cfg.param_scheduler if s_["type"] == "LinearLR"] + \
                              [dict(type="MultiStepLR", by_epoch=True, begin=0, end=epochs, milestones=ms, gamma=0.1)]
    if recipe == "b":                                                         # amendment 10: RAW-Adapter's LOD recipe
        assert not lr_decay and epochs == 7, "recipe b = batch 4, constant lr after warm-up, 7 epochs (--epochs 7 --no-decay)"
        cfg.train_dataloader.batch_size = 4
    elif recipe == "c":                                                       # amendment 10: x10 lr on the trainable backbone
        assert frozen and lr_decay, "recipe c = protocol schedule + lr_mult 10 on the (frozen-ResNet) backbone's trainable parts"
        cfg.optim_wrapper.paramwise_cfg = dict(custom_keys={"backbone": dict(lr_mult=10.0)})
    cfg.randomness = dict(seed=seed, deterministic=False)
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=epochs, max_keep_ckpts=1, save_last=True)
    tag = "test" if split == "test" else "f0"
    ntag = (f"_n{native[0]}mu{native[1]:g}" if native[2] == "mulaw" else f"_n{native[0]}{native[2]}") if native else ""
    ntag += f"_c{codec[0]}{'L' if codec[1] == 'learned' else ''}" if codec else ""
    ntag += f"_rho{start_rho:g}" if start_rho is not None else ""
    dtag = "" if dataset == "lod" else f"_{dataset}"
    dtag += "_own" if own else ""
    ntag += f"_r{recipe}" if recipe != "a" else ""
    name = f"{method}{dtag}{'_frz' if frozen else ''}{'_swin' if backbone == 'swin_t' else ''}_{bits}bit{f'_q{qbits}' if qbits else ''}{ntag}_{tag}_s{seed}_e{epochs}" + ("d" if lr_decay else "")
    cfg.work_dir = os.path.join(OUT_TEST if split == "test" else OUT, name)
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
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split", choices=["fold0", "test"], default="fold0")
    ap.add_argument("--backbone", choices=["r50", "swin_t"], default="r50")
    ap.add_argument("--lr-decay", action="store_true", help="step decay x0.1 at 2/3 and 11/12 of the schedule (review M3)")
    ap.add_argument("--own-recipe", action="store_true", help="job 6: start from RAW-Adapter's own LOD config (batch 4, 8-bit)")
    ap.add_argument("--no-decay", action="store_true", help="overrides --lr-decay (job 6: RAW-Adapter's own recipe has warm-up only)")
    ap.add_argument("--dataset", choices=["lod"] + sorted(PASCAL), default="lod")
    ap.add_argument("--frozen", action="store_true", help="freeze the ResNet stem and stages (Dr. RAW's frozen-backbone setting)")
    ap.add_argument("--init-json", default=None, help="muZone starting values chosen by tune_init.py (chosen_init.json)")
    ap.add_argument("--recipe", choices=["a", "b", "c"], default="a", help="amendment 10: a protocol, b RAW-Adapter's LOD recipe, c x10 lr on adapters")
    ap.add_argument("--collect", action="store_true")
    g = ap.parse_args()
    g.lr_decay = g.lr_decay and not g.no_decay
    if g.collect:
        return collect()
    out = OUT_TEST if g.split == "test" else OUT
    protocol.OUT = out                                        # protocol.run writes logs under OUT
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "preeval.log" if g.split == "fold0" else "main.log"), "a")
    def log(s):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + s; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    log(f"plan: {g.runs}, seeds {g.seeds}, {g.epochs} epochs, split {g.split}")
    plan = [(r, s) for s in g.seeds for r in g.runs]                    # interleaved: every method advances seed by seed
    for r, seed in plan:
        parts = r.split(":")
        m, b = parts[0], int(parts[1])
        qb = int(parts[2][1:]) if len(parts) > 2 and parts[2].startswith("q") else None
        nat = None                                                            # spec n<bits>mu<mu> or n<bits><curve>, e.g. direct:16:n4mu37, direct:16:n4knee
        if len(parts) > 2 and parts[2].startswith("n"):
            mm = re.match(r"n(\d+)(?:mu([\d.]+)|(log|gamma|knee))$", parts[2])
            nat = (int(mm.group(1)), float(mm.group(2) or 0.0), mm.group(3) or "mulaw")
        cod = None                                                            # spec c<bits>[L], e.g. muzone_s:16:c4L
        if len(parts) > 2 and parts[2].startswith("c"):
            mm = re.match(r"c(\d+)(L?)$", parts[2])
            cod = (int(mm.group(1)), "learned" if mm.group(2) else "uniform")
        srho = next((float(x[3:]) for x in parts[2:] if x.startswith("rho")), None)   # spec ...:rho<value>: starting rho
        name, p = make_config(m, b, g.epochs, seed=seed, split=g.split, qbits=qb, backbone=g.backbone, lr_decay=g.lr_decay, native=nat,
                              dataset=g.dataset, start_rho=srho, frozen=g.frozen, codec=cod, own=g.own_recipe, recipe=g.recipe)
        if g.init_json and (m in ("muzone", "muzone_s", "muzone_f", "muzone_d", "muzone_d2") or m.startswith("muzone_e") or cod):                        # starting values chosen on a training fold
            from mmengine.config import Config
            init = {k: v for k, v in json.load(open(g.init_json)).items() if k.startswith("init_")}
            c = Config.fromfile(p)
            if "backbone" in c.model.backbone:                                   # Swin wrapper
                c.model.backbone.adapter = dict(c.model.backbone.adapter, **init)
            else:
                c.model.backbone.adapter = dict(c.model.backbone.adapter, **init)
            if cod:                                                              # the codec's mu is the sensor's: its start = init_rho
                c.model.backbone.codec = dict(c.model.backbone.codec, init_rho=init["init_rho"])
            c.dump(p)
        if srho is not None:                                                  # a second starting value for rho (two-start test)
            from mmengine.config import Config
            c = Config.fromfile(p); c.model.backbone.adapter = dict(c.model.backbone.adapter, init_rho=srho)
            if cod:
                c.model.backbone.codec = dict(c.model.backbone.codec, init_rho=srho)
            c.dump(p)
        OUT_ = out
        if os.path.exists(os.path.join(OUT_, name, "DONE")):
            log(f"{name}: already done"); continue
        claim = os.path.join(OUT_, name, "CLAIMED")                 # parallel launchers: one run is trained by one launcher only
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError:
            log(f"{name}: claimed by another launcher, skipped"); continue
        if protocol.run(name, p, log) == 0:
            open(os.path.join(OUT_, name, "DONE"), "w").write(json.dumps({"method": m, "bits": b, "quant_bits": qb, "codec": cod,
                                                                           "epochs": g.epochs, "seed": seed, "split": g.split}))
        if g.split == "fold0":
            collect()


if __name__ == "__main__":
    main()
