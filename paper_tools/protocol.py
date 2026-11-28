"""Fixed protocol for the paper revision (action 6): one base config per detector, the two methods differing ONLY in the backbone's
adapter (Hyper-ISP vs RAW-Adapter), seeds set explicitly, the last epoch reported. Writes one config per (method, detector, seed) and
runs them one after the other on a shared GPU, with a temperature watchdog: the training process is paused (SIGSTOP) while the GPU is
>= 83 C or the CPU package >= 88 C, and resumed (SIGCONT) below 75 / 80 C. Every run's result is collected by collect.py.

    cd mmdetection_github
    python ../paper_tools/protocol.py --detector retinanet --methods hyper_isp raw_adapter --seeds 0 1 2 3 4 --epochs 24
    python ../paper_tools/protocol.py ... --smoke            # 1 epoch, seed 0: checks the pipeline only (not a result)
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"retinanet": "configs/LOD/hyper_isp_retinanet_lod.py", "sparse_rcnn": "configs/LOD/hyper_isp_sprcnn_lod.py"}
RAW_ADAPTER_BACKBONE_FROM = {"retinanet": "configs/LOD/R_Net_raw_adapter.py", "sparse_rcnn": "configs/LOD/SpRCNN_raw_adapter.py"}
OUT = os.path.join(HERE, "runs")


def temps():
    g = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    gpu = float(g.stdout.strip().splitlines()[0]) if g.stdout.strip() else 0.0
    cpu = 0.0
    s = subprocess.run(["sensors"], capture_output=True, text=True).stdout
    for ln in s.splitlines():
        if ln.startswith("Package id 0"):
            cpu = float(ln.split("+")[1].split("°")[0])
    return gpu, cpu


def make_config(method, detector, seed, epochs):
    from mmengine.config import Config
    cfg = Config.fromfile(BASE[detector])
    if method == "raw_adapter":
        src = Config.fromfile(RAW_ADAPTER_BACKBONE_FROM[detector])
        bb = src.model.backbone
        bb.depth = cfg.model.backbone.get("depth", bb.get("depth"))          # same depth as the Hyper-ISP base
        cfg.model.backbone = bb
    cfg.train_cfg.max_epochs = epochs
    cfg.train_cfg.val_interval = 1
    for s in (cfg.param_scheduler if isinstance(cfg.param_scheduler, list) else [cfg.param_scheduler]):
        if s.get("type") != "LinearLR" and "end" in s:                       # the main scheduler follows the schedule length
            s["end"] = epochs
        if s.get("type") == "MultiStepLR":
            s["milestones"] = [int(epochs * 2 / 3), int(epochs * 11 / 12)]
    for dl in ("train_dataloader", "val_dataloader", "test_dataloader"):    # a shared, hot CPU (95 C seen with the defaults): few workers
        if dl in cfg and cfg[dl].get("num_workers", 0) > 2:
            cfg[dl]["num_workers"] = 2
            cfg[dl]["persistent_workers"] = True
    cfg.randomness = dict(seed=seed, deterministic=False)                   # deterministic=True is very slow with these ops
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=epochs, max_keep_ckpts=1, save_last=True)
    name = f"{method}_{detector}_s{seed}_e{epochs}"
    cfg.work_dir = os.path.join(OUT, name)
    os.makedirs(cfg.work_dir, exist_ok=True)
    p = os.path.join(cfg.work_dir, "config.py")
    cfg.dump(p)
    return name, p


def run(name, cfg_path, log):
    while True:                                                             # start only when cool
        g, c = temps()
        if g < 75 and c < 80:
            break
        log(f"{name}: waiting to cool (GPU {g} C, CPU {c} C)")
        time.sleep(60)
    out = open(os.path.join(OUT, name, "train_stdout.log"), "w")
    p = subprocess.Popen(["nice", "-n", "10", sys.executable, "tools/train.py", cfg_path, "--work-dir", os.path.join(OUT, name)],
                         stdout=out, stderr=subprocess.STDOUT)
    paused = False
    while p.poll() is None:
        time.sleep(20)
        g, c = temps()
        if not paused and (g >= 83 or c >= 88):
            os.kill(p.pid, signal.SIGSTOP)
            paused = True
            log(f"{name}: PAUSED (GPU {g} C, CPU {c} C)")
        elif paused and g < 75 and c < 80:
            os.kill(p.pid, signal.SIGCONT)
            paused = False
            log(f"{name}: resumed (GPU {g} C, CPU {c} C)")
    log(f"{name}: finished, exit {p.returncode}")
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=sorted(BASE), default="retinanet")
    ap.add_argument("--methods", nargs="+", default=["hyper_isp", "raw_adapter"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    g = ap.parse_args()
    if g.smoke:
        g.seeds, g.epochs = [0], 1
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "protocol.log"), "a")

    def log(s):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + s
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    plan = [(m, s) for s in g.seeds for m in g.methods]                     # interleaved: both methods advance together
    log(f"plan: {len(plan)} runs, detector {g.detector}, {g.epochs} epochs{' (smoke)' if g.smoke else ''}")
    for m, s in plan:
        name, p = make_config(m, g.detector, s, g.epochs)
        if os.path.exists(os.path.join(OUT, name, "DONE")):
            log(f"{name}: already done")
            continue
        rc = run(name, p, log)
        if rc == 0:
            open(os.path.join(OUT, name, "DONE"), "w").write(json.dumps({"method": m, "detector": g.detector, "seed": s, "epochs": g.epochs}))


if __name__ == "__main__":
    main()
