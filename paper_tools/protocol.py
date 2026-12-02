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


# Thermal limits. Tightened after the thermal shutdown of 28 Nov 2026 (two parallel jobs; CPU spikes from 79 C to the
# critical 100 C within one 20-s poll). Poll often, stop the WHOLE job (data workers included), cap CPU threads, and allow
# only ONE training job on the machine at a time (file lock), to protect a shared, thermally limited machine.
START_GPU, START_CPU = 75, 75          # start a run only below these
PAUSE_GPU, PAUSE_CPU = 83, 85          # pause the whole job at or above these
RESUME_GPU, RESUME_CPU = 75, 75        # resume below these
POLL_S = 5
THREADS = "4"                          # OMP/MKL/BLAS threads per job (28 available)
LOCK = os.path.join(HERE, ".gpu_job.lock")


def run(name, cfg_path, log):
    import fcntl
    lockf = open(LOCK, "w")
    if os.environ.get("PROTOCOL_PARALLEL_TEST") == "1":                    # author-approved, measured parallel test only
        log(f"{name}: PARALLEL TEST: machine lock bypassed for this launcher")
    else:
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f"{name}: another training job holds the machine lock; waiting")
            fcntl.flock(lockf, fcntl.LOCK_EX)                              # one job at a time, machine-wide
    try:
        while True:                                                         # start only when cool
            g, c = temps()
            if g < START_GPU and c < START_CPU:
                break
            log(f"{name}: waiting to cool (GPU {g} C, CPU {c} C)")
            time.sleep(30)
        out = open(os.path.join(OUT, name, "train_stdout.log"), "w")
        env = dict(os.environ, OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS,
                   NUMEXPR_NUM_THREADS=THREADS)
        p = subprocess.Popen(["nice", "-n", "10", sys.executable, "tools/train.py", cfg_path, "--work-dir", os.path.join(OUT, name)],
                             stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        pgid = os.getpgid(p.pid)
        paused = False
        while p.poll() is None:
            time.sleep(POLL_S)
            g, c = temps()
            if not paused and (g >= PAUSE_GPU or c >= PAUSE_CPU):
                os.killpg(pgid, signal.SIGSTOP)                             # the trainer AND its data-loader workers
                paused = True
                log(f"{name}: PAUSED (GPU {g} C, CPU {c} C)")
            elif paused and g < RESUME_GPU and c < RESUME_CPU:
                os.killpg(pgid, signal.SIGCONT)
                paused = False
                log(f"{name}: resumed (GPU {g} C, CPU {c} C)")
        log(f"{name}: finished, exit {p.returncode}")
        return p.returncode
    finally:
        if os.environ.get("PROTOCOL_PARALLEL_TEST") != "1":
            fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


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
