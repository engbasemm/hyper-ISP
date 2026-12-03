"""Efficiency of Hyper-ISP vs RAW-Adapter (paper revision, action 10): trainable parameters, throughput and peak GPU memory, measured
on this machine. Adapter-only and backbone-level (ResNet-50 with the adapter vs plain ResNet-50), inference (no grad) and one training
step (forward + backward). Input 3 x 480 x 640, batch 1; 100 warm-up and 1000 timed iterations with CUDA synchronisation.

    cd mmdetection_github && python ../paper_tools/efficiency.py --out ../paper_tools/out/efficiency.json
"""
import argparse
import json
import platform
import time

import torch


MUZ_S = dict(init_beta=1.0, init_eta=-3.0, init_gain=[1.0, 1.0, 1.0, 1.0], init_rho=1.3)
MUZ_FULL = dict(MUZ_S, colour=True, learned_dn=True, local=True, predictor=True)


def build():
    from mmengine.config import Config
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from mmdet.models.backbones.resnet import ResNet
    from mmdet.models.backbones.hyper_isp_adapter import HyperISPAdapter
    from mmdet.models.backbones.hyper_isp_resnet import HyperISPResNet
    from mmdet.models.backbones.muzone_adapter import MuZoneAdapter, MuZoneResNet
    register_all_modules()
    cfg = Config.fromfile("work_dirs/R_Net_raw_adapter/R_Net_raw_adapter.py")
    bb = cfg.model.backbone.copy()
    bb.pop("init_cfg", None)
    return {
        "hyper_isp_adapter": HyperISPAdapter(enable_diagnostics=False),
        "resnet50_plain": ResNet(depth=50),
        "resnet50_hyper_isp": HyperISPResNet(depth=50),
        "resnet50_raw_adapter": MODELS.build(bb),
        # the front ends as trained in the paper (configs of runs_main/muzone*_16bit_test_*): muZone-S and the full muZone
        "muzone_s_adapter": MuZoneAdapter(bit_depth=16, **MUZ_S),
        "muzone_adapter": MuZoneAdapter(bit_depth=16, **MUZ_FULL),
        "resnet50_muzone_s": MuZoneResNet(bit_depth=16, adapter=MUZ_S, depth=50),
        "resnet50_muzone": MuZoneResNet(bit_depth=16, adapter=MUZ_FULL, depth=50),
    }


def machine_state():
    """GPU load, temperature and the other GPU processes, CPU package temperature: recorded with every measurement (the GPU is shared)."""
    import subprocess
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split(", ")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    cpu = None
    try:
        s = subprocess.run(["sensors"], capture_output=True, text=True).stdout
        cpu = float(next(ln.split("+")[1].split("°")[0] for ln in s.splitlines() if ln.startswith("Package id 0")))
    except Exception:
        pass
    return {"gpu_temp_c": float(q[0]), "gpu_util_pct": float(q[1]), "gpu_mem_used_mib": float(q[2]), "cpu_temp_c": cpu,
            "other_gpu_processes": [a for a in apps if str(__import__("os").getpid()) not in a]}


def params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def first(out):
    while isinstance(out, (list, tuple)):
        out = out[0]
    return out


def measure(m, x, train, warm=100, iters=1000):
    m = m.cuda()
    m.train(train)                                                  # mmdet ResNet.train() returns None: not chained
    if hasattr(m, "vis_interval"):                                # the backbone saves debug pictures in training: off for timing
        m.vis_interval = 10 ** 9
        m.vis_count = 1
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.0) if train else None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()

    def step():
        if train:
            opt.zero_grad(set_to_none=True)
            out = m(x)
            loss = sum(first(o).float().mean() for o in (out if isinstance(out, (list, tuple)) else [out]))
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                m(x)

    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()                          # after warm-up: cuDNN's algorithm search is not the model's memory
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return {"ms": dt * 1e3, "fps": 1.0 / dt, "peak_mib_above_model": (torch.cuda.max_memory_allocated() - base) / 2 ** 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=1000)
    g = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    x = torch.rand(1, 3, 480, 640, device="cuda") * 0.05                # a dark normalised RAW frame
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": platform.python_version(),
           "input": [1, 3, 480, 640], "iterations": g.iters, "warmup": 100, "models": {}}
    for name, m in build().items():
        st = machine_state()
        while st["gpu_temp_c"] >= 75 or (st["cpu_temp_c"] or 0) >= 78:      # shared, hot machine: wait until it cools
            print(f"cooling down: GPU {st['gpu_temp_c']} C, CPU {st['cpu_temp_c']} C", flush=True)
            time.sleep(30)
            st = machine_state()
        if False:
            raise SystemExit(f"too hot to measure: {st}")
        r = {"trainable_params": params(m), "state_before": st}
        for mode in ("inference", "train_step"):
            r[mode] = measure(m, x, mode == "train_step", iters=g.iters)
        r["state_after"] = machine_state()
        res["models"][name] = r
        print(f"{name:24s} params {r['trainable_params']:>11,}  infer {r['inference']['ms']:7.3f} ms ({r['inference']['fps']:8.1f} fps)"
              f"  peak {r['inference']['peak_mib_above_model']:7.1f} MiB  |  train step {r['train_step']['ms']:7.3f} ms"
              f"  peak {r['train_step']['peak_mib_above_model']:7.1f} MiB", flush=True)
        m.cpu()
    import os
    os.makedirs(os.path.dirname(os.path.abspath(g.out)), exist_ok=True)
    json.dump(res, open(g.out, "w"), indent=1)
    print("wrote", g.out)


if __name__ == "__main__":
    main()
