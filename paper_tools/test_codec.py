"""Checks for the native-resolution learned sensor codec (muzone_codec.py, native_resize.py, preeval spec :cB[L]).
CPU only (2 threads), so it can run next to training.  Run from mmdetection_github/:  nice python ../paper_tools/test_codec.py
 1  codes: at native resolution every channel holds at most 2^b values, all on the b-bit grid (uniform and learned curve)
 2  pipeline: DeferredResize after RandomFlip gives the boxes, img_shape and scale_factor of Resize -> RandomFlip (flip on and off)
 3  end to end: codec pipeline + NativeDetDataPreprocessor + CodecFrontEnd (equal mu, uniform levels) == CompandQuantise ->
    Resize -> DetDataPreprocessor -> muZone-S receiver (mu-law off), and the metadata (pad_shape, batch_input_shape) are equal
 4  gradients reach the 3 rho, the curve increments and the receiver; trainable parameter counts
 5  the detector built from a generated config runs a training loss and a prediction in native coordinates
"""
import copy, os, sys, tempfile
import numpy as np
import torch

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preeval  # noqa: E402

from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmdet.registry import DATASETS, MODELS  # noqa: E402
from mmdet.utils import register_all_modules  # noqa: E402
from mmcv.transforms import Compose  # noqa: E402

register_all_modules()
init_default_scope("mmdet")
import mmdet.datasets.transforms.raw_quant  # noqa: E402,F401
import mmdet.datasets.transforms.native_resize  # noqa: E402,F401
from mmdet.models.backbones.muzone_codec import SensorCodec, CodecFrontEnd  # noqa: E402
from mmdet.models.backbones.muzone_adapter import MuZoneAdapter  # noqa: E402

tmp = tempfile.mkdtemp(prefix="codec_test_")
preeval.OUT_TEST = tmp                                                     # generated configs go to a temporary folder
init = {k: v for k, v in __import__("json").load(open(os.path.join(HERE, "runs_tune", "chosen_init.json"))).items() if k.startswith("init_")}  # as preeval
RHO = init["init_rho"]; MU = float(np.exp(RHO))
ok = lambda c, msg: (print(("PASS " if c else "FAIL ") + msg), c)[1]
fails = []

# ---- 1 codes ----------------------------------------------------------------------------------------------------------------
torch.manual_seed(0)
x = torch.rand(1, 3, 800, 1200) ** 4                                       # dark-skewed, native size
for b in (4, 6):
    for lev in ("uniform", "learned"):
        s = SensorCodec(b, init_rho=RHO, levels=lev)
        with torch.no_grad():
            s.rho.copy_(torch.tensor([0.5, 1.3, 3.6]))                     # different mu per channel
            if lev == "learned":
                s.inc.add_(torch.randn_like(s.inc))                        # a non-identity monotone curve
            y = s(x)
        n = 2 ** b - 1
        on_grid = torch.allclose(y * n, torch.round(y * n), atol=1e-4)
        counts = [torch.unique(torch.round(y[0, c] * n)).numel() for c in range(3)]
        if not ok(on_grid and max(counts) <= 2 ** b, f"1 codes b={b} {lev}: distinct per channel {counts} <= {2 ** b}, on grid"):
            fails.append(1)

# ---- 2 pipeline: boxes and shapes ---------------------------------------------------------------------------------------------
_, p_std = preeval.make_config("muzone_s", 16, 12, seed=0, split="test", lr_decay=True, native=(4, MU, "mulaw"))
_, p_cod = preeval.make_config("muzone_s", 16, 12, seed=0, split="test", lr_decay=True, codec=(4, "uniform"))
c_std, c_cod = Config.fromfile(p_std), Config.fromfile(p_cod)
print("codec train pipeline:", [t["type"] for t in c_cod.train_pipeline])
print("codec test pipeline: ", [t["type"] for t in c_cod.test_pipeline])
dcfg = copy.deepcopy(c_std.train_dataloader.dataset.dataset.datasets[0]); dcfg.pipeline = []
ds = DATASETS.build(dcfg)
idx = [3, 101, 777]
def run(pipe, i, flip):
    pipe = [dict(t, prob=float(flip)) if t["type"] == "RandomFlip" else t for t in pipe]
    return Compose(pipe)(copy.deepcopy(ds.get_data_info(i)))
for flip in (0, 1):
    for i in idx:
        a, c = run(c_std.train_pipeline, i, flip), run(c_cod.train_pipeline, i, flip)
        ma, mc = a["data_samples"].metainfo, c["data_samples"].metainfo
        ba, bc = a["data_samples"].gt_instances.bboxes.tensor, c["data_samples"].gt_instances.bboxes.tensor
        same = (ma["img_shape"] == mc["img_shape"] and np.allclose(ma["scale_factor"], mc["scale_factor"])
                and torch.allclose(ba, bc, atol=1e-4) and ma["flip"] == mc["flip"])
        if not ok(same, f"2 image {i} flip={flip}: img_shape {mc['img_shape']}, scale {mc['scale_factor']}, "
                        f"{len(bc)} boxes, max |box diff| {(ba - bc).abs().max().item() if len(ba) else 0:.1e}; "
                        f"codec image stays native {tuple(c['inputs'].shape[1:])}"):
            fails.append(2)

# ---- 3 end to end against the CompandQuantise path ----------------------------------------------------------------------------
pre_std = MODELS.build(c_std.model.data_preprocessor)
pre_cod = MODELS.build(c_cod.model.data_preprocessor)
rx = dict(init); rx.pop("init_rho")
receiver = MuZoneAdapter(bit_depth=0, mulaw=False, **rx).eval()
front = CodecFrontEnd(bits=4, init_rho=RHO, levels="uniform", scale=(667, 400), receiver_cfg=dict(init)).eval()
front.receiver.load_state_dict(receiver.state_dict())
with torch.no_grad():
    for flip in (0, 1):
        A = [run(c_std.train_pipeline, i, flip) for i in idx[:2]]
        C = [run(c_cod.train_pipeline, i, flip) for i in idx[:2]]
        da = pre_std({"inputs": [t["inputs"] for t in A], "data_samples": [t["data_samples"] for t in A]})
        dc = pre_cod({"inputs": [t["inputs"] for t in C], "data_samples": [t["data_samples"] for t in C]})
        ya, yc = receiver(da["inputs"])[0], front(dc["inputs"])
        meta = all(sa.batch_input_shape == sc.batch_input_shape and tuple(sa.pad_shape) == tuple(sc.pad_shape)
                   for sa, sc in zip(da["data_samples"], dc["data_samples"]))
        d = (ya - yc).abs()
        frac = (d > 1e-4).float().mean().item()
        if not ok(ya.shape == yc.shape and meta and frac < 1e-3 and d.mean().item() < 1e-5,
                  f"3 flip={flip}: tensors {tuple(yc.shape)} equal shapes; metadata equal {meta} "
                  f"(pad_shape {dc['data_samples'][0].pad_shape}); mean |diff| {d.mean().item():.1e}, "
                  f"pixels differing > 1e-4: {100 * frac:.4f} % (float rounding at code thresholds)"):
            fails.append(3)

# ---- 4 gradients and parameter counts -------------------------------------------------------------------------------------
for lev in ("uniform", "learned"):
    f = CodecFrontEnd(bits=4, init_rho=RHO, levels=lev, receiver_cfg=dict(init)).train()
    f(x[:, :, :200, :300].clone().requires_grad_(False)).pow(2).mean().backward()
    missing = [k for k, p in f.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    n_sensor = sum(p.numel() for p in f.sensor.parameters())
    n_recv = sum(p.numel() for p in f.receiver.parameters() if p.requires_grad)
    if not ok(not missing, f"4 {lev}: every parameter gets a gradient (missing: {missing or 'none'}); "
                           f"sensor {n_sensor}, receiver {n_recv} trainable"):
        fails.append(4)
for b in (4, 6):
    print(f"  parameters, b={b}: uniform sensor 3, learned sensor {3 + 2 ** b}; muZone-S receiver 6")

# ---- 5 detector from the generated config (CPU) ----------------------------------------------------------------------------
for spec in [("muzone_s", (4, "learned")), ("direct", (6, "uniform"))]:
    _, p = preeval.make_config(spec[0], 16, 12, seed=0, split="test", lr_decay=True, codec=spec[1])
    cfg = Config.fromfile(p)
    cfg.model.backbone.init_cfg = None                                      # no weight download for a smoke check
    cfg.model.test_cfg.score_thr = 0.0                                      # untrained head: keep low-score boxes
    model = MODELS.build(cfg.model); model.init_weights(); model.train()
    C = [run(cfg.train_pipeline, idx[0], 1)]
    data = model.data_preprocessor({"inputs": [t["inputs"] for t in C], "data_samples": [t["data_samples"] for t in C]}, True)
    losses = model(**data, mode="loss")
    tot, _ = model.parse_losses(losses)
    tot.backward()
    g_ok = model.backbone.codec.sensor.rho.grad is not None and model.backbone.codec.sensor.rho.grad.abs().sum() > 0
    model.eval()
    T = [Compose(cfg.test_pipeline)(copy.deepcopy(ds.get_data_info(idx[0])))]
    with torch.no_grad():
        dt = model.data_preprocessor({"inputs": [t["inputs"] for t in T], "data_samples": [t["data_samples"] for t in T]}, False)
        pred = model(**dt, mode="predict")[0].pred_instances.bboxes
    if not ok(torch.isfinite(tot).item() and g_ok and pred.shape[0] > 0 and pred[:, 2].max() > 600,
              f"5 {spec}: loss {tot.item():.3f}, rho gets gradient {bool(g_ok)}, {pred.shape[0]} predictions, "
              f"max x2 {pred[:, 2].max().item():.0f} (native width 1200; >600 means rescaled to native)"):
        fails.append(5)

print("ALL OK" if not fails else f"FAILED: {sorted(set(fails))}")
sys.exit(1 if fails else 0)
