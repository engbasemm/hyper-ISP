"""Per-image values of the full muZone (manuscript §7.2 TODO): the predictor turns each image into its own mu, zone gains, contrast
gain, smoothing strength and illumination gains. CPU only: the run's own test pipeline and data preprocessor feed the trained
adapter (weights backbone.muzone.* of epoch_12.pth); the detector is not run. LOD test split, 16-bit, the five fine-tuned seeds.

    cd mmdetection_github && python ../paper_tools/per_image_params.py
Output: paper_hyper_isp/evidence/per_image_params_full.txt
"""
import os, time
import numpy as np, torch
torch.set_num_threads(4)
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import DATASETS, MODELS
from mmdet.models.backbones.muzone_adapter import MuZoneAdapter, ZONES

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs_main")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence", "per_image_params_full.txt")
init_default_scope("mmdet")
K = len(ZONES)


@torch.no_grad()
def params(run):
    cfg = Config.fromfile(os.path.join(RUNS, run, "config.py"))
    ad = MuZoneAdapter(**cfg.model.backbone.adapter, bit_depth=cfg.model.backbone.get("bit_depth", 14)).eval()
    sd = torch.load(os.path.join(RUNS, run, "epoch_12.pth"), map_location="cpu", weights_only=False)["state_dict"]
    ad.load_state_dict({k[len("backbone.muzone."):]: v for k, v in sd.items() if k.startswith("backbone.muzone.")}, strict=True)
    pre = MODELS.build(cfg.model.data_preprocessor).eval()
    ds = DATASETS.build(cfg.test_dataloader.dataset)
    rows = []
    for i in range(len(ds)):
        x = pre({"inputs": [ds[i]["inputs"]], "data_samples": [ds[i]["data_samples"]]}, False)["inputs"]
        if ad.max_value > 1.0 and x.max() > 1.0:
            x = x / ad.max_value
        x = torch.clamp(x, 0, 1)
        t = torch.log(torch.nn.functional.adaptive_avg_pool2d(x, ad.thumb) + 1e-4) / 9.2103 + 1.0
        f = ad.enc(t); d = ad.head_global(f.mean(dim=(2, 3)))[0]
        loc = ad.head_local(f)[0] if ad.local else torch.zeros(K, 1, 1)
        mu = float(torch.exp(torch.clamp(ad.rho + d[0], -3, 6)))
        g = torch.clamp(torch.exp(torch.log(torch.clamp(ad.gain, 0.5, 3)) + d[1:1 + K]), 0.5, 3).tolist()
        beta = float(torch.clamp(ad.beta + d[1 + K], 0.8, 2)); lam = float(torch.clamp(torch.sigmoid(ad.eta + d[2 + K]), 0, 0.8))
        ill = torch.exp(d[3 + K:6 + K]).tolist()
        lsd = loc.flatten(1).std(1).tolist()                       # spatial spread of the local log-gain per zone
        mean_in = float(x[..., :ds[i]["data_samples"].img_shape[0], :ds[i]["data_samples"].img_shape[1]].mean())
        rows.append([mu, *g, beta, lam, *ill, *lsd, mean_in])
    return np.array(rows)


NAMES = ["mu"] + [f"gain_{z + 1}" for z in range(K)] + ["beta", "lambda", "illum_R", "illum_G", "illum_B"] + \
        [f"local_sd_{z + 1}" for z in range(K)]
out = [f"# produced by paper_tools/per_image_params.py at {time.strftime('%F %T')}; full muZone, LOD 16-bit TEST split, epoch 12, CPU.",
       "# per seed: mean, sd, 5th and 95th percentile over the test images; r = Pearson correlation with the image's mean input level.",
       "# local_sd_z = spatial sd of the local log-gain of zone z (8x8 grid) within an image, then averaged as the other columns.", ""]
for s in range(5):
    run = f"muzone_16bit_test_s{s}_e12d"
    if not os.path.exists(os.path.join(RUNS, run, "DONE")):
        continue
    A = params(run); lvl = A[:, -1]
    out.append(f"## seed {s} ({len(A)} images; mean input level {lvl.mean():.4f})")
    out.append(f"{'':12s}{'mean':>8s}{'sd':>8s}{'p5':>8s}{'p95':>8s}{'r(level)':>10s}")
    for j, n in enumerate(NAMES):
        v = A[:, j]; r = np.corrcoef(v, lvl)[0, 1] if v.std() > 0 else float("nan")
        out.append(f"{n:12s}{v.mean():8.3f}{v.std():8.3f}{np.percentile(v, 5):8.3f}{np.percentile(v, 95):8.3f}{r:10.2f}")
    out.append("")
    print("\n".join(out[-len(NAMES) - 3:]), flush=True)
open(EVID, "w").write("\n".join(out) + "\n")
