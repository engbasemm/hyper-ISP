# μZone: Learned Companding and Zone Tone Mapping for RAW Object Detection

μZone is a lightweight front end that lets an object detector pre-trained on ordinary RGB images work directly on linear RAW
sensor data. Every operation has a signal-processing meaning: a learnable μ-law compander, gains over four soft intensity zones,
a contrast gain and a smoothing step. The smallest form has **7 trainable parameters**; the full form adds a small per-image
predictor, spatially varying zone gains, a learned colour matrix and a learned smoothing kernel, for **14,841 parameters**. Because
the compander comes first, μZone can also quantise the companded signal to a few bits and learn that quantiser end to end with
the detector.

This is joint work of **Valeo Egypt** and the **Faculty of Engineering, Cairo University**.

> **Status.** The method and the experimental tools are complete; the experiments of the accompanying paper are running under a
> fixed protocol (five seeds, last epoch reported, design choices made on cross-validation folds of the training set, never on
> the test set). Results will be added here together with the scripts and logs that produce them. Numbers published in earlier
> versions of this README were not produced under this protocol and have been removed.

---

## Method

```
packed RAW x in [0,1]
  -> [colour matrix]                        optional, identity at initialisation
  -> 1. mu-law companding   ln(1+mu x)/ln(1+mu), mu = exp(rho)
  -> [b-bit quantisation]                   optional, straight-through gradient
  -> 2. zone gains          sum_k gamma_k(p) x M_k(x), four soft zones
  -> 3. contrast            (x - mean) beta + mean
  -> 4. smoothing           x + lambda (B * x - x)
  -> unchanged detector backbone

predictor (optional): 64x64 log thumbnail -> 3 conv layers -> per-image mu, zone gains, beta, lambda,
                      illumination gains, and an 8x8 grid of zone-gain offsets
```

| Configuration | Trainable parameters |
|---|---:|
| μZone-S (core: ρ, four zone gains, β, η) | 7 |
| + colour matrix | 16 |
| + predictor (global head) | 14,682 |
| + local 8×8 head | 14,814 |
| + trainable smoothing kernel (μZone) | 14,841 |

Counts come from `paper_tools/test_muzone.py`. Every optional component is initialised so that the full model starts exactly
as the 7-parameter core; the test checks this.

## Code

| Path | Content |
|---|---|
| `mmdetection_github/mmdet/models/backbones/muzone_adapter.py` | μZone (`MuZoneAdapter`), its ResNet wrapper and a wrapper for any backbone (e.g. Swin-T) |
| `mmdetection_github/mmdet/models/backbones/hyper_isp_adapter.py` | the 7-parameter core as first implemented (earlier name: Hyper-ISP) |
| `mmdetection_github/mmdet/models/backbones/small_frontends.py` | equal-budget baselines: learnable gamma, SimROD's global gamma, learnable Yeo–Johnson, seven-knot curve |
| `paper_tools/protocol.py` | fixed-protocol runner: seeds, last epoch, a temperature watchdog for a shared machine |
| `paper_tools/preeval.py` | short pre-evaluation on a validation fold of the training set |
| `paper_tools/collect.py` | last-epoch mAP of every finished run, mean ± 95 % CI, paired t-test |
| `paper_tools/make_figures.py` | figures computed from the code and the training data |
| `paper_tools/efficiency.py` | parameters, throughput and peak memory |
| `paper_tools/test_*.py` | unit tests of the front ends |

## Usage

Environment: Python 3.8, PyTorch 2.4, MMDetection 3.x (the copy in `mmdetection_github/`).

```bash
cd mmdetection_github
python ../paper_tools/test_muzone.py                      # tests and parameter counts
python ../paper_tools/preeval.py --runs direct:8 muzone:16   # short runs on a validation fold
python ../paper_tools/protocol.py --detector retinanet --methods hyper_isp raw_adapter --seeds 0 1 2 3 4 --epochs 24
python ../paper_tools/collect.py                          # results table from the logs
```

Data: [LOD](https://github.com/ying-fu/LODDataset) and [PASCAL RAW](https://purl.stanford.edu/hq050zr7488), placed under `data/`.
The LOD images are 16-bit PNG files; `preeval.py --runs <method>:16` reads them at full depth (a default colour read truncates them
to 8 bits).

## Acknowledgements

This repository started from the code of **RAW-Adapter** by **Ziteng Cui and Tatsuya Harada** (ECCV 2024), released under the MIT
license, and we thank the authors for making it available. Their method is one of the baselines we compare against; its
original files keep their copyright notice.

> Z. Cui and T. Harada, "RAW-Adapter: Adapting Pre-trained Visual Model to Camera RAW Images," ECCV 2024, pp. 37–56,
> https://doi.org/10.1007/978-3-031-73235-5_3. Extended version: Z. Cui, J. Yang and T. Harada, "RAW-Adapter: Adapting
> Pre-Trained Visual Model to Camera RAW Images and a Benchmark," IEEE TPAMI 48(10), 2026, https://doi.org/10.1109/TPAMI.2026.3692923.

We also thank the authors of [MMDetection](https://github.com/open-mmlab/mmdetection), of the LOD dataset and of the PASCAL RAW
dataset.

## License

MIT, see `LICENSE.txt`.
