"""The mu that maximises the entropy of the b-bit codes of mu-law-companded LOD TRAINING pixels (review N5, part b).
A compander is information-optimal when its codes are used evenly; this gives a data-derived reference for mu, computed without
training and without the test set. Same 200 training images and pixel sampling as make_figures.py.
    python paper_tools/entropy_mu.py   ->  paper_hyper_isp/evidence/entropy_mu.txt"""
import math, os, random, time
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "..", "data", "LOD_BMVC2021", "RAW_dark")
ids = [l.strip() for l in open(os.path.join(HERE, "splits", "lod_f0_train.txt")) if l.strip()]
sample = sorted(random.Random(0).sample(ids, 200), key=int)
px = np.concatenate([(cv2.imread(os.path.join(IMG, f"{i}.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.0)[::8, ::8].ravel()
                     for i in sample])
def entropy_bits(mu, b):
    y = np.log1p(mu * px) / math.log1p(mu) if mu > 0 else px
    codes = np.round(y * (2 ** b - 1)).astype(np.int64)
    p = np.bincount(codes, minlength=2 ** b) / codes.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
mus = np.exp(np.linspace(math.log(0.1), math.log(1000), 161))
lines = [f"# produced by paper_tools/entropy_mu.py at {time.strftime('%F %T')}",
         "# 200 LOD training images (seed 0, fold-0 training list), every 8th pixel; entropy of the b-bit codes after mu-law companding",
         "# bits | entropy uniform (mu->0) | best mu | entropy at best mu | max possible (b bits) | entropy at mu=3.67 (muZone start) | at mu=255"]
for b in (4, 6, 8):
    ent = [entropy_bits(m, b) for m in mus]
    k = int(np.argmax(ent))
    lines.append(f"{b} | {entropy_bits(1e-6, b):.3f} | {mus[k]:.2f} | {ent[k]:.3f} | {b} | {entropy_bits(3.669, b):.3f} | {entropy_bits(255, b):.3f}")
out = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence", "entropy_mu.txt")
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
