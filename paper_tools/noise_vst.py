"""Noise model of the LOD RAW frames and the compander it implies (theory check for the learned mu; no GPU, no training, no test set).

1  Noise WITHIN each image. The 200 LOD TRAINING frames of entropy_mu.py, each channel cut into 8x8 blocks; blocks holding a pixel
   clipped at 0 or 65535 are dropped. Per block the noise is the robust variance (1.4826 MAD)^2 of horizontal differences at distance
   2, d = (x[i, j] - x[i, j+2]) / sqrt(2) (distance 1 is correlated by demosaicing). Per image the blocks are split into 10 bins at
   quantiles of their mean; per bin the 25th percentile of the block variances (rejects texture), divided by its simulated bias for
   pure Gaussian noise. Fit per image and channel: var(x) = a x + b (Poisson-Gaussian), and the log-log slope of sigma against x
   (0 = signal-independent, 0.5 = pure Poisson).
   Why within images: the images differ in brightness and possibly gain, so a pooled curve mixes images; it is reported for
   reference with the correlation, across images, between brightness and noise.
2  Compander implied by the noise: the variance-stabilising transform of var = a x + b is f(x) ~ sqrt(x + c), c = b / a + 3 a / 8
   (generalised Anscombe); with a <= 0 it is the identity (linear coding). Computed for the median image model and, as an upper
   bound on the Poisson part, with the 75th-percentile slope a; the closest mu-law (weighted by the training pixels) is reported.
3  For mu in a grid: noise flatness after companding (coefficient of variation of sigma_y = |dy/dx| sigma(x) over each image's
   pixels under that image's own model, median over images; 0 = noise equal on every code) and the entropy of the 4-bit codes
   (as entropy_mu.py). Reported at mu -> 0, the learned 3.63, the maximum-entropy 37 and 255.
Caveats (stated with the numbers): no dark or flat calibration frames exist for LOD; the PNGs are demosaiced and the black level is
not documented, so a and b are effective values of the delivered data, not sensor constants.
    nice python paper_tools/noise_vst.py  ->  paper_hyper_isp/evidence/noise_vst.txt, paper_hyper_isp/revision/figures/fig_noise.pdf
"""
import math, os, random, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "..", "data", "LOD_BMVC2021", "RAW_dark")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
FIG = os.path.join(HERE, "..", "..", "paper_hyper_isp", "revision", "figures")
B, PCT, NBINS, MINBLK = 8, 25, 10, 60
MU_LEARNED, MU_ENTROPY4 = 3.63, 37.0          # evidence/learned_params_main.txt (seeds 0-4: 3.61-3.64), evidence/entropy_mu.txt (4 bits)
CH = ("R", "G", "B")

ids = [l.strip() for l in open(os.path.join(HERE, "splits", "lod_f0_train.txt")) if l.strip()]
sample = sorted(random.Random(0).sample(ids, 200), key=int)           # the same 200 images as entropy_mu.py


def block_stats(ch):
    """mean and robust noise variance of every unclipped 8x8 block of one channel (float64 in [0, 1])."""
    h, w = (ch.shape[0] // B) * B, (ch.shape[1] // B) * B
    blocks = ch[:h, :w].reshape(h // B, B, w // B, B).transpose(0, 2, 1, 3)
    d = ((blocks[..., :, :-2] - blocks[..., :, 2:]) / math.sqrt(2.0)).reshape(h // B, w // B, -1)
    sig = 1.4826 * np.median(np.abs(d - np.median(d, axis=-1, keepdims=True)), axis=-1)
    ok = ((blocks > 0) & (blocks < 1)).all(axis=(-1, -2)).ravel()
    return blocks.mean(axis=(-1, -2)).ravel()[ok], (sig ** 2).ravel()[ok]


def pct_bias(n_sim=20000, seed=0):
    """E[25th percentile of the block estimator] / true variance, for pure Gaussian noise (same blocks, same differences)."""
    blocks = np.random.default_rng(seed).standard_normal((n_sim, B, B))
    d = ((blocks[..., :, :-2] - blocks[..., :, 2:]) / math.sqrt(2.0)).reshape(n_sim, -1)
    v = (1.4826 * np.median(np.abs(d - np.median(d, axis=-1, keepdims=True)), axis=-1)) ** 2
    return float(np.percentile(v, PCT))


def binned(m, v, bias):
    if len(m) < NBINS * MINBLK:                   # too few unclipped blocks (very dark image or channel): not fitted
        return np.zeros((0, 2))
    edges = np.quantile(m, np.linspace(0.02, 0.98, NBINS + 1))
    pts = [(np.median(m[k]), np.percentile(v[k], PCT) / bias) for lo, hi in zip(edges[:-1], edges[1:])
           for k in [(m >= lo) & (m < hi)] if k.sum() >= MINBLK]
    return np.array(pts)


def mulaw(x, mu):
    return np.log1p(mu * x) / math.log1p(mu) if mu > 1e-9 else x


def dmulaw(x, mu):
    return mu / ((1 + mu * x) * math.log1p(mu)) if mu > 1e-9 else np.ones_like(x)


def code_entropy(px, mu, bits=4):
    c = np.round(mulaw(np.clip(px.ravel(), 0, 1), mu) * (2 ** bits - 1)).astype(np.int64)
    p = np.bincount(c, minlength=2 ** bits) / c.size; p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    bias = pct_bias()
    fits = {c: [] for c in CH}                    # per image: (a, b, loglog slope, x_lo, x_hi, median x)
    pooled = {c: ([], []) for c in CH}
    pix = []                                      # per image: subsampled pixels per channel (for flatness and entropy)
    for i in sample:
        im = cv2.imread(os.path.join(IMG, f"{i}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64) / 65535.0
        pix.append(im[::8, ::8].reshape(-1, 3))
        for ci, c in enumerate(CH):
            m, v = block_stats(im[..., ci])
            pooled[c][0].append(m); pooled[c][1].append(v)
            pts = binned(m, v, bias)
            if len(pts) < 5:
                fits[c].append(None); continue
            (a, b), *_ = np.linalg.lstsq(np.stack([pts[:, 0], np.ones(len(pts))], 1), pts[:, 1], rcond=None)
            s = np.polyfit(np.log(pts[:, 0]), 0.5 * np.log(pts[:, 1]), 1)[0]
            fits[c].append((a, b, s, pts[0, 0], pts[-1, 0], float(np.median(m))))

    L = [f"# produced by paper_tools/noise_vst.py at {time.strftime('%F %T')}",
         "# 200 LOD TRAINING images (fold-0 training list, seed 0; the images of entropy_mu.py), RGB, x = value / 65535. No test image.",
         f"# per image and channel: unclipped 8x8 blocks, robust variance of distance-2 differences, {NBINS} quantile bins, per bin the",
         f"# {PCT}th percentile / {bias:.3f} (its simulated bias for pure Gaussian noise); fit var = a x + b and the log-log slope of sigma.",
         "# CAVEATS: no calibration frames; demosaiced PNGs; black level undocumented -> a, b are effective values of the delivered data.",
         "# R is the darkest channel: fewest unclipped blocks (images not fitted are listed) and the narrowest x range per image; its",
         "# slopes above 0.5 are steeper than Poisson, so R is the least reliable channel. b < 0 has no physical meaning (offset?).",
         "", "## 1 noise within images: distribution over the 200 images (p10 / p25 / median / p75 / p90)"]
    q = lambda v: " / ".join(f"{t:+.2e}" for t in np.percentile(v, [10, 25, 50, 75, 90]))
    model = {}
    for c in CH:
        F = np.array([f for f in fits[c] if f is not None])
        model[c] = (float(np.median(F[:, 0])), float(np.median(F[:, 1])), float(np.percentile(F[:, 0], 75)))
        L += [f"{c}: images fitted {len(F)}; x range per image (median) {np.median(F[:, 3]):.3f} - {np.median(F[:, 4]):.3f}",
              f"   a (Poisson part)        {q(F[:, 0])}   fraction a > 0: {np.mean(F[:, 0] > 0):.2f}",
              f"   b (signal-independent)  {q(F[:, 1])}   sigma floor sqrt(b), median: {math.sqrt(max(np.median(F[:, 1]), 0)):.4f}",
              f"   slope d log sigma / d log x  {q(F[:, 2])}   (0 = signal-independent, 0.5 = pure Poisson)"]
    L += ["", "## pooled over images (reference only; mixes images): sigma at quantile bins of all unclipped blocks, green"]
    m, v = np.concatenate(pooled["G"][0]), np.concatenate(pooled["G"][1])
    for mm, vv in binned(m, v, bias):
        L.append(f"x {mm:.4f} | sigma {math.sqrt(vv):.4f} | sigma / x {math.sqrt(vv) / mm:.2f}")
    F = np.array([f for f in fits["G"] if f is not None])
    sig_img = np.sqrt(np.maximum(F[:, 0] * F[:, 5] + F[:, 1], 1e-12))
    L.append(f"across images (green): corr(image median x, sigma at that x) = {np.corrcoef(F[:, 5], sig_img)[0, 1]:.2f}")

    # 2 implied compander
    px_all = np.concatenate(pix)
    hist, e = np.histogram(np.clip(px_all, 0, 1), bins=np.linspace(0, 1, 4097)); xc = (e[:-1] + e[1:]) / 2; wts = hist / hist.sum()
    mus = np.exp(np.linspace(math.log(0.05), math.log(1000), 301))
    def implied(a, b):
        if a <= 0:
            return None, 0.0
        c = max(b / a + 3 * a / 8, 0.0)          # b < 0 is unphysical (black-level offset?): c = 0 = pure Poisson, the case
                                                  # most favourable to a strong compander, so the mu found is an upper bound
        f = (np.sqrt(xc + c) - math.sqrt(c)) / (math.sqrt(1 + c) - math.sqrt(c))
        err = [np.sum(wts * (mulaw(xc, mu) - f) ** 2) for mu in mus]
        return c, float(mus[int(np.argmin(err))])
    L += ["", "## 2 compander implied by the noise model (VST of var = a x + b; a <= 0 -> identity = linear coding)"]
    for c in CH:
        a_med, b_med, a_75 = model[c]
        c_med, mu_med = implied(a_med, b_med); c_75, mu_75 = implied(a_75, b_med)
        L.append(f"{c}: median model a {a_med:+.2e}, b {b_med:.2e} -> " +
                 ("linear (no Poisson part)" if c_med is None else f"c {c_med:.3g}{' (b<0, clamped)' if b_med < 0 else ''}, closest mu {mu_med:.2f}") +
                 f" | upper bound with a = p75 {a_75:+.2e}: " +
                 ("linear" if c_75 is None else f"c {c_75:.3g}{' (clamped)' if b_med / a_75 + 3 * a_75 / 8 < 0 else ''}, closest mu {mu_75:.2f}"))

    # 3 flatness and entropy against mu
    def flatness(mu):
        cvs = []
        for ci, c in enumerate(CH):
            for f, p in zip(fits[c], pix):
                if f is None:
                    continue
                x = np.clip(p[:, ci], 0, 1)
                s = dmulaw(x, mu) * np.sqrt(np.maximum(f[0] * x + f[1], 1e-10))
                cvs.append(s.std() / s.mean())
        return float(np.median(cvs))
    grid = np.exp(np.linspace(math.log(0.1), math.log(1000), 61))
    flat_g = [flatness(mu) for mu in grid]; ent_g = [code_entropy(px_all, mu) for mu in grid]
    L += ["", "## 3 against mu: noise flatness (median over images and channels of the CV of sigma after companding; 0 = flat)",
          "##   and entropy of the 4-bit codes of the training pixels (max 4 bits)", "# mu | flatness CV | 4-bit entropy"]
    for name, mu in [("linear (mu -> 0)", 0.0), ("learned 3.63", MU_LEARNED), ("max-entropy 37", MU_ENTROPY4), ("255", 255.0)]:
        L.append(f"{name} | {flatness(mu):.3f} | {code_entropy(px_all, mu):.3f}")
    os.makedirs(EVID, exist_ok=True)
    open(os.path.join(EVID, "noise_vst.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    pts_pooled = binned(m, v, bias)
    rng = random.Random(1)
    for k in rng.sample([j for j, f in enumerate(fits["G"]) if f is not None], 25):
        im = cv2.imread(os.path.join(IMG, f"{sample[k]}.png"), cv2.IMREAD_UNCHANGED)[..., 1].astype(np.float64) / 65535.0
        p = binned(*block_stats(im), bias)
        ax[0].loglog(p[:, 0], np.sqrt(p[:, 1]), "-", color="#7f8c8d", lw=0.6, alpha=0.7)
    ax[0].loglog([], [], "-", color="#7f8c8d", lw=0.8, label="within one image (25 images)")
    ax[0].loglog(pts_pooled[:, 0], np.sqrt(pts_pooled[:, 1]), "o-", color="#c0392b", ms=3, lw=1, label="pooled over images")
    ax[0].set_xlabel("block mean x (green)"); ax[0].set_ylabel("noise sigma"); ax[0].legend(fontsize=7, frameon=False)
    ax[1].semilogx(grid, flat_g, "-", color="#2e6fbb", label="noise flatness CV (lower = flatter)")
    ax2 = ax[1].twinx(); ax2.semilogx(grid, ent_g, "-", color="#27ae60", label="4-bit code entropy")
    for mu, lab, f, ha in [(MU_LEARNED, "learned 3.63", 1 / 1.15, "right"), (MU_ENTROPY4, "max entropy 37", 1.15, "left")]:
        ax[1].axvline(mu, color="#333333", ls=":", lw=1); ax[1].text(mu * f, max(flat_g) * 0.95, lab, fontsize=7, ha=ha)
    ax[1].set_xlabel("mu"); ax[1].set_ylabel("flatness CV", color="#2e6fbb"); ax2.set_ylabel("entropy (bits)", color="#27ae60")
    fig.tight_layout(); os.makedirs(FIG, exist_ok=True); fig.savefig(os.path.join(FIG, "fig_noise.pdf")); print("figure saved")


if __name__ == "__main__":
    main()
