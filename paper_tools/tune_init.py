"""Choose muZone's starting values on a validation fold of the LOD TRAINING set (review N5). The LOD test set is never used.

Why: the starting values of the first implementation (rho 1.3, gains 1.5/1.1/1.1/0.8, beta 1.2, eta 0.3) cannot be traced to
any recorded procedure. This script re-chooses them with a documented search, so the paper can state how they were chosen.

Protocol (fixed before any run):
  model      muZone-S (the 7-parameter core); the full model starts from the same values, its extra parts start as no-ops
  data       fold 0 of a 5-fold split of LOD trainval/train.txt (1,440 train / 360 validation; paper_tools/splits/)
  training   RetinaNet-R50, 16-bit input, a 1-epoch screening run (8 passes over the 1,440 images), constant learning rate
             after warm-up, seed 0 (plus a second seed of the current values to measure seed noise)
  candidates the 8 starting points in CANDIDATES below
  rule       take the candidate with the highest validation mAP at the last epoch. If its lead over the NEUTRAL candidate is
             smaller than the seed noise (|mAP(current, seed 0) - mAP(current, seed 1)|), take NEUTRAL, which needs no
             justification.
Results -> paper_hyper_isp/evidence/tune_init_fold0.txt

    cd mmdetection_github && python ../paper_tools/tune_init.py            # runs (resumes: finished candidates are skipped)
    cd mmdetection_github && python ../paper_tools/tune_init.py --collect  # table + decision only
"""
import argparse, glob, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preeval, protocol

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_tune")
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
EPOCHS = 1                                                     # short screening run (author: quick pivot)
CUR = dict(init_rho=1.3, init_gain=[1.5, 1.1, 1.1, 0.8], init_beta=1.2, init_eta=0.3)
NEUTRAL = dict(init_rho=0.0, init_gain=[1.0, 1.0, 1.0, 1.0], init_beta=1.0, init_eta=-3.0)   # mu = 1, lambda = 0.047
CANDIDATES = {
    "current":           CUR,
    "neutral":           NEUTRAL,
    "mu3.7_rest_neutral": dict(NEUTRAL, init_rho=1.3),
    "mu12_rest_neutral":  dict(NEUTRAL, init_rho=2.5),
    "mu12_rest_current":  dict(CUR, init_rho=2.5),
    "current_no_blur":    dict(CUR, init_eta=-3.0),
    "current_beta1":      dict(CUR, init_beta=1.0),
    "mu1_rest_current":   dict(CUR, init_rho=0.0),
}
RUNS = [(name, 0) for name in CANDIDATES] + [("current", 1)]     # the second seed of "current" measures seed noise


def describe(c):
    mu, lam = math.exp(c["init_rho"]), min(1 / (1 + math.exp(-c["init_eta"])), 0.8)
    return f"mu {mu:.2f}, gains {'/'.join(f'{g:g}' for g in c['init_gain'])}, beta {c['init_beta']:g}, lambda {lam:.3f}"


def run_name(name, seed):
    return f"tune_{name}_s{seed}_e{EPOCHS}"


def last_map(name, seed):
    d = os.path.join(OUT, run_name(name, seed))
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    vals = re.findall(r"Epoch\(val\) \[(\d+)\].*?pascal_voc/mAP: ([0-9.]+)", open(sorted(glob.glob(os.path.join(d, "2*", "2*.log")))[-1]).read())
    vals = {int(e): float(m) for e, m in vals}
    return 100 * vals[EPOCHS] if EPOCHS in vals else None


def collect():
    res = {(n, s): last_map(n, s) for n, s in RUNS}
    lines = [f"# produced by paper_tools/tune_init.py at {time.strftime('%F %T')}",
             f"# muZone-S starting values, LOD fold-0 VALIDATION images (not the test set), RetinaNet-R50, 16-bit, {EPOCHS}-epoch "
             "screening run; mAP (VOC) at the last epoch", "# candidate | seed | starting values | mAP"]
    for (n, s), v in res.items():
        lines.append(f"{n:20s} {s}  {describe(CANDIDATES[n]):55s} {'%.2f' % v if v is not None else 'not finished'}")
    done = {n: res[(n, 0)] for n in CANDIDATES if res[(n, 0)] is not None}
    if len(done) == len(CANDIDATES) and res[("current", 1)] is not None:
        noise = abs(res[("current", 0)] - res[("current", 1)])
        best = max(done, key=done.get)
        choice = "neutral" if done[best] - done["neutral"] < noise else best
        lines += [f"seed noise (|current s0 - current s1|): {noise:.2f}",
                  f"best: {best} ({done[best]:.2f}); neutral: {done['neutral']:.2f}; lead over neutral {done[best] - done['neutral']:.2f}",
                  f"DECISION (rule fixed in advance): {choice} -> {json.dumps(CANDIDATES[choice])}"]
        json.dump(dict(choice=choice, **CANDIDATES[choice]), open(os.path.join(OUT, "chosen_init.json"), "w"))
    else:
        lines.append("DECISION: pending (not all runs finished)")
    os.makedirs(EVID, exist_ok=True)
    open(os.path.join(EVID, "tune_init_fold0.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    g = ap.parse_args()
    if g.collect:
        return collect()
    from mmengine.config import Config
    protocol.OUT = OUT
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "tune.log"), "a")
    def log(s):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + s; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    log(f"plan: {[run_name(n, s) for n, s in RUNS]}")
    for name, seed in RUNS:
        rn = run_name(name, seed)
        if os.path.exists(os.path.join(OUT, rn, "DONE")):
            log(f"{rn}: already done"); continue
        _, p = preeval.make_config("muzone_s", 16, EPOCHS, seed=seed, split="fold0", lr_decay=False)
        cfg = Config.fromfile(p)
        cfg.model.backbone.adapter = dict(cfg.model.backbone.adapter, **CANDIDATES[name])
        cfg.work_dir = os.path.join(OUT, rn)
        os.makedirs(cfg.work_dir, exist_ok=True)
        p2 = os.path.join(cfg.work_dir, "config.py"); cfg.dump(p2)
        import shutil; shutil.rmtree(os.path.dirname(p), ignore_errors=True)     # the generic folder preeval made
        if protocol.run(rn, p2, log) == 0:
            open(os.path.join(OUT, rn, "DONE"), "w").write(json.dumps(dict(name=name, seed=seed, **CANDIDATES[name])))
        collect()


if __name__ == "__main__":
    main()
