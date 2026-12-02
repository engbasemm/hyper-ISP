"""Collect fixed-protocol runs (protocol.py) into paper_hyper_isp/evidence/: the LAST evaluated epoch of each finished run (a run
counts only with its DONE file and an evaluation at its final epoch), then per (method, detector, epochs): n, mean, sample std, 95 %
confidence interval (Student t), and a paired t-test against RAW-Adapter on the seeds both have.

    python paper_tools/collect.py [--runs paper_tools/runs] [--out main_runs]   ->  evidence/<out>.txt and evidence/<out>.json
"""
import argparse, glob, json, os, re, statistics, time
from collections import defaultdict

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
NAME = re.compile(r"^(?P<method>.+)_(?P<detector>retinanet|sparse_rcnn)_s(?P<seed>\d+)_e(?P<epochs>\d+)$")
# runs_main (preeval.py --split test): <method>_<bits>bit[_q<b>]_test_s<seed>_e<epochs>; detector RetinaNet-R50
NAME_MAIN = re.compile(r"^(?P<method>.+?)_(?P<bits>\d+)bit(?:_q(?P<q>\d+))?(?:_(?P<n>n\d+(?:mu[\d.]+|log|gamma|knee)))?(?:_(?P<c>c\d+L?))?(?:_(?P<rho>rho[\d.]+))?(?:_(?P<rc>r[bc]))?_test_s(?P<seed>\d+)_e(?P<epochs>\d+)d?$")
VAL = re.compile(r"Epoch\(val\) \[(\d+)\].*?pascal_voc/mAP: ([0-9.]+)")


def last_epoch_map(run_dir, epochs):
    logs = sorted(glob.glob(os.path.join(run_dir, "2*", "2*.log")))
    if not logs:
        return None
    vals = {int(e): float(m) for e, m in VAL.findall(open(logs[-1]).read())}
    return 100.0 * vals[epochs] if epochs in vals else None              # the final epoch only, never the best one


def ci95(xs):
    if len(xs) < 2:
        return float("nan")
    return stats.t.ppf(0.975, len(xs) - 1) * statistics.stdev(xs) / len(xs) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--out", default="main_runs")
    g = ap.parse_args()
    runs, skipped = defaultdict(dict), []
    for d in sorted(glob.glob(os.path.join(g.runs, "*"))):
        m = NAME.match(os.path.basename(d))
        mm = NAME_MAIN.match(os.path.basename(d))
        if mm and os.path.isdir(d):                                         # runs_main naming: fold bits / quantisation into method
            m = dict(method=f"{mm['method']}_{mm['bits']}bit" + (f"_q{mm['q']}" if mm["q"] else "") + (f"_{mm['n']}" if mm["n"] else "") + (f"_{mm['c']}" if mm["c"] else "") + (f"_{mm['rho']}" if mm["rho"] else "") + (f"_{mm['rc']}" if mm["rc"] else ""), detector="retinanet",
                     seed=mm["seed"], epochs=mm["epochs"])
        if not m or not os.path.isdir(d):
            continue
        epochs = int(m["epochs"])
        v = last_epoch_map(d, epochs) if os.path.exists(os.path.join(d, "DONE")) else None
        if v is None:
            skipped.append(os.path.basename(d)); continue
        runs[(m["method"], m["detector"], epochs)][int(m["seed"])] = v
    rows = []
    for (method, det, ep), by_seed in sorted(runs.items()):
        xs = [by_seed[s] for s in sorted(by_seed)]
        row = dict(method=method, detector=det, epochs=ep, seeds=sorted(by_seed), map=xs, n=len(xs),
                   mean=statistics.mean(xs), std=statistics.stdev(xs) if len(xs) > 1 else float("nan"), ci95=ci95(xs))
        base = next((b_ for b_ in ("raw_adapter", "muzone_s", "muzone", "direct", "hyper_isp") if method.startswith(b_)), method)
        suffix = method[len(base):]                                               # e.g. "_pascal_low_8bit", "_16bit_n4mu37"
        ref_name = "raw_adapter" + suffix
        ref = runs.get((ref_name, det, ep), {})
        common = sorted(set(by_seed) & set(ref))
        if not method.startswith("raw_adapter") and len(common) >= 2:
            t = stats.ttest_rel([by_seed[s] for s in common], [ref[s] for s in common])
            row.update(paired_vs_raw_adapter=dict(seeds=common, t=float(t.statistic), p=float(t.pvalue),
                                                  mean_diff=statistics.mean(by_seed[s] - ref[s] for s in common)))
        ref0_name = "direct" + suffix
        ref0 = runs.get((ref0_name, det, ep), {})
        common0 = sorted(set(by_seed) & set(ref0))
        if not method.startswith("direct") and len(common0) >= 2:                # paired test against no front end
            t0 = stats.ttest_rel([by_seed[s] for s in common0], [ref0[s] for s in common0])
            row.update(paired_vs_no_front_end=dict(seeds=common0, t=float(t0.statistic), p=float(t0.pvalue),
                                                   mean_diff=statistics.mean(by_seed[s] - ref0[s] for s in common0)))
        rows.append(row)
    os.makedirs(EVID, exist_ok=True)
    head = (f"# produced by paper_tools/collect.py at {time.strftime('%F %T')} from {os.path.relpath(g.runs, HERE)}\n"
            "# last epoch of each finished run (DONE + evaluation at the final epoch); mAP = VOC 11-point x 100\n"
            "# mean +- 95% CI (Student t over seeds); paired t-test vs RAW-Adapter on common seeds\n")
    lines = [head]
    for r in rows:
        s = f"{r['method']:14s} {r['detector']:12s} e{r['epochs']:<3d} n={r['n']}  {r['mean']:6.2f} +- {r['ci95']:5.2f}  seeds {r['seeds']}  " \
            + " ".join(f"{x:.2f}" for x in r["map"])
        if "paired_vs_raw_adapter" in r:
            pr = r["paired_vs_raw_adapter"]
            s += f"   vs RAW-Adapter: diff {pr['mean_diff']:+.2f}, t={pr['t']:.2f}, p={pr['p']:.3g} (seeds {pr['seeds']})"
        if "paired_vs_no_front_end" in r:
            pr = r["paired_vs_no_front_end"]
            s += f"   vs no front end: diff {pr['mean_diff']:+.2f}, t={pr['t']:.2f}, p={pr['p']:.3g} (seeds {pr['seeds']})"
        lines.append(s + "\n")
    if skipped:
        lines.append("# not counted (unfinished or no final-epoch evaluation): " + ", ".join(skipped) + "\n")
    open(os.path.join(EVID, g.out + ".txt"), "w").write("".join(lines))
    json.dump(dict(rows=rows, skipped=skipped), open(os.path.join(EVID, g.out + ".json"), "w"), indent=1)
    print("".join(lines))


if __name__ == "__main__":
    main()
