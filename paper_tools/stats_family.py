"""Declared family of paired contrasts (PREDECLARED.md), from evidence/main_runs.json -> evidence/stats_family.{txt,json}.

Primary test: two-sided paired t-test on the seeds common to both rows. Multiplicity: Holm over the whole family below.
Sensitivity: Welch t-test on all seeds of each row. For every contrast: paired mean difference with a Student-t 95 % CI, the one-sided
95 % lower bound, the number of seeds in which the difference is positive, and the means of both rows over the common seeds only
(so a printed difference always equals the difference of the printed means).

    python paper_tools/stats_family.py
"""
import json, os, sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
FAMILY = [  # (tag, a, b): difference a - b; the family is fixed in PREDECLARED.md
    ("lodNofeVsRawad", "direct_16bit", "raw_adapter_16bit"),
    ("lodMuzsVsRawad", "muzone_s_16bit", "raw_adapter_16bit"),
    ("lodMuzVsRawad", "muzone_16bit", "raw_adapter_16bit"),
    ("lodMuzsVsNofe", "muzone_s_16bit", "direct_16bit"),
    ("lodMuzVsNofe", "muzone_16bit", "direct_16bit"),
    ("swinMuzsVsNofe", "muzone_s_swin_16bit", "direct_swin_16bit"),
    ("swinMuzVsNofe", "muzone_swin_16bit", "direct_swin_16bit"),
    ("swinMuzsVsMuz", "muzone_s_swin_16bit", "muzone_swin_16bit"),
]


def main():
    rows = {r["method"]: r for r in json.load(open(os.path.join(EVID, "main_runs.json")))["rows"] if r["epochs"] == 12}
    out = []
    for tag, a, b in FAMILY:
        if a not in rows or b not in rows:
            continue
        A, B = dict(zip(rows[a]["seeds"], rows[a]["map"])), dict(zip(rows[b]["seeds"], rows[b]["map"]))
        common = sorted(set(A) & set(B))
        if len(common) < 2:
            continue
        d = np.array([A[s] - B[s] for s in common])
        n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        tq, tq1 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
        p = float(stats.ttest_rel([A[s] for s in common], [B[s] for s in common]).pvalue)
        welch = float(stats.ttest_ind(rows[a]["map"], rows[b]["map"], equal_var=False).pvalue)
        out.append(dict(tag=tag, a=a, b=b, seeds=common, n=n, diff=float(m), ci=[float(m - tq * se), float(m + tq * se)],
                        lower1=float(m - tq1 * se), p=p, welch_p=welch, pos=int((d > 0).sum()),
                        mean_a=float(np.mean([A[s] for s in common])), mean_b=float(np.mean([B[s] for s in common]))))
    order = sorted(range(len(out)), key=lambda i: out[i]["p"])            # Holm step-down over the family present
    k, run = len(out), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (k - r) * out[i]["p"]))
        out[i]["holm"] = run
    json.dump(dict(family_size=k, contrasts=out), open(os.path.join(EVID, "stats_family.json"), "w"), indent=1)
    lines = [f"# produced by paper_tools/stats_family.py from evidence/main_runs.json; family of {k} paired contrasts (PREDECLARED.md)",
             "# diff = a - b on the common seeds, Student-t 95% CI, one-sided 95% lower bound, paired p, Holm-adjusted p, Welch p (all seeds)",
             "contrast          n  diff   CI95             lower1  pos   p       Holm    Welch   mean_a  mean_b"]
    for c in out:
        lines.append(f"{c['tag']:16s} {c['n']:2d} {c['diff']:+6.2f}  [{c['ci'][0]:+6.2f}, {c['ci'][1]:+6.2f}]  {c['lower1']:+6.2f}  "
                     f"{c['pos']}/{c['n']}  {c['p']:.4f}  {c['holm']:.4f}  {c['welch_p']:.4f}  {c['mean_a']:6.2f}  {c['mean_b']:6.2f}")
    open(os.path.join(EVID, "stats_family.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
