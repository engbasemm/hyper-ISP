"""Sensitivity analyses asked for by the supervisors' review of v4.0 (3 Dec 2026). None of these is a declared test; they are
reported as sensitivity checks beside the declared families (PREDECLARED.md), from evidence/main_runs.json ->
evidence/stats_sensitivity.{txt,json}.

  1. Gap difference: (muZone-S - RAW-Adapter) on the mu = 3.63 4-bit codes minus the same gap at 16 bits, paired on common seeds.
  2. The 16-bit gap muZone-S - RAW-Adapter on all seeds and on seeds 0-2 / 3-4.
  3. On the same 4-bit mu = 3.63 codes: no front end - RAW-Adapter, and muZone-S - no front end (unadjusted paired tests).
  4. Holm over merged families: B + K (one rate study) and D + F (one frozen study).
  5. Holm over every declared contrast present (families A, B, C, D, E, F, J, K, R): not declared; reported in one sentence.
  6. Five-seed references for three-seed contrasts: mean of a's seeds minus the mean of b over all of b's seeds (J1, B1).

    python paper_tools/stats_sensitivity.py
"""
import json, os, sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stats_family import FAMILY, OTHER, contrasts, holm   # noqa: E402

EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")


def load_rows():
    rows = {}
    for r in json.load(open(os.path.join(EVID, "main_runs.json")))["rows"]:
        if r["method"] not in rows or r["epochs"] > rows[r["method"]]["epochs"]:
            rows[r["method"]] = r
    return rows


def paired(rows, a, b, seeds=None):
    A, B = dict(zip(rows[a]["seeds"], rows[a]["map"])), dict(zip(rows[b]["seeds"], rows[b]["map"]))
    common = sorted(set(A) & set(B) & (set(seeds) if seeds is not None else set(A)))
    d = np.array([A[s] - B[s] for s in common])
    out = dict(a=a, b=b, seeds=common, n=len(d), diff=float(d.mean()))
    if len(d) >= 2:
        se = d.std(ddof=1) / np.sqrt(len(d)); tq = stats.t.ppf(0.975, len(d) - 1)
        out.update(ci=[float(d.mean() - tq * se), float(d.mean() + tq * se)],
                   p=float(stats.ttest_rel([A[s] for s in common], [B[s] for s in common]).pvalue), pos=int((d > 0).sum()))
    return out


def gap_difference(rows, a4, b4, a16, b16):
    """(a4 - b4) - (a16 - b16) per seed, on the seeds common to all four rows."""
    M = {k: dict(zip(rows[k]["seeds"], rows[k]["map"])) for k in (a4, b4, a16, b16)}
    common = sorted(set.intersection(*(set(m) for m in M.values())))
    d = np.array([(M[a4][s] - M[b4][s]) - (M[a16][s] - M[b16][s]) for s in common])
    se = d.std(ddof=1) / np.sqrt(len(d)); tq = stats.t.ppf(0.975, len(d) - 1)
    return dict(seeds=common, n=len(d), diff=float(d.mean()), ci=[float(d.mean() - tq * se), float(d.mean() + tq * se)],
                p=float(stats.ttest_1samp(d, 0.0).pvalue))


def main():
    rows = load_rows()
    rows12 = {m: r for m, r in rows.items() if r["epochs"] == 12}
    fams = {name: (fam, rows) for name, _, fam in OTHER}
    fams["A"] = (FAMILY, rows12)
    res, L = {}, ["# produced by paper_tools/stats_sensitivity.py from evidence/main_runs.json (supervisors' review of v4.0)",
                  "# sensitivity checks, not declared tests; paired on common seeds; Student-t 95% CI"]

    # 1-3: the 4-bit result against the 16-bit gap
    g = gap_difference(rows, "muzone_s_16bit_n4mu3.63", "raw_adapter_16bit_n4mu3.63", "muzone_s_16bit", "raw_adapter_16bit")
    res["gapDiff"] = g
    L.append(f"gapDiff  (muZone-S - RA at 4-bit mu codes) - (same at 16 bits)  seeds {g['seeds']}  {g['diff']:+.2f} "
             f"[{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}]  p {g['p']:.3f}")
    for tag, seeds in (("gapSixteen", None), ("gapSixteenLow", [0, 1, 2]), ("gapSixteenHigh", [3, 4])):
        c = paired(rows, "muzone_s_16bit", "raw_adapter_16bit", seeds)
        res[tag] = c
        L.append(f"{tag:15s} muZone-S - RA, 16-bit, seeds {c['seeds']}: {c['diff']:+.2f}")
    for tag, a, b in (("codesNofeVsRawad", "direct_16bit_n4mu3.63", "raw_adapter_16bit_n4mu3.63"),
                      ("codesMuzsVsNofe", "muzone_s_16bit_n4mu3.63", "direct_16bit_n4mu3.63")):
        c = paired(rows, a, b)
        res[tag] = c
        L.append(f"{tag:17s} {a} - {b}, seeds {c['seeds']}: {c['diff']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]  "
                 f"{c['pos']}/{c['n']}  p {c['p']:.3f} (unadjusted)")

    # 4: merged families
    for tag, names in (("mergedBK", "BK"), ("mergedDF", "DF")):
        out = []
        for n in names:
            out += contrasts(fams[n][1], fams[n][0])
        k = holm(out)
        res[tag] = dict(size=k, contrasts={c["tag"]: c["holm"] for c in out})
        L.append(f"{tag}: Holm over {k} contrasts: " + ", ".join(f"{c['tag']} {c['holm']:.3f}" for c in out))

    # 5: every declared contrast present, one Holm
    out = []
    for n in "ABCDEFJKR":
        out += contrasts(fams[n][1], fams[n][0])
    k = holm(out)
    best = min(out, key=lambda c: c["holm"])
    res["global"] = dict(size=k, families="ABCDEFJKR", min_holm=best["holm"], min_tag=best["tag"],
                         sizes={n: len(contrasts(fams[n][1], fams[n][0])) for n in "ABCDEFJKR"})
    L.append(f"global: Holm over all {k} declared contrasts present (families A B C D E F J K R; not declared): smallest adjusted p "
             f"{best['holm']:.3f} ({best['tag']}); family sizes {res['global']['sizes']}")

    # 6: five-seed references for three-seed contrasts
    for tag, a, b in (("refJOne", "raw_adapter_own_8bit", "raw_adapter_16bit"),
                      ("refBOne", "muzone_s_16bit_n4mu3.63", "muzone_s_16bit")):
        ma, mb = float(np.mean(rows[a]["map"])), float(np.mean(rows[b]["map"]))
        res[tag] = dict(a=a, b=b, n_a=len(rows[a]["map"]), n_b=len(rows[b]["map"]), diff=ma - mb, mean_a=ma, mean_b=mb)
        L.append(f"{tag}: mean {a} ({len(rows[a]['map'])} seeds) - mean {b} ({len(rows[b]['map'])} seeds) = {ma - mb:+.2f}")

    json.dump(res, open(os.path.join(EVID, "stats_sensitivity.json"), "w"), indent=1)
    open(os.path.join(EVID, "stats_sensitivity.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
