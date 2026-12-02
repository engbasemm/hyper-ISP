"""Amendment 10: which recipe (a / b / c) the frozen-backbone family R uses. Score = mean of RAW-Adapter and muZone-D last-epoch
fold-0 mAP (frozen, seed 0). b or c replaces a only if its score beats a's by >= 1.0; both do -> the higher. Prints the choice and
the scores; exit 0 when chosen, 2 when a pilot is not finished."""
import glob, os, re, sys
PRE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_preeval")
RUN = {"a": "{m}_frz_16bit_f0_s0_e12d", "b": "{m}_frz_16bit_rb_f0_s0_e7", "c": "{m}_frz_16bit_rc_f0_s0_e12d"}
def last(run):
    d = os.path.join(PRE, run)
    if not os.path.exists(os.path.join(d, "DONE")): return None
    v = re.findall(r"pascal_voc/mAP: ([0-9.]+)", open(sorted(glob.glob(os.path.join(d, "*", "*.log")))[-1]).read())
    return 100 * float(v[-1])
val = {r: {m: last(RUN[r].format(m=m)) for m in ("raw_adapter", "muzone_d")} for r in RUN}
desc = " | ".join(f"{r}: RA {v['raw_adapter']} D {v['muzone_d']}" for r, v in val.items())
if any(x is None for v in val.values() for x in v.values()):
    print(f"PENDING ({desc})"); sys.exit(2)
score = {r: (v["raw_adapter"] + v["muzone_d"]) / 2 for r, v in val.items()}
ok = [r for r in ("b", "c") if score[r] - score["a"] >= 1.0]
ch = max(ok, key=score.get) if ok else "a"
print(f"{ch} (scores " + ", ".join(f"{r} {s:.2f}" for r, s in score.items()) + f"; {desc})"); sys.exit(0)
