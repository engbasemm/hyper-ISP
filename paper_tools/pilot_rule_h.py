"""Amendments 8 / 9 decision rule: family H (muzone_d) / H2 (argument muzone_d2) runs only if the model is within 1.0 mAP of
RAW-Adapter (frozen backbone, validation split fold0, seed 0, last epoch). Prints PASS / FAIL / PENDING; exits 0 only on PASS."""
import glob, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def last(name):
    d = os.path.join(HERE, "runs_preeval", name)
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    log = sorted(glob.glob(os.path.join(d, "*", "*.log")))[-1]
    return 100 * float(re.findall(r"pascal_voc/mAP: ([\d.]+)", open(log).read())[-1])
M = sys.argv[1] if len(sys.argv) > 1 else "muzone_d"
ra, d, c = (last(f"{m}_frz_16bit_f0_s0_e12d") for m in ("raw_adapter", M, M.replace("muzone", "direct")))
if ra is None or d is None:
    print("PENDING"); sys.exit(2)
v = "PASS" if d >= ra - 1.0 else "FAIL"
cs = f", control {M.replace('muzone', 'direct')} {c:.1f}" if c is not None else ""
print(f"{v}: {M} {d:.1f} vs RAW-Adapter {ra:.1f} (difference {d - ra:+.1f}, rule >= -1.0){cs}"); sys.exit(0 if v == "PASS" else 1)
