"""Amendment 8 decision rule: family H runs only if muZone-D is within 1.0 mAP of RAW-Adapter (frozen backbone, validation split
fold0, seed 0, last epoch). Prints PASS / FAIL / PENDING; exits 0 only on PASS."""
import glob, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def last(name):
    d = os.path.join(HERE, "runs_preeval", name)
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    log = sorted(glob.glob(os.path.join(d, "*", "*.log")))[-1]
    return 100 * float(re.findall(r"pascal_voc/mAP: ([\d.]+)", open(log).read())[-1])
ra, d, c = (last(f"{m}_frz_16bit_f0_s0_e12d") for m in ("raw_adapter", "muzone_d", "direct_d"))
if ra is None or d is None:
    print("PENDING"); sys.exit(2)
v = "PASS" if d >= ra - 1.0 else "FAIL"
cs = f", control direct_d {c:.1f}" if c is not None else ""
print(f"{v}: muZone-D {d:.1f} vs RAW-Adapter {ra:.1f} (difference {d - ra:+.1f}, rule >= -1.0){cs}"); sys.exit(0 if v == "PASS" else 1)
