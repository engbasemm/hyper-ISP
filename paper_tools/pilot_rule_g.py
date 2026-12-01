"""Amendment 7 decision rule: family G runs only if muZone-F is within 2.0 mAP of RAW-Adapter (frozen backbone, validation split
fold0, seed 0, last epoch), i.e. muzone_f >= raw_adapter - 2.0. Prints PASS / FAIL / PENDING; exits 0 only on PASS."""
import glob, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def last(name):
    d = os.path.join(HERE, "runs_preeval", name)
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    log = sorted(glob.glob(os.path.join(d, "*", "*.log")))[-1]
    return 100 * float(re.findall(r"pascal_voc/mAP: ([\d.]+)", open(log).read())[-1])
ra, f, c = (last(f"{m}_frz_16bit_f0_s0_e12d") for m in ("raw_adapter", "muzone_f", "direct_f"))
if ra is None or f is None:
    print("PENDING"); sys.exit(2)
v = "PASS" if f >= ra - 2.0 else "FAIL"
cs = f", control direct_f {c:.1f}" if c is not None else ""
print(f"{v}: muZone-F {f:.1f} vs RAW-Adapter {ra:.1f} (difference {f - ra:+.1f}, rule >= -2.0){cs}"); sys.exit(0 if v == "PASS" else 1)
