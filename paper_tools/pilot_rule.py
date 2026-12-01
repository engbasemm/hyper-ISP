"""Amendment 6 decision rule: family F runs only if full muZone exceeds muZone-S (frozen backbone, validation split fold0, seed 0,
last epoch) by at least 2.0 mAP. Prints PASS / FAIL / PENDING and exits 0 only on PASS. Values from the training logs."""
import glob, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def last(name):
    d = os.path.join(HERE, "runs_preeval", name)
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    log = sorted(glob.glob(os.path.join(d, "*", "*.log")))[-1]
    return 100 * float(re.findall(r"pascal_voc/mAP: ([\d.]+)", open(log).read())[-1])
s, f = last("muzone_s_frz_16bit_f0_s0_e12d"), last("muzone_frz_16bit_f0_s0_e12d")
if s is None or f is None:
    print("PENDING"); sys.exit(2)
v = "PASS" if f - s >= 2.0 else "FAIL"
print(f"{v}: full muZone {f:.1f} vs muZone-S {s:.1f} (difference {f - s:+.1f}, rule >= +2.0)"); sys.exit(0 if v == "PASS" else 1)
