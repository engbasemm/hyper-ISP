"""Diagnostic: last-epoch per-class AP / recall / dets from the training logs (val = fold-0 pilots, test = family D/H runs)."""
import glob, re, sys, os
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
row = re.compile(r"\|\s*(\w+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|")
def table(d):
    t = open(sorted(glob.glob(os.path.join(H, d, "*", "*.log")))[-1], errors="ignore").read()
    blk = t[t.rfind("iou_thr: 0.5"):]
    return {m[1]: (int(m[2]), int(m[3]), float(m[4]), float(m[5])) for m in row.finditer(blk)}
runs = [("val RA", "runs_preeval/raw_adapter_frz_16bit_f0_s0_e12d"), ("val D", "runs_preeval/muzone_d_frz_16bit_f0_s0_e12d"),
        ("val dD", "runs_preeval/direct_d_frz_16bit_f0_s0_e12d"),
        ("test RA0", "runs_main/raw_adapter_frz_16bit_test_s0_e12d"), ("test RA1", "runs_main/raw_adapter_frz_16bit_test_s1_e12d"),
        ("test RA2", "runs_main/raw_adapter_frz_16bit_test_s2_e12d"), ("test D0", "runs_main/muzone_d_frz_16bit_test_s0_e12d"),
        ("test dD0", "runs_main/direct_d_frz_16bit_test_s0_e12d")]
T = {k: table(d) for k, d in runs}
cls = list(T["test RA0"])
print("AP x100 (gts val/test)".ljust(26) + "".join(f"{k:>9s}" for k, _ in runs))
for c in cls + ["mAP"]:
    g = f"{T['val RA'].get(c, (0,))[0]}/{T['test RA0'].get(c, (0,))[0]}" if c != "mAP" else ""
    print(f"{c:13s}{g:>13s}" + "".join(f"{100 * T[k][c][3]:9.1f}" if c in T[k] else f"{'':9s}" for k, _ in runs))
print("\nrecall x100")
for c in cls:
    print(f"{c:26s}" + "".join(f"{100 * T[k][c][2]:9.1f}" for k, _ in runs))
print("\ndetections")
for c in cls:
    print(f"{c:26s}" + "".join(f"{T[k][c][1]:9d}" for k, _ in runs))
