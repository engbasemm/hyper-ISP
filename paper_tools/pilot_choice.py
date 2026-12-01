"""Amendment 9 (revised 2 Dec ~01:12): which test family follows the frozen pilots. D = muzone_d (rule: >= RAW-Adapter - 1.0 on fold0),
D2 = muzone_d2 (same rule). Both pass: H2 only if D2 beats D by >= 1.0 mAP on fold0, else H (fewer parameters). One passes: its
family. Neither: NONE. A pilot not finished: PENDING. Prints the choice; exit 0 for H / H2, 1 for NONE, 2 for PENDING."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def rule(m):
    r = subprocess.run([sys.executable, os.path.join(HERE, "pilot_rule_h.py"), m], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()
(cd, sd), (c2, s2) = rule("muzone_d"), rule("muzone_d2")
if 2 in (cd, c2):
    print(f"PENDING ({sd} | {s2})"); sys.exit(2)
val = lambda s: float(s.split(":")[1].split()[1])
if cd == 0 and c2 == 0:
    ch = "H2" if val(s2) - val(sd) >= 1.0 else "H"
elif cd == 0:
    ch = "H"
elif c2 == 0:
    ch = "H2"
else:
    print(f"NONE ({sd} | {s2})"); sys.exit(1)
print(f"{ch} ({sd} | {s2})"); sys.exit(0)
