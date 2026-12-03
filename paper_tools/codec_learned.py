"""Learned sensor-side parameters of the native-resolution codec (family E, muzone_s:16:c4L), read from the last-epoch checkpoints
(CPU only) -> paper_hyper_isp/evidence/codec_learned.txt. Channel order: the model input is RGB (data_preprocessor bgr_to_rgb=True),
so rho[0], rho[1], rho[2] are R, G, B. Amendment 4 predicted mu_R > mu_B > mu_G in each seed (descriptive check, no test).

    python paper_tools/codec_learned.py
"""
import glob, math, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS, EVID = os.path.join(HERE, "runs_main"), os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
L = ["# produced by paper_tools/codec_learned.py from runs_main/muzone_s_16bit_c4L_test_s<seed>_e12d/epoch_12.pth (CPU)",
     "# mu_c = exp(clamp(rho_c, -3, 6)); model input RGB; amendment 4 prediction: mu_R > mu_B > mu_G",
     "seed  mu_R    mu_G    mu_B    order_holds"]
hold = 0; seeds = 0
for s in range(3):
    ck = os.path.join(RUNS, f"muzone_s_16bit_c4L_test_s{s}_e12d", "epoch_12.pth")
    if not os.path.exists(ck):
        L.append(f"{s}     missing"); continue
    sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    k = [k for k in sd if k.endswith("sensor.rho")]
    assert len(k) == 1, k
    mu = [math.exp(min(max(v, -3.0), 6.0)) for v in sd[k[0]].tolist()]
    ok = mu[0] > mu[2] > mu[1]; hold += ok; seeds += 1
    L.append(f"{s}     {mu[0]:6.3f}  {mu[1]:6.3f}  {mu[2]:6.3f}  {'yes' if ok else 'no'}")
L.append(f"order holds in {hold} of {seeds} seeds")
open(os.path.join(EVID, "codec_learned.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
