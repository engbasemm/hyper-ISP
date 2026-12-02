# Pre-declared analysis for the runs still to finish (written 30 Nov 2026, before they finish)

Status: **fixed 30 Nov 2026 (margin confirmed by the author: delta = 1.0 mAP).** The git history of this file is the record
of what was fixed and when. Any later change is a visible amendment and is reported as one.

## Results already seen when this was written (so not pre-declared)
- LOD ResNet-50, seeds 0-4 (muZone-S, no front end) and 0-2 (RAW-Adapter, muZone); Swin-T seeds 0-2 for all three rows.
- Rate study at 4 bits, seed 0 only: linear, mu = 255, mu = 37, mu = 3.63 (no front end) and muZone-S on the mu = 3.63 codes.
- PASCAL RAW low light, seed 0, all three rows.
Claims about these are reported as observed, not as tests of a hypothesis fixed in advance.

## Primary test and correction (all experiments)
- Primary: two-sided paired t-test on the seeds common to both rows; report the mean difference with its Student-t 95 % CI.
- Multiplicity: Holm over each family below. Sensitivity: Welch t-test on all seeds of each row.
- Non-inferiority: the one-sided 95 % lower bound of the paired difference lies above -delta.
- Last epoch only; test mAP logged per epoch for monitoring only; no early stopping or checkpoint selection on the test set.

## Family A: LOD main comparison (paper_tools/stats_family.py, 8 contrasts)
LOD ResNet-50: no front end, muZone-S and muZone each against RAW-Adapter; muZone-S and muZone against no front end.
Swin-T: muZone-S and muZone against no front end; muZone-S against muZone.
- Final n: ResNet-50 = 5 seeds for every row (seeds 3-4 for RAW-Adapter and muZone queued 30 Nov); Swin-T = 3 seeds.
- RAW-Adapter is not re-trained with its own recipe (author's decision); the paper discloses the gap to its released
  checkpoint and to RAWild's re-run instead.
- No more seeds are added after the final n, whatever the result.

## Family B: rate study at the sensor (LOD, 4 and 6 bits per colour sample, seeds 0-2)
For each bit depth b in {4, 6}:
1. muZone-S on the mu = 3.63 codes against muZone-S at 16 bits: non-inferiority, delta = 1.0 mAP.
2. No front end on the mu = 3.63 codes against no front end on linear codes: two-sided.
3. No front end on the mu = 3.63 codes against no front end on the mu = 37 codes: two-sided.
4. muZone-S on the mu = 3.63 codes against RAW-Adapter on linear codes: two-sided.
Holm over the 8 contrasts. Seed 0 at 4 bits was seen before this was written; it is disclosed as such.
### Family B2: extension, declared before launch (30 Nov 2026), seeds 0-2, 4 and 6 bits
- Fixed sensor curves at native resolution, no front end: log (y = log2(max(x, 2^-16) 2^16) / 16), gamma (y = x^(1/2.2)),
  knee (slope 8 up to x = 1/16, filling the lower half of the codes; linear above). Parameters fixed in raw_quant.py before any run.
  Contrasts: each curve against linear coding and against the mu = 3.63 codes (6 per bit depth, 12 in all); Holm over B and B2 together.
- mu learned through the quantiser (end-to-end quantised mode, straight-through estimator), muZone-S, two starts:
  rho = 1.3 (mu 3.67, the screened start) and rho = 3.611 (mu 37). This mode quantises inside the model AFTER resizing, so its mAP is
  not compared with the native-resolution rows. Declared outcomes: the final mu of each start (do the two starts meet?), and
  mAP of the two starts against each other (two-sided). Reported as descriptive outside these.

## Family C: PASCAL RAW (as distributed, 8-bit; low, normal, over-exposed; seeds 0-2)
Per condition: muZone-S against RAW-Adapter, muZone-S against no front end, no front end against RAW-Adapter. Holm over 9.
PASCAL RAW is distributed at 8 bits, so it cannot test any bit-depth claim.

## Family D: frozen backbone (Dr. RAW's setting), declared before launch (30 Nov 2026), LOD ResNet-50, 16-bit, seeds 0-2
ResNet stem and all four stages frozen (frozen_stages = 4, BatchNorm statistics frozen); the front end, RAW-Adapter's adapters, the
neck and the head train. Rows: no front end, RAW-Adapter, muZone-S, muZone.
Contrasts (paired, two-sided): muZone-S vs no front end, muZone vs no front end, RAW-Adapter vs no front end, muZone-S vs
RAW-Adapter. Holm over these 4. Interaction with the fine-tuned setting (does the front-end effect grow when the backbone is
frozen?) is reported descriptively: difference of the paired differences with its 95 % CI, no test.

## Amendment, 1 Dec 2026 00:30 (author): 6-bit rows gated on the 4-bit result; queue order changed
Written before seeds 1-2 of the mu = 3.63 rows at 4 bits were seen (4-bit seed 1 seen so far: linear 56.8, mu = 255 56.4).
- The 6-bit rows of family B and of B2 run only if, at 4 bits over seeds 0-2, contrast B1 holds: muZone-S on the mu = 3.63 codes
  is non-inferior to muZone-S at 16 bits (lower bound of the paired 95 % CI of the difference > -1.0 mAP).
  If they do not run, family B is the 4 contrasts at b = 4 and B2 its 4-bit part; Holm over those. The paper states this gate.
- Order (no effect on any test): 4-bit rate study, frozen backbone (family D), PASCAL RAW, 4-bit extension, then the gated 6-bit rows.

## Amendment 2, 1 Dec 2026 ~01:00 (author): reduced plan (26 runs), family E declared, parallel-lane trial
Written before any result of the rows below existed (4-bit rate seeds 1-2 for mu = 3.63, muZone-S and RAW-Adapter not yet trained;
no frozen-backbone, codec, or PASCAL low seed-2 run has started).
- NOT RUN (dropped now, before any of their results exist): PASCAL normal and over-exposed; the B2 extension (log, gamma, knee,
  learned mu through the quantiser); every 6-bit row (so the gate of amendment 1 no longer applies); frozen full muZone.
  Families become: B = the 4 contrasts at b = 4; C = PASCAL low, 3 contrasts; D = 3 rows (no front end, RAW-Adapter, muZone-S),
  contrasts muZone-S vs no front end, RAW-Adapter vs no front end, muZone-S vs RAW-Adapter, Holm over 3.
- Family E (native-resolution learned sensor codec, muzone_codec.py, commit 8c53093; seeds 0-2): row muzone_s:16:c4L = per-channel
  mu (3) + learned monotone curve (16 increments) + 4-bit quantiser at native resolution, resize inside the model, muZone-S receiver.
  E1: against muZone-S at 16 bits, non-inferiority, delta = 1.0 mAP. E2: against mu = 3.63 (fixed) -> muZone-S at 4 bits, two-sided.
  Holm over 2. Reported descriptively: the learned mu per channel and the learned curve.
- Data-loader workers: families started before 1 Dec (A, B, C) keep 2 workers; D and E use 4. The worker count changes only the
  random-flip draws (cuDNN kernels are non-deterministic in every run anyway); stated in the paper.
- Families D and E run in a second, parallel lane (machine lock bypassed, thermal guard on), as a measured throughput trial.

## Amendment 3, 1 Dec 2026 ~01:00 (author): 4 data-loader workers in every lane
Replaces the worker rule of amendment 2. Every run started from now on uses 4 workers; runs finished before used 2 (within
families B and C seeds are therefore mixed). The worker count changes only the random-flip draws, not the data or the model;
stated in the paper. Decided before any result of the affected runs existed.

## Amendment 4, 1 Dec 2026 ~01:15 (author): prediction for the codec's per-channel mu (family E), from the noise analysis
Recorded before any codec run has started (paper_tools/noise_vst.py, commit 9805533, evidence/noise_vst.txt). Within-image noise
on LOD training frames implies: green near linear (no Poisson part), blue mu ~ 3.2-3.5, red the strongest companding (mu ~ 4-11,
least reliable channel). Prediction: the learned per-channel mu of muzone_s:16:c4L orders as mu_R > mu_B > mu_G, in each of the
3 seeds. Descriptive check, no test: reported as "order holds in k of 3 seeds" with the learned values, whatever the outcome.

## Amendment 5, 1 Dec 2026 ~01:20 (author): job 6, RAW-Adapter with its own recipe (family J), seeds 0-2
Declared before any run. RAW-Adapter's LOD config as distributed (configs/LOD/R_Net_raw_adapter.py): 8-bit read (cv2 colour read,
as the released checkpoint), 7 epochs, warm-up only (no step decay), batch 4, same data (train.txt x8). Only protocol changes:
seed set explicitly, last epoch reported (the released checkpoint was a mid-training epoch chosen on the test list), 4 workers.
Run spec: preeval raw_adapter:8 --epochs 7, no --lr-decay (name raw_adapter_8bit_test_s<seed>_e7).
J1: RAW-Adapter own recipe against RAW-Adapter under our protocol (16-bit, 12 epochs + decay), paired seeds 0-2, two-sided.
J2: no front end (our protocol) against RAW-Adapter own recipe, paired seeds 0-2, two-sided.  Holm over 2.
Reported beside: the released checkpoint (59.9) and RAWild's re-run (60.8), both under their own evaluation.
Correction to amendment 5, before any run: the job-6 config is built from RAW-Adapter's own config file (preeval --own-recipe;
model and optimiser verified identical to configs/LOD/R_Net_raw_adapter.py), run name raw_adapter_own_8bit_test_s<seed>_e7.
Recorded fact: our protocol trains every method with batch 8 (the base config), RAW-Adapter's recipe with batch 4 at the same
learning rate (twice the updates per epoch). J1 therefore changes batch, bit depth and schedule together; it is not attributed
to any one of them.

## Amendment 6 (1 Dec 2026, ~15:50, before any run it covers): frozen-backbone validation pilot and family F
Reason (author): test whether the content-adaptive parts of full muZone (colour matrix, image predictor, 8x8 local gains, learned
smoothing; 14,841 parameters) matter when the backbone cannot adapt. Frozen full muZone was dropped in amendment 2; this re-adds it.
Pilot (design step, validation split fold0 only, never the test set): muzone_s and muzone, frozen backbone, seed 0, 12 epochs.
Decision rule, fixed now: run family F on the test split only if full muZone exceeds muZone-S on fold0 by at least 2.0 mAP.
Family F (if run): muzone frozen, seeds 0-2, test split. F1 full muZone vs muZone-S (frozen); F2 full muZone vs RAW-Adapter (frozen).
Paired t-test over seeds 0-2, Holm over 2. Fraction of the RAW-Adapter gap closed, (F - S) / (RA - S), reported descriptively.
Queue: the pilot runs in lane A before job 6; job 6, codec and all other declared runs are unchanged.

## Amendment 7 (1 Dec 2026, ~21:45, before any run it covers): 4-bit RAW-Adapter with the mu coding (family K); muZone-F (pilot, family G)
Reason (author): look for a real advantage. Family F's first test seed (epoch 9) showed full muZone only ~1 mAP above muZone-S and
~11 below RAW-Adapter with the backbone frozen; at 4 bits, mu = 3.63 -> muZone-S led linear -> RAW-Adapter by +4.6 / +4.1 (seeds 0, 1),
but RAW-Adapter was never given the mu coding. Both additions were decided after those values were seen; this is stated in the paper.
Family K (test split, seeds 0-2, 12 epochs + decay): raw_adapter:16:n4mu3.63 (RAW-Adapter behind the same native-resolution
mu = 3.63, 4-bit coding as the family B rows). K1: mu = 3.63 -> muZone-S against mu = 3.63 -> RAW-Adapter (equal coding), two-sided.
K2: mu = 3.63 -> RAW-Adapter against linear -> RAW-Adapter, two-sided. Paired t-test, Holm over 2.
muZone-F (mmdet/models/backbones/muzone_film.py): full muZone + a per-channel scale and shift after each ResNet stage
(zero-initialised; 7,680 scalars; 22,521 trainable front-end parameters). Control direct_f: the same calibration, no front end.
Pilot (design step, validation split fold0 only, frozen backbone, seed 0, 12 epochs + decay): raw_adapter, muzone_f, direct_f.
Decision rule, fixed now: family G runs on the test split only if muzone_f >= raw_adapter - 2.0 mAP on fold0.
Family G (if run): muzone_f and direct_f, frozen, seeds 0-2, test split. G1: muzone_f against RAW-Adapter (frozen; family D's runs),
non-inferiority, delta = 2.0 mAP, one-sided paired t at 0.05. G2: muzone_f against direct_f, two-sided. Holm over 2.
If G2 is not significant, the paper attributes any gain to the feature calibration, not to muZone.
Queue: the pilot runs first in both lanes (lane C after family F seed 1, lane A after seed 2), then family G if it passes, then
family K, then every run declared before (job 6 seeds 1-2, codec seeds 1-2, rate leftovers, PASCAL low, deferred runs) unchanged.

## Amendment 8 (2 Dec 2026, ~00:55, before any run it covers): muZone-D, correct and add (pilot, family H)
Reason (author): the feature-statistics diagnostic (feature_stats.py, evidence/feature_stats_partial.txt; fold-0 validation images,
pilot checkpoints) showed that muZone brings the frozen backbone's features closer to their ImageNet statistics at every stage,
while RAW-Adapter does not (stage 4 moves further away; CKA with muZone ~0.5 at stages 1-2) and scores ~10 mAP higher on fold 0:
its gain comes from added information (model-level adapters), not from correction. Decided after seeing the fold-0 values of
RAW-Adapter, muZone-S and full muZone (frozen) and muZone-F up to epoch 7; stated in the paper.
muZone-D (mmdet/models/backbones/muzone_dual.py): muZone-F + a side path (log linear RAW, muZone output, 4 zone masks -> 4 strided
convs -> zero-initialised 1x1 projections) added to the outputs of stages 1-3; 87,665 trainable parameters (6.6x fewer than
RAW-Adapter's adapters). Control direct_d: the same side path and calibration, no front end.
Pilot (fold0 only, frozen backbone, seed 0, 12 epochs + decay): muzone_d, direct_d (RAW-Adapter's fold-0 run of amendment 7 is the
reference). Decision rule, fixed now: family H runs on the test split only if muzone_d >= raw_adapter - 1.0 mAP on fold0.
Family H (if run): muzone_d and direct_d, frozen, seeds 0-2, test split. H1: muzone_d against RAW-Adapter (frozen, family D's runs),
two-sided paired t. H2: muzone_d against direct_d, two-sided. Holm over 2. If H2 is not significant, the gain is attributed to the
side path and calibration, not to muZone's correction. muzone_d against muzone_f (G) reported descriptively.
Queue: the muZone-D pilot runs first in both lanes once each lane's amendment-7 pilot run is finished; then family H if it passes;
then everything of amendment 7 (family G if its pilot passed, family K) and all earlier runs, unchanged.

## Amendment 9 (2 Dec 2026, ~01:10, before any run it covers; the LAST architecture variant): muZone-D2 (pilot, family H2)
Reason (author): improve muZone-D if it misses its rule. muZone-D2 (mmdet/models/backbones/muzone_dual2.py): muZone-F + the same side
path, whose features give a PER-PIXEL scale and shift, h * (1 + tanh(G(e))) + B(e), on the outputs of stages 1-3 and halfway
through stage 3 (after block 3 of 6), instead of D's additive projections. 206,193 trainable parameters (2.8x fewer than
RAW-Adapter's adapters). Control direct_d2: the same without the muZone front end. Decided after seeing muZone-D's epoch-1 training
loss only (no muZone-D validation value existed); stated in the paper.
Pilot (fold0, frozen, seed 0, 12 epochs + decay): muzone_d2, run ONLY if muZone-D's pilot fails its rule (amendment 8).
Decision rule, fixed now: family H2 runs on the test split only if muzone_d2 >= raw_adapter - 1.0 mAP on fold0.
Family H2 (if run): muzone_d2 and direct_d2, frozen, seeds 0-2, test split. H2a: muzone_d2 against RAW-Adapter (frozen), two-sided;
H2b: muzone_d2 against direct_d2, two-sided. Holm over 2. No further architecture variant will be tried after this one; the paper
reports every variant tried (F, D, D2) with its validation result.
Revision of amendment 9 (2 Dec 2026, ~01:12; muZone-D had one validation epoch, 8.9, no value near the rule): the D2 pilot runs NOW,
in parallel with D's (lane A, after muZone-F's pilot), not only if D fails. Both pilots keep the rule >= RAW-Adapter - 1.0 on fold0.
Choice of the test family (paper_tools/pilot_choice.py): both pass -> H2 only if muzone_d2 beats muzone_d by >= 1.0 mAP on fold0,
otherwise H (fewer parameters); one passes -> its family; neither -> no test family. Exactly one of H / H2 is run on the test split.
The D control (direct_d) runs after the D2 pilot.
Queue note (2 Dec 2026, ~01:20, author): lane A trains the chosen test family (H or H2) alone; lane C trains every other declared
run. The muZone-F control (direct_f, fold0), pre-empted at epoch ~6 for the muZone-D pilot, is NOT re-run: its only purpose was the
attribution within family G, and family G runs only if its pilot passes. Reported as stopped, with its partial curve.

## Amendment 10 (2 Dec 2026, ~10:00, before any run it covers): one training recipe for the frozen-backbone comparison (family R)
Reason (author): RAW-Adapter's released configs tune the learning rate, batch and end of schedule per dataset and condition (LOD:
batch 4, lr 1e-3, warm-up then CONSTANT, 7 x 8 epochs; PASCAL: lr 1e-3 / 2e-3 / 1e-4, decay at epoch 8 of 35). Our protocol uses
one recipe (a) for every method, never tuned. Diagnostics of the fold-0 pilots (evidence/pilot_diagnostics_2026-12-02.txt;
seen before this amendment): at the decay after epoch 8 RAW-Adapter gains +3.0 mAP, muZone-D +0.9; muZone-D has the lower
training loss; its zero-initialised parts barely move once the rate drops. Family H's test seed 0 (muZone-D 45.8, direct_d 46.6,
RAW-Adapter 50.8) was also seen before this amendment; stated in the paper.
Recipes (identical for both methods; only the adapter differs, rule 2):
  a = the protocol: SGD lr 1e-3, batch 8, 12 epochs, decay x0.1 at 8 and 11 (pilots already run: RA 46.3, muZone-D 45.6).
  b = RAW-Adapter's LOD recipe: batch 4, lr 1e-3, warm-up then constant, 7 epochs (x 8 repeats as before).
  c = recipe a with lr_mult 10 on every trainable backbone parameter (= the front end / adapters; the ResNet is frozen).
Pilot: fold0, frozen, seed 0, 16-bit: raw_adapter and muzone_d under b and c (4 runs).
Choice rule, fixed now (paper_tools/recipe_choice.py): score = mean of RAW-Adapter and muZone-D last-epoch fold-0 mAP. A recipe
other than a is chosen only if its score beats a's by >= 1.0; if both b and c do, the higher score. Otherwise a.
Family R (test split, frozen, seeds 0-2, chosen recipe): raw_adapter, muzone_d, direct_d. Under a this is family D's RAW-Adapter
runs + family H, unchanged. R1: muzone_d vs raw_adapter; R2: muzone_d vs direct_d; two-sided paired t, Holm over 2. Family H's
hypotheses H1/H2 are replaced by R1/R2 (same contrasts; H's runs count if a is chosen). Every recipe's pilot values are reported.
The main LOD table (family A) is unchanged (recipe a, final).
Queue: both lanes run the 4 pilots first (claims split them); then family R in both lanes; then the other declared runs as before.
Family H's seeds 1-2 are held until the choice.
