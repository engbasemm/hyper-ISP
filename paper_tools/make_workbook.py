"""Results workbook for the supervisor package: every number comes from the training logs or the evidence files; summary
statistics are Excel formulas over those values. Blue = imported from logs/evidence, black = formula.

    python paper_tools/make_workbook.py OUT.xlsx      (then: python <xlsx skill>/scripts/recalc.py OUT.xlsx)
"""
import glob, json, os, re, sys, time

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, "..", "..", "paper_hyper_isp", "evidence")
RUNS = os.path.join(HERE, "runs_main")
OUT = sys.argv[1]
F = "Arial"
BLUE, BLACK, GREY = Font(name=F, size=10, color="0000FF"), Font(name=F, size=10), Font(name=F, size=9, italic=True, color="666666")
HEAD = Font(name=F, size=10, bold=True, color="FFFFFF")
HEADFILL = PatternFill("solid", start_color="1F4E79")
TITLE = Font(name=F, size=13, bold=True)
THIN = Border(bottom=Side(style="thin", color="C2C2C2"))
LABEL = {"direct": "No front end", "raw_adapter": "RAW-Adapter", "hyper_isp": "muZone-S", "muzone_s": "muZone-S", "muzone": "muZone"}
PARAMS = {"direct": 0, "raw_adapter": 574581, "hyper_isp": 7, "muzone_s": 7, "muzone": 14841}
wb = Workbook()


def sheet(name, title, note):
    ws = wb.create_sheet(name)
    ws["A1"] = title; ws["A1"].font = TITLE
    ws["A2"] = note; ws["A2"].font = GREY
    return ws


def header(ws, row, cols, widths=None):
    for c, h in enumerate(cols, 1):
        cell = ws.cell(row=row, column=c, value=h)
        cell.font, cell.fill = HEAD, HEADFILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for c, w in enumerate(widths or [], 1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def put(ws, row, col, value, font=BLUE, fmt=None):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font = font
    if fmt:
        cell.number_format = fmt
    return cell


# ------------------------------------------------------------------ README
ws = wb.active; ws.title = "README"
lines = [("muZone: results (every declared run final)", TITLE),
         (f"Generated {time.strftime('%Y-%m-%d %H:%M')} by paper_tools/make_workbook.py from the training logs and paper_hyper_isp/evidence/.", BLACK),
         ("", BLACK),
         ("Colour code: blue = value imported from a log or evidence file; black = Excel formula over those values.", BLACK),
         ("All mAP values: Pascal VOC mAP at IoU 0.5 (11-point), in percent. The LAST epoch is reported, never the best one.", BLACK),
         ("", BLACK),
         ("Sheets", Font(name=F, size=11, bold=True)),
         ("Main_runs: every finished main run on the official LOD test set (RetinaNet-R50, 16-bit input, 12 epochs with step decay), mAP after each epoch.", BLACK),
         ("Main_summary: per front end: seeds, mean, std, 95% CI (formulas); paired t-test p vs RAW-Adapter (from collect.py).", BLACK),
         ("Preliminary: short runs on a validation fold of the training set (not the test set); one seed; used only to decide on the main runs.", BLACK),
         ("Per_class: per-class AP at the last epoch of every finished main run.", BLACK),
         ("Learned_params: the seven parameters muZone-S learned, read from the checkpoints.", BLACK),
         ("Released_ckpt: RAW-Adapter's own released LOD model evaluated on the LOD test set with its stored configuration.", BLACK),
         ("Data_stats: LOD pixel statistics and quantisation levels (from 200 training images).", BLACK),
         ("Published: numbers reported by other papers, AS REPORTED, under their own protocols. Not comparable with ours.", BLACK),
         ("Size_cost: trainable front-end parameters and measured inference time / memory.", BLACK),
         ("Test_6ep_seed0: SUPERSEDED 6-epoch runs from before the review, kept for traceability.", BLACK),
         ("Start_values: the fold-0 screening that chose muZone's starting values, and the entropy-optimal mu.", BLACK),
         ("Swin_T: Swin-T backbone runs.", BLACK),
         ("Families_Holm: every declared contrast (nine families) with its paired difference, CI, p and Holm value; sensitivity checks.", BLACK),
         ("Other_runs: every other configuration (rate study, PASCAL RAW, frozen backbone, codec, RAW-Adapter's own recipe), per seed.", BLACK),
         ("", BLACK),
         ("Status: every declared run is final (PREDECLARED.md). Rows with fewer than three seeds are plan history or pilots and are labelled so.", GREY),
         ("Preliminary numbers support no claim: one seed and four epochs cannot separate differences of one or two points.", GREY)]
for r, (t, f) in enumerate(lines, 1):
    ws.cell(row=r, column=1, value=t).font = f
ws.column_dimensions["A"].width = 130

# ------------------------------------------------------------------ Main_runs (from logs)
ws = sheet("Main_runs", "Main runs: LOD test set (429 images), RetinaNet-R50, 16-bit input, 12-epoch schedule with step LR decay",
           "One row per finished run. Source: the run's MMDetection log in paper_tools/runs_main/<run>/. Column P = last epoch (reported).")
header(ws, 4, ["Run", "Front end", "Params", "Seed"] + [f"Ep {e}" for e in range(1, 12)] + ["Ep 12 (reported)"],
       [34, 14, 10, 7] + [8] * 11 + [15])
order = {"direct": 0, "raw_adapter": 1, "muzone_s": 2, "muzone": 3}
runs = []
for d in glob.glob(os.path.join(RUNS, "*_16bit_test_s*_e12d")):
    m = re.match(r"(\w+?)_16bit_test_s(\d+)_e12d$", os.path.basename(d))
    if not m or not os.path.exists(os.path.join(d, "DONE")) or m.group(1) not in order:   # ResNet-50 main runs only
        continue
    log = open(sorted(glob.glob(os.path.join(d, "2*", "2*.log")))[-1]).read()
    vals = [100 * float(v) for v in re.findall(r"Epoch\(val\) \[\d+\].*?pascal_voc/mAP: ([0-9.]+)", log)]
    runs.append((order[m.group(1)], int(m.group(2)), m.group(1), os.path.basename(d), vals))
runs.sort()
first = 5
for i, (_, seed, meth, name, vals) in enumerate(runs):
    r = first + i
    put(ws, r, 1, name); put(ws, r, 2, LABEL[meth]); put(ws, r, 3, PARAMS[meth], fmt="#,##0"); put(ws, r, 4, seed)
    for e, v in enumerate(vals[:12]):
        put(ws, r, 5 + e, round(v, 2), fmt="0.0")
last_main = first + max(len(runs), 1) - 1

# ------------------------------------------------------------------ Main_summary (formulas over Main_runs)
ws = sheet("Main_summary", "Main runs: summary per front end (last epoch)",
           "Black cells are formulas over Main_runs!P. CI95 = TINV(0.05, n-1) * std / sqrt(n). p values: paired t-test vs RAW-Adapter "
           "on common seeds, computed by paper_tools/collect.py (scipy) and imported (blue).")
header(ws, 4, ["Front end", "Params", "Seeds (n)", "Mean mAP", "Std", "95% CI (+/-)", "Diff of means vs RAW-Adapter", "p vs RAW-Adapter", "p vs no front end"],
       [16, 10, 10, 11, 9, 12, 18, 15, 16])
coll = {}
p = os.path.join(EVID, "main_runs.json")
if os.path.exists(p):
    for row in json.load(open(p))["rows"]:
        coll[row["method"]] = row
rng_m, rng_x = f"Main_runs!$B${first}:$B${last_main}", f"Main_runs!$P${first}:$P${last_main}"
for i, meth in enumerate(("direct", "raw_adapter", "muzone_s", "muzone")):
    r = 5 + i
    put(ws, r, 1, LABEL[meth]); put(ws, r, 2, PARAMS[meth], fmt="#,##0")
    put(ws, r, 3, f'=COUNTIFS({rng_m},A{r})', BLACK)
    put(ws, r, 4, f'=IF(C{r}=0,"",AVERAGEIFS({rng_x},{rng_m},A{r}))', BLACK, "0.00")
    put(ws, r, 5, f'=IF(C{r}<2,"",SQRT(SUMPRODUCT(({rng_m}=A{r})*({rng_x}-D{r})^2)/(C{r}-1)))', BLACK, "0.00")
    put(ws, r, 6, f'=IF(C{r}<2,"",TINV(0.05,C{r}-1)*E{r}/SQRT(C{r}))', BLACK, "0.00")
    put(ws, r, 7, "" if meth == "raw_adapter" else f'=IF(OR(D{r}="",$D$6=""),"",D{r}-$D$6)', BLACK, "+0.00;-0.00;0.00")
    pv = coll.get(f"{meth}_16bit", {}).get("paired_vs_raw_adapter")
    if pv:
        c = put(ws, r, 8, round(pv["p"], 4), fmt="0.0000")
        c.comment = Comment(f"collect.py, seeds {pv['seeds']}, t = {pv['t']:.2f}", "make_workbook")
    pv0 = coll.get(f"{meth}_16bit", {}).get("paired_vs_no_front_end")
    if pv0:
        c = put(ws, r, 9, round(pv0["p"], 4), fmt="0.0000")
        c.comment = Comment(f"collect.py, seeds {pv0['seeds']}, diff {pv0['mean_diff']:+.2f}, t = {pv0['t']:.2f}", "make_workbook")

# per-epoch means and chart
put(ws, 11, 1, "Mean mAP after each epoch (formulas over Main_runs)", Font(name=F, size=11, bold=True))
header(ws, 12, ["Epoch", "No front end", "RAW-Adapter", "muZone-S", "muZone"])
for e in range(12):
    r = 13 + e
    put(ws, r, 1, e + 1, BLACK)
    col = get_column_letter(5 + e)
    for j, meth in enumerate(("direct", "raw_adapter", "muzone_s", "muzone")):
        put(ws, r, 2 + j, f'=IF(COUNTIFS({rng_m},"{LABEL[meth]}")=0,"",AVERAGEIFS(Main_runs!${col}${first}:${col}${last_main},{rng_m},"{LABEL[meth]}"))',
            BLACK, "0.0")
ch = LineChart(); ch.title = "LOD test mAP per epoch (mean over finished seeds)"; ch.y_axis.title = "mAP (%)"; ch.x_axis.title = "Epoch"
ch.add_data(Reference(ws, min_col=2, min_row=12, max_col=5, max_row=24), titles_from_data=True)
ch.set_categories(Reference(ws, min_col=1, min_row=13, max_row=24))
ch.roundedCorners = False; ch.legend.overlay = False; ch.title.overlay = False
ch.x_axis.title.overlay = False; ch.y_axis.title.overlay = False; ch.x_axis.delete = False; ch.y_axis.delete = False
ch.height, ch.width = 8, 16
ws.add_chart(ch, "G11")

# ------------------------------------------------------------------ superseded 6-epoch test runs (seed 0)
ws = sheet("Test_6ep_seed0", "SUPERSEDED: LOD test set, seed 0, 6-epoch schedule with constant LR (before the review)",
           "Kept for the record. The review (M3) asked for a longer schedule with LR decay for every method; these runs are not used in the paper.")
header(ws, 4, ["Front end", "Params", "Ep 1", "Ep 2", "Ep 3", "Ep 4", "Ep 5", "Ep 6 (last)"], [16, 10, 9, 9, 9, 9, 9, 12])
r = 5
for meth in ("direct", "raw_adapter", "muzone_s", "muzone"):
    d = os.path.join(RUNS, f"{meth}_16bit_test_s0_e6")
    if not os.path.exists(os.path.join(d, "DONE")):
        continue
    log = open(sorted(glob.glob(os.path.join(d, "2*", "2*.log")))[-1]).read()
    vals = [100 * float(v) for v in re.findall(r"Epoch\(val\) \[\d+\].*?pascal_voc/mAP: ([0-9.]+)", log)]
    put(ws, r, 1, LABEL[meth]); put(ws, r, 2, PARAMS[meth], fmt="#,##0")
    for e, v in enumerate(vals[:6]):
        put(ws, r, 3 + e, round(v, 2), fmt="0.0")
    r += 1

# ------------------------------------------------------------------ Preliminary
ws = sheet("Preliminary", "Preliminary runs: LOD fold 0 (validation images from the training set), RetinaNet-R50, 4 epochs, seed 0",
           "Source: evidence/preeval_fold0.txt. Not the test set; one seed; no claims rest on these.")
header(ws, 4, ["Front end", "Params", "Input bits", "Ep 1", "Ep 2", "Ep 3", "Ep 4 (last)"], [16, 10, 10, 9, 9, 9, 12])
r = 5
for line in open(os.path.join(EVID, "preeval_fold0.txt")):
    m = re.match(r"^(\w+?)_(8|16)bit_f0_s0_e4\s+yes\s+last\s+([\d.]+)\s+(.*)$", line.strip())
    if m:
        put(ws, r, 1, LABEL[m.group(1)]); put(ws, r, 2, PARAMS[m.group(1)], fmt="#,##0"); put(ws, r, 3, int(m.group(2)))
        for e, v in enumerate(m.group(4).split()):
            put(ws, r, 4 + e, float(v), fmt="0.0")
        r += 1

# ------------------------------------------------------------------ Per_class
ws = sheet("Per_class", "Per-class AP (%) at the last epoch, LOD test set", "Source: evidence/per_class_main.txt (from the logs).")
cls = ["bicycle", "car", "motorbike", "chair", "diningtable", "bottle", "tvmonitor", "bus"]
header(ws, 4, ["Run"] + cls + ["mAP"], [34] + [11] * 9)
r = 5
p = os.path.join(EVID, "per_class_main.txt")
for line in open(p) if os.path.exists(p) else []:
    f = line.split()
    if f and not f[0].startswith("#") and len(f) == 10:
        put(ws, r, 1, f[0])
        for j, v in enumerate(f[1:]):
            put(ws, r, 2 + j, float(v), fmt="0.0")
        r += 1

# ------------------------------------------------------------------ Learned_params
ws = sheet("Learned_params", "muZone-S: learned parameters after the last epoch (clipping of the forward pass applied)",
           "Source: evidence/learned_params_main.txt (read from the checkpoints). Row 'start' = starting values chosen by the screening (sheet Start_values).")
header(ws, 4, ["Seed", "mu", "gain 1 [0-0.25]", "gain 2", "gain 3", "gain 4 [0.75-1]", "beta (contrast)", "lambda (smoothing)"],
       [8, 9, 15, 9, 9, 15, 14, 17])
for j, v in enumerate(["start", 3.669, 1.0, 1.0, 1.0, 1.0, 1.0, 0.047]):
    put(ws, 5, 1 + j, v, fmt=None if j == 0 else "0.000")
r = 6
p = os.path.join(EVID, "learned_params_main.txt")
for line in open(p) if os.path.exists(p) else []:
    f = line.split()
    if f and f[0].isdigit() and len(f) == 8:
        for j, v in enumerate(f):
            put(ws, r, 1 + j, int(v) if j == 0 else float(v), fmt=None if j == 0 else "0.000")
        r += 1

# ------------------------------------------------------------------ Released checkpoint
ws = sheet("Released_ckpt", "RAW-Adapter's released LOD checkpoint, evaluated on the LOD test set with its stored configuration",
           "Source: evidence/raw_adapter_released_eval.txt. Trained on the 8-bit read; saved at epoch 7 of 10 from a run that "
           "evaluated on the test list every epoch.")
header(ws, 4, ["Class", "GTs", "Detections", "Recall", "AP (%)"], [14, 8, 11, 9, 9])
r = 5
for line in open(os.path.join(EVID, "raw_adapter_released_eval.txt")):
    m = re.match(r"^\|\s*(\w+)\s*\|\s*(\d*)\s*\|\s*(\d*)\s*\|\s*([0-9.]*)\s*\|\s*([0-9.]+)\s*\|", line)
    if m:
        put(ws, r, 1, m.group(1))
        if m.group(2):
            put(ws, r, 2, int(m.group(2))); put(ws, r, 3, int(m.group(3))); put(ws, r, 4, float(m.group(4)), fmt="0.000")
        put(ws, r, 5, 100 * float(m.group(5)), fmt="0.0")
        r += 1

# ------------------------------------------------------------------ Data stats
ws = sheet("Data_stats", "LOD data statistics and quantisation levels",
           "Sources: evidence/lod_intensity_stats.txt, evidence/quant_levels.txt, evidence/quant_illustration.txt.")
header(ws, 4, ["Statistic (200 LOD training images, x = value / 65535)", "Value"], [60, 14])
r = 5
for line in open(os.path.join(EVID, "lod_intensity_stats.txt")):
    m = re.match(r"^(percentile [\d.]+|fraction below [\d.]+|pixels|8-bit code of the median.*?):\s*([\d.]+)$", line.strip())
    if m:
        put(ws, r, 1, m.group(1), BLACK); put(ws, r, 2, float(m.group(2)), fmt="0.0000" if "." in m.group(2) else "#,##0"); r += 1
r += 1
header(ws, r, ["Quantisation levels inside [0, median]", "4 bits", "6 bits", "8 bits"]); r += 1
for line in open(os.path.join(EVID, "quant_levels.txt")):
    m = re.match(r"^(uniform|mu=[\d.]+):\s*(\d+) (\d+) (\d+)$", line.strip())
    if m:
        put(ws, r, 1, m.group(1).replace("mu=", "mu-law, mu = "), BLACK)
        for j in range(3):
            put(ws, r, 2 + j, int(m.group(2 + j)))
        r += 1

# ------------------------------------------------------------------ Published (as reported)
ws = sheet("Published", "LOD numbers reported by other papers: AS REPORTED, under their own protocols, NOT comparable with ours",
           "Sources: the cited papers' tables. RAWild = independent re-run (arXiv 2605.05941, a preprint), mAP@50 converted to percent.")
header(ws, 4, ["Source", "Method", "Detector / backbone", "LOD mAP (%)", "Note"], [26, 34, 24, 13, 60])
pub = [("Dark-ISP paper (ICCV 2025)", "Default ISP", "RetinaNet / ResNet-50", 67.3, ""),
       ("Dark-ISP paper (ICCV 2025)", "RAW-Adapter", "RetinaNet / ResNet-50", 66.2, ""),
       ("Dark-ISP paper (ICCV 2025)", "Dark-ISP", "RetinaNet / ResNet-50", 70.4, "parameter count not stated"),
       ("Dr. RAW paper (NeurIPS 2025)", "Direct RAW [their name for no front end], fully tuned (in1k)", "Swin-T", 67.2, "evaluation includes multi-scale testing"),
       ("Dr. RAW paper (NeurIPS 2025)", "RAW-Adapter, fully tuned", "Swin-T", 62.1, ""),
       ("Dr. RAW paper (NeurIPS 2025)", "Dr. RAW, adapter (in1k)", "Swin-T", 67.8, ""),
       ("Dr. RAW paper (NeurIPS 2025)", "Dr. RAW, fully tuned (in1k)", "Swin-T", 73.8, ""),
       ("Dr. RAW paper (NeurIPS 2025)", "Dr. RAW, adapter (RAW pre-trained)", "Swin-T", 72.1, "code not released (README only, checked 28 Nov 2026)"),
       ("RAWild re-run (preprint)", "RAW-Adapter", "RetinaNet / ResNet-50", 60.8, "mAP@50"),
       ("RAWild re-run (preprint)", "Dark-ISP", "RetinaNet / ResNet-50", 55.6, "mAP@50"),
       ("RAWild re-run (preprint)", "Dr. RAW", "RetinaNet / ResNet-50", 64.1, "mAP@50"),
       ("RAWild re-run (preprint)", "RAW-Adapter", "RetinaNet / Swin-T", 62.9, "mAP@50"),
       ("RAWild re-run (preprint)", "Dark-ISP", "RetinaNet / Swin-T", 63.0, "mAP@50"),
       ("RAWild re-run (preprint)", "Dr. RAW", "RetinaNet / Swin-T", 69.5, "mAP@50"),
       ("Released checkpoint, evaluated by us", "RAW-Adapter (8-bit, epoch 7 of 10)", "RetinaNet / ResNet-50", 59.9,
        "see sheet Released_ckpt")]
for i, row in enumerate(pub):
    for j, v in enumerate(row):
        put(ws, 5 + i, 1 + j, v, BLUE if j == 3 else BLACK, "0.0" if j == 3 else None)

# ------------------------------------------------------------------ Size and cost
ws = sheet("Size_cost", "Trainable front-end parameters and measured cost",
           "Sources: evidence/param_count_muzone.txt, evidence/param_count.txt, evidence/efficiency.json "
           "(RTX 4070 Ti SUPER, 640x480, batch 1).")
header(ws, 4, ["Front end", "Trainable parameters", "Front end alone (ms)", "+ ResNet-50 (ms)", "Train-step peak (MiB)",
               "Parameters vs muZone"], [26, 20, 20, 17, 20, 22])
eff = json.load(open(os.path.join(EVID, "efficiency.json")))["models"]
rows = [("No front end (RAW input)", 0, None, eff["resnet50_plain"]["inference"]["ms"], eff["resnet50_plain"]["train_step"]["peak_mib_above_model"]),
        ("muZone-S (core)", 7, eff["muzone_s_adapter"]["inference"]["ms"], eff["resnet50_muzone_s"]["inference"]["ms"],
         eff["resnet50_muzone_s"]["train_step"]["peak_mib_above_model"]),
        ("muZone (full)", 14841, eff["muzone_adapter"]["inference"]["ms"], eff["resnet50_muzone"]["inference"]["ms"],
         eff["resnet50_muzone"]["train_step"]["peak_mib_above_model"]),
        ("RAW-Adapter", 574581, None, eff["resnet50_raw_adapter"]["inference"]["ms"], eff["resnet50_raw_adapter"]["train_step"]["peak_mib_above_model"]),
        ("Dr. RAW (tunable, as reported)", 11360000, None, None, None)]
for i, (n, pcount, a, b, c) in enumerate(rows):
    r = 5 + i
    put(ws, r, 1, n, BLACK); put(ws, r, 2, pcount, fmt="#,##0")
    for j, v in enumerate((a, b, c)):
        if v is not None:
            put(ws, r, 3 + j, round(v, 2), fmt="0.00" if j < 2 else "#,##0")
    put(ws, r, 6, f'=IF(B{r}=0,"",B{r}/$B$7)', BLACK, '0.0"x"')
put(ws, 11, 1, "Empty cells: not applicable (no separate front end) or not available (Dr. RAW code not released).", GREY)

# ------------------------------------------------------------------ starting values (screening) and entropy-optimal mu
ws = sheet("Start_values", "Choice of muZone's starting values on fold 0 of the TRAINING set (review N5)",
           "Sources: evidence/tune_init_fold0.txt (1-epoch screening, rule fixed in advance) and evidence/entropy_mu.txt.")
header(ws, 4, ["Candidate", "Seed", "Starting values", "Validation mAP"], [22, 7, 60, 15])
r = 5
for line in open(os.path.join(EVID, "tune_init_fold0.txt")):
    m = re.match(r"^(\S+)\s+(\d)\s+(mu .*?)\s+([\d.]+)$", line.strip())
    if m:
        put(ws, r, 1, m.group(1), BLACK); put(ws, r, 2, int(m.group(2))); put(ws, r, 3, m.group(3), BLACK); put(ws, r, 4, float(m.group(4)), fmt="0.00")
        r += 1
    elif line.startswith(("seed noise", "best:", "DECISION")):
        put(ws, r, 1, line.strip(), GREY); r += 1
r += 1
header(ws, r, ["Bits", "Entropy, uniform", "Entropy-optimal mu", "Entropy at that mu", "Entropy at mu = 3.67", "Entropy at mu = 255"]); r += 1
for line in open(os.path.join(EVID, "entropy_mu.txt")):
    f = [x.strip() for x in line.split("|")]
    if len(f) == 7 and f[0].isdigit():
        put(ws, r, 1, int(f[0])); [put(ws, r, 2 + j, float(v), fmt="0.000") for j, v in enumerate([f[1], f[2], f[3], f[5], f[6]])]
        r += 1

# ------------------------------------------------------------------ Swin-T (ImageNet-1k) runs
ws = sheet("Swin_T", "Swin-T backbone (ImageNet-1k), LOD test set, RetinaNet, 16-bit, 12 epochs with step decay, last epoch",
           "For the matched comparison with Dr. RAW's ImageNet-backbone numbers (sheet Published). Source: the run logs.")
header(ws, 4, ["Run", "Front end", "Seed", "mAP (last epoch)"], [36, 14, 7, 16])
r = 5
for d in sorted(glob.glob(os.path.join(RUNS, "*_swin_16bit_test_s*_e12d"))):
    mm = re.match(r"(\w+?)_swin_16bit_test_s(\d+)_e12d$", os.path.basename(d))
    if not mm or not os.path.exists(os.path.join(d, "DONE")):
        continue
    log = open(sorted(glob.glob(os.path.join(d, "2*", "2*.log")))[-1]).read()
    v = re.findall(r"Epoch\(val\) \[12\].*?pascal_voc/mAP: ([0-9.]+)", log)
    put(ws, r, 1, os.path.basename(d), BLACK); put(ws, r, 2, LABEL[mm.group(1)], BLACK); put(ws, r, 3, int(mm.group(2)))
    if v: put(ws, r, 4, round(100 * float(v[-1]), 2), fmt="0.00")
    r += 1

# ------------------------------------------------------------------ declared families with Holm (stats_family.py)
ws = sheet("Families_Holm", "Every declared contrast (PREDECLARED.md): paired difference, 95% CI, p, Holm within its family",
           "Sources: evidence/stats_family.json (family A) and evidence/stats_families_BDFJ.json (B, C, D, E, F, J, K, R), written by "
           "paper_tools/stats_family.py from main_runs.json. diff = a - b on the common seeds (mAP points).")
header(ws, 4, ["Family", "Contrast", "a", "b", "Seeds", "Diff", "CI low", "CI high", "a > b (seeds)", "p (paired)", "Holm", "Welch p", "Final"],
       [8, 24, 34, 34, 10, 8, 8, 8, 12, 10, 8, 9, 7])
fams = [("A", json.load(open(os.path.join(EVID, "stats_family.json"))))]
fams += list(json.load(open(os.path.join(EVID, "stats_families_BDFJ.json"))).items())
r = 5
for name, fam in fams:
    for c in fam["contrasts"]:
        put(ws, r, 1, name, BLACK); put(ws, r, 2, c["tag"], BLACK); put(ws, r, 3, c["a"], BLACK); put(ws, r, 4, c["b"], BLACK)
        put(ws, r, 5, ",".join(map(str, c["seeds"])))
        for j, v in enumerate((c["diff"], c["ci"][0], c["ci"][1])):
            put(ws, r, 6 + j, round(v, 2), fmt="+0.00;-0.00;0.00")
        put(ws, r, 9, f'{c["pos"]}/{c["n"]}')
        put(ws, r, 10, round(c["p"], 4), fmt="0.0000"); put(ws, r, 11, round(c["holm"], 4), fmt="0.0000")
        put(ws, r, 12, round(c["welch_p"], 4), fmt="0.0000"); put(ws, r, 13, "yes" if fam.get("final", True) else "interim", BLACK)
        r += 1
sens = os.path.join(EVID, "stats_sensitivity.txt")
if os.path.exists(sens):
    r += 1; put(ws, r, 1, "Sensitivity checks (not declared tests): evidence/stats_sensitivity.txt", Font(name=F, size=11, bold=True)); r += 1
    for line in open(sens):
        if not line.startswith("#"):
            put(ws, r, 1, line.rstrip(), BLACK); r += 1

# ------------------------------------------------------------------ every other configuration (rate, PASCAL, frozen, recipes, codec)
ws = sheet("Other_runs", "Every configuration besides the LOD main runs (12 epochs; RAW-Adapter's own recipe 7): per-seed last-epoch mAP",
           "Source: evidence/main_runs.json (paper_tools/collect.py over runs_main). Mean / Std / CI are formulas over the seed columns.")
header(ws, 4, ["Configuration", "Epochs", "n", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4", "Mean", "Std", "95% CI (+/-)"],
       [40, 8, 5, 9, 9, 9, 9, 9, 9, 8, 12])
main4 = {f"{m}_16bit" for m in ("direct", "raw_adapter", "muzone_s", "muzone")}
best = {}
for row in json.load(open(os.path.join(EVID, "main_runs.json")))["rows"]:
    if row["method"] in main4 or row["epochs"] < 7:
        continue
    if row["method"] not in best or row["epochs"] > best[row["method"]]["epochs"]:
        best[row["method"]] = row
r = 5
for meth in sorted(best):
    row = best[meth]
    put(ws, r, 1, meth, BLACK); put(ws, r, 2, row["epochs"])
    for sd, v in zip(row["seeds"], row["map"]):
        if sd <= 4:
            put(ws, r, 4 + sd, round(v, 2), fmt="0.00")
    put(ws, r, 3, f"=COUNT(D{r}:H{r})", BLACK)
    put(ws, r, 9, f'=IF(C{r}=0,"",AVERAGE(D{r}:H{r}))', BLACK, "0.00")
    put(ws, r, 10, f'=IF(C{r}<2,"",STDEV(D{r}:H{r}))', BLACK, "0.00")
    put(ws, r, 11, f'=IF(C{r}<2,"",TINV(0.05,C{r}-1)*J{r}/SQRT(C{r}))', BLACK, "0.00")
    r += 1

wb.save(OUT)
print("saved", OUT, "| main runs:", len(runs))
