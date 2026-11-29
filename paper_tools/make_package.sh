#!/usr/bin/env bash
# Supervisor package: rebuild everything from the logs/evidence and collect it in paper_hyper_isp/supervisor_package_v<VERSION>/.
#   bash paper_tools/make_package.sh 2.0
set -euo pipefail
V="${1:?version}"
TOOLS="$(cd "$(dirname "$0")" && pwd)"; CODE="$(dirname "$TOOLS")"; PAPER="$(dirname "$CODE")/paper_hyper_isp"; REV="$PAPER/revision"
PY=~/miniconda3/envs/openmmlab/bin/python
XLSX_SKILL=/home/basem/.claude/skills/synced/37bceb2d-1f0b-4cb3-865a-c56c7c2a62a1_c246ed22-6679-4774-933c-be8433368e1b/xlsx
OUT="$PAPER/supervisor_package_v$V"
mkdir -p "$OUT"

cd "$CODE" && $PY -I paper_tools/collect.py --runs paper_tools/runs_main --out main_runs > /dev/null
if [ -z "${SKIP_SUPP:-}" ] && ls "$TOOLS"/runs_main/*_e12d/DONE >/dev/null 2>&1; then              # only once a 12-epoch run exists (else keep the seed-0 6-epoch figures)
  cd "$CODE/mmdetection_github" && nice -n 15 $PY ../paper_tools/make_supp.py --seed 0 2>&1 | grep -E "^models|no finished" || true
fi
cd "$REV" && python3 make_tables.py > /dev/null
nice python3 preview/build_preview.py --supervisor | tail -1
mkdir -p supp_build
nice pdflatex -interaction=nonstopmode -halt-on-error -output-directory supp_build supplementary.tex > /dev/null
(cd supp_build && BIBINPUTS=.. bibtex supplementary > /dev/null 2>&1 || true)
nice pdflatex -interaction=nonstopmode -halt-on-error -output-directory supp_build supplementary.tex > /dev/null
nice pdflatex -interaction=nonstopmode -halt-on-error -output-directory supp_build supplementary.tex > /dev/null
mkdir -p preview/titlepage_build && (cd preview/titlepage_build && pdflatex -interaction=nonstopmode ../../titlepage.tex > /dev/null)

cp "$REV/preview/supervisor_draft.pdf" "$OUT/muZone_manuscript_draft_v$V.pdf"
cp "$REV/supp_build/supplementary.pdf" "$OUT/muZone_supplementary_v$V.pdf"
cp "$REV/preview/titlepage_build/titlepage.pdf" "$OUT/muZone_titlepage_v$V.pdf"
$PY "$TOOLS/make_workbook.py" "$OUT/muZone_results_v$V.xlsx" > /dev/null
(cd "$XLSX_SKILL" && python3 scripts/recalc.py "$OUT/muZone_results_v$V.xlsx" 60) | tr -d '\n' | grep -o '"status": "[a-z_]*".*"total_errors": [0-9]*'
echo "package: $OUT"; ls -la "$OUT"
