#!/usr/bin/env bash
# Rebuild the whole report from the stored data:  bash quarto/run_report.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")"
python make_fig_pipeline.py                     # Figure 1
python build_report_notebooks.py                # labelled copies of the three results notebooks -> _nb/
for n in test1 test2 test3; do                  # run them: every table and figure is recomputed from the data files
  jupyter nbconvert --to notebook --execute _nb/$n.ipynb --inplace --ExecutePreprocessor.timeout=1800
done
quarto render report.qmd --to html,typst,docx   # report.html, report.pdf, report.docx
