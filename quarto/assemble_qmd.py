"""Turn the proofread report text (markdown export of the Claude Doc) into report.qmd.

* computed tables and figures are replaced by embeds of the notebook cells that produce them
* their captions are saved to captions.json so the notebook cells carry the final wording
* static tables (design tables, limitations) stay as markdown tables with Quarto captions
* "Table N" / "Figure N" in the text become Quarto cross-references
Usage: python assemble_qmd.py report_text.md
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "report_text.md"), encoding="utf8").read()

COMPUTED_T = {2: ("tbl-test1-desc", "test1"), 4: ("tbl-rankdesc", "test2"), 5: ("tbl-pairdesc", "test2"), 7: ("tbl-stab", "test1"), 8: ("tbl-iia", "test2"),
              9: ("tbl-trans", "test2"), 10: ("tbl-summary", "test2"), 11: ("tbl-features", "test3"), 12: ("tbl-edits", "test3"), 13: ("tbl-rank", "test3")}
STATIC_T = {1: "tbl-engines", 3: "tbl-pages", 6: "tbl-t3desc", 14: "tbl-limits"}
COMPUTED_F = {2: ("fig-stab", "test1"), 3: ("fig-iia", "test2"), 4: ("fig-trans", "test2"), 5: ("fig-edits", "test3")}
LABEL_T = {n: v[0] for n, v in COMPUTED_T.items()} | STATIC_T
LABEL_F = {1: "fig-pipeline"} | {n: v[0] for n, v in COMPUTED_F.items()}

RBO = r"""$$
\mathrm{RBO}_p(S,T)=\frac{\sum_{d=1}^{k}(1-p)\,p^{\,d-1}A_d}{\sum_{d=1}^{k}(1-p)\,p^{\,d-1}},\qquad A_d=\frac{|S_{1:d}\cap T_{1:d}|}{d},\quad k=\min(|S|,|T|).
$$"""

lines = src.split("\n")
# front matter from the title line
title = re.sub(r"^#\s*", "", lines[0]).strip()
body = lines[1:]
while body and not body[0].startswith("## "): body = body[1:]   # drop the byline lines; they go to the front matter

out, captions, i, in_code = [], {}, 0, False
def xref(text):
    text = re.sub(r"\bTable (\d+)\b", lambda m: f"@{LABEL_T[int(m[1])]}" if int(m[1]) in LABEL_T else m[0], text)
    return re.sub(r"\bFigure (\d+)\b", lambda m: f"@{LABEL_F[int(m[1])]}" if int(m[1]) in LABEL_F else m[0], text)
def esc(text): return text.replace("$", r"\$")

while i < len(body):
    ln = body[i]
    if ln.startswith("```"): in_code = not in_code; out.append(ln); i += 1; continue
    if in_code: out.append(ln); i += 1; continue
    if ln.startswith("RBO_p(S, T)"): out.append(RBO); i += 1; continue
    m = re.match(r"\*\*Table (\d+)\.\*\* (.*)", ln)
    if m:
        n, cap = int(m[1]), m[2].strip(); i += 1
        while i < len(body) and not body[i].strip(): i += 1
        tbl = []
        while i < len(body) and body[i].startswith("|"): tbl.append(body[i]); i += 1
        if n in COMPUTED_T:
            lab, nb = COMPUTED_T[n]; captions[lab] = cap
            out += [f"{{{{< embed _nb/{nb}.ipynb#{lab} >}}}}", ""]
        else:
            out += tbl + ["", f": {esc(cap)} {{#{STATIC_T[n]}}}", ""]
        continue
    m = re.match(r"\*\*Figure (\d+)\.\*\* (.*)", ln)
    if m:
        n, cap = int(m[1]), m[2].strip()
        if n == 1: out += [f"![{esc(cap)}](figures/fig1_pipeline.png){{#fig-pipeline}}", ""]
        else:
            lab, nb = COMPUTED_F[n]; captions[lab] = cap; out += [f"{{{{< embed _nb/{nb}.ipynb#{lab} >}}}}", ""]
        i += 1; continue
    out.append(xref(esc(ln))); i += 1

json.dump(captions, open(os.path.join(HERE, "captions.json"), "w"), ensure_ascii=False, indent=1)
front = f'''---
title: "{title}"
subtitle: "DATA 698 Capstone Final Report"
author:
  - name: Mehreen Ali Gillani
    affiliation: "Supervised by Professor George Hagstrom"
date: today
format:
  html:
    toc: true
    toc-depth: 3
    number-sections: false
    embed-resources: true
    code-fold: false
  typst:
    papersize: us-letter
    margin: {{x: 1in, y: 1in}}
    toc: false
    fontsize: 10.5pt
  docx:
    toc: false
---

'''
open(os.path.join(HERE, "report.qmd"), "w", encoding="utf8").write(front + "\n".join(out).rstrip() + "\n")
print("wrote report.qmd;", len(captions), "captions;", "static tables:", sum(1 for _ in re.finditer(r"#tbl-(engines|pages|t3desc|limits)", "\n".join(out))))
