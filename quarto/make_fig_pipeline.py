"""Figure 1: overview of the three data pipelines (drawn in code so the numbers can be checked against the data)."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
TEAL, NAVY, GOLD = "#1f8a7a", "#1d2a4d", "#e0a030"

fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")

def box(x, y, text, color, w=17.5, h=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.6", fc="white", ec=color, lw=2.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6, linespacing=1.35)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color="#555b6e", lw=1.3))

def row(y, color, texts, title):
    ax.text(0.5, y + 14.2, title, fontsize=10.5, fontweight="bold", color=color, va="bottom")
    xs = [0.5 + i * 20 for i in range(len(texts))]
    for x, t in zip(xs, texts): box(x, y, t, color)
    for x in xs[:-1]: arrow(x + 18.2, y + 5.5, x + 19.8, y + 5.5)

row(46, TEAL, ["115 prompts\n13 categories", "3 engines × 5 runs\n(live search)", "Raw responses\nretrieval URLs,\ncitation URLs, answer", "Clean URLs\nlowercase, strip\nscheme / www", "Compare runs\nJaccard, RBO\n10 run-pairs / prompt"],
    "Test 1: live-search stability")
row(24, NAVY, ["Item pool\n44 web pages (long)\n9 CRM products (short)", "63 compositions\n(42 long + 21 short)\nbase + leave-one-out", "Collect\n3,780 rankings (20 per\ncomposition and engine)\n3,780 pairwise calls", "Fit worths\nPlackett-Luce per\ncomposition"],
    "Test 2: controlled document queues (no search); long-task pages come from Test 1 results")
box(80.5, 35.2, "IIA test\npermutation null", GOLD, h=8.5); box(80.5, 24.3, "Transitivity\npooled cycle test", GOLD, h=8.5)
arrow(78.4, 29.5, 80.2, 38.5); arrow(78.4, 29.5, 80.2, 27.5)
row(2, GOLD, ["Label pages\n28 listicle, 16 vendor\nrank score of 26 pages", "Edit 12 pages\ntitle, recommendation,\nstatistic + placebos", "Collect judgments\n9,720 pairwise calls\n2,160 six-page rankings", "Effect vs placebo\npage bootstrap CI\nsign-flip test"],
    "Test 3: page features and controlled edits (documents supplied in the prompt); 12 of the 44 long-task pages")
fig.savefig(os.path.join(HERE, "figures", "fig1_pipeline.png"), dpi=200, bbox_inches="tight", facecolor="white")
print("wrote figures/fig1_pipeline.png")
