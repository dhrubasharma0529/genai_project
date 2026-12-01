import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

data = Path(__file__).parent.parent / "data" / "processed"
titles = {
    "page_bge": "RAG page + bge-m3",
    "small2big_tfidf": "RAG small-to-big + TF-IDF",
    "small2big_bge": "RAG small-to-big + bge-m3",
    "section_tfidf": "RAG section + TF-IDF",
    "section_bge": "RAG section + bge-m3",
}
models = {"qwen2.5-1.5b": "#b5b5b5", "qwen2.5-7b": "#257de0"}
types = [("All", None), ("Metrics", "metrics-generated"), ("Domain", "domain-relevant"), ("Novel", "novel-generated")]
ink2, axis = "#666666", "#c2c2c2"


def style(ax, top):
    ax.set_ylim(0, top)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=ink2)


setup = sys.argv[1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150, gridspec_kw={"width_ratios": [3, 1]})
width = 0.36

for i, (model, color) in enumerate(models.items()):
    rows = list(csv.DictReader(open(data / f"results_rag_{model}_{setup}_w32768_t0.0_s0_scores.csv", encoding="utf-8")))
    f1 = []
    for _, t in types:
        s = [r for r in rows if t in (None, r["question_type"])]
        f1.append(sum(float(r["f1"]) for r in s) / len(s))
    xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(types))]
    a1.bar(xs, f1, width, color=color, label=model)
    for x, v in zip(xs, f1):
        a1.text(x, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=ink2)
    nm = sum(r["number_match"] == "True" for r in rows)
    a2.bar(i, nm, 0.7, color=color)
    a2.text(i, nm + 0.1, str(nm), ha="center", va="bottom", fontsize=8, color=ink2)

a1.set_xticks(range(len(types)), [t for t, _ in types])
a1.set_title("Token F1 by question type", loc="left", fontsize=10)
style(a1, 0.4)
a1.legend(frameon=False, labelcolor=ink2, loc="upper right", fontsize=8)
a2.set_xticks([0, 1], ["1.5B", "7B"])
a2.set_title("Number match, of 7", loc="left", fontsize=10)
style(a2, 7)
fig.suptitle(f"{titles[setup]} (32,768 window, T = 0) · qwen2.5-1.5b vs qwen2.5-7b", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
out = data / f"{setup}_1.5b_vs_7b.png"
fig.savefig(out)
print(out)
