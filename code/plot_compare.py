import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

data = Path(__file__).parent.parent / "data" / "processed"
temps = ["0.0", "0.5", "1.0"]
methods = {
    "closed_book": ("Closed-book", "results_closed_book_{}_t{}_s0_scores.csv"),
    "rag_tfidf": ("RAG page + TF-IDF (32,768 window)", "results_rag_{}_page_tfidf_w32768_t{}_s0_scores.csv"),
}
models = {"qwen2.5-1.5b": "#b5b5b5", "qwen2.5-7b": "#257de0"}
metrics = [("Token F1, mean of 20", 0.4, "{:.2f}"), ("Number match, of 7", 7, "{:d}")]
ink2, axis = "#666666", "#c2c2c2"


def load(path):
    rows = list(csv.DictReader(open(data / path, encoding="utf-8")))
    return sum(float(r["f1"]) for r in rows) / len(rows), sum(r["number_match"] == "True" for r in rows)


key = sys.argv[1]
title, pattern = methods[key]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
width = 0.36

for r, (ax, (label, top, fmt)) in enumerate(zip(axes, metrics)):
    for i, (model, color) in enumerate(models.items()):
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(temps))]
        vals = [load(pattern.format(model, t))[r] for t in temps]
        ax.bar(xs, vals, width, color=color, label=model)
        for x, v in zip(xs, vals):
            ax.text(x, v + top * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=8, color=ink2)
    ax.set_xticks(range(len(temps)), [f"T = {float(t):g}" for t in temps])
    ax.set_ylim(0, top)
    ax.set_title(label, loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=ink2)

axes[0].legend(frameon=False, labelcolor=ink2, loc="upper left", fontsize=8)
fig.suptitle(f"{title} · qwen2.5-1.5b vs qwen2.5-7b", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
out = data / f"{key}_1.5b_vs_7b.png"
fig.savefig(out)
print(out)
