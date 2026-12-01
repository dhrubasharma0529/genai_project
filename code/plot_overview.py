import csv
from pathlib import Path

import matplotlib.pyplot as plt

data = Path(__file__).parent.parent / "data" / "processed"
methods = {
    "closed\nbook": "results_closed_book_{}_t0.0_s0_scores.csv",
    "page\ntfidf": "results_rag_{}_page_tfidf_w32768_t0.0_s0_scores.csv",
    "page\nbge": "results_rag_{}_page_bge_w32768_t0.0_s0_scores.csv",
    "s2b\ntfidf": "results_rag_{}_small2big_tfidf_w32768_t0.0_s0_scores.csv",
    "s2b\nbge": "results_rag_{}_small2big_bge_w32768_t0.0_s0_scores.csv",
    "section\ntfidf": "results_rag_{}_section_tfidf_w32768_t0.0_s0_scores.csv",
    "section\nbge": "results_rag_{}_section_bge_w32768_t0.0_s0_scores.csv",
}
models = {"qwen2.5-1.5b": "#b5b5b5", "qwen2.5-7b": "#257de0"}
ink2, axis = "#666666", "#c2c2c2"


def rows(pattern, model):
    return list(csv.DictReader(open(data / pattern.format(model), encoding="utf-8")))


def style(ax, top, title):
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xticks(range(len(methods)), list(methods))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=ink2, labelsize=8)


fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(9, 9), dpi=150)
width = 0.36

for j, pattern in enumerate(methods.values()):
    r = rows(pattern, "qwen2.5-7b")
    if "evidence_recall" in r[0]:
        v = sum(x["evidence_recall"] == "1.0" for x in r)
        a0.bar(j, v, 0.5, color="#8a8a8a")
        a0.text(j, v + 0.3, str(v), ha="center", va="bottom", fontsize=8, color=ink2)
    else:
        a0.text(j, 0.3, "–", ha="center", va="bottom", fontsize=8, color=ink2)

for i, (model, color) in enumerate(models.items()):
    xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(methods))]
    runs = [rows(p, model) for p in methods.values()]
    f1 = [sum(float(x["f1"]) for x in r) / len(r) for r in runs]
    nm = [sum(x["number_match"] == "True" for x in r) for r in runs]
    a1.bar(xs, f1, width, color=color, label=model)
    a2.bar(xs, nm, width, color=color)
    for x, v, n in zip(xs, f1, nm):
        a1.text(x, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=ink2)
        a2.text(x, n + 0.1, str(n), ha="center", va="bottom", fontsize=7, color=ink2)

style(a0, 20, "Questions with all evidence in context, of 20")
style(a1, 0.4, "Token F1, mean of 20")
style(a2, 7, "Number match, of 7")
a1.legend(frameon=False, labelcolor=ink2, loc="upper right", fontsize=8, ncol=2)
fig.suptitle("All methods at T = 0 (32,768 window) · qwen2.5-1.5b vs qwen2.5-7b", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
out = data / "overview_1.5b_vs_7b.png"
fig.savefig(out)
print(out)
