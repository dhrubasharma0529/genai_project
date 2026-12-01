import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

data = Path(__file__).parent.parent / "data" / "processed"
methods = {
    "page_tfidf": "page\ntfidf",
    "page_bge": "page\nbge",
    "small2big_tfidf": "s2b\ntfidf",
    "small2big_bge": "s2b\nbge",
    "section_tfidf": "section\ntfidf",
    "section_bge": "section\nbge",
    "gold": "gold\nevidence",
}
models = {"1.5b": "#b5b5b5", "7b": "#257de0"}
ink2, axis = "#666666", "#c2c2c2"

grades = {r["id"]: float(r["grade"]) for r in csv.DictReader(open(data / "grading.csv", encoding="utf-8-sig"))}
cells = defaultdict(list)
for r in csv.DictReader(open(data / "grading_key.csv", encoding="utf-8")):
    cells[r["method"], r["model"]].append(grades[r["id"]])


def pct(method, model):
    xs = cells[method, model]
    return 100 * sum(xs) / len(xs)


fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
ax.axhline(0, color=axis, lw=1)
for model, color in models.items():
    base = pct("closed_book", model)
    gains = [pct(m, model) - base for m in methods]
    ax.plot(range(len(methods)), gains, color=color, lw=2, marker="o", ms=8, label=f"qwen2.5-{model} (closed-book {base:.0f}%)")
    above = model == "7b"
    for x, g in enumerate(gains):
        ax.text(x, g + (2 if above else -2), f"{g:+g}", ha="center", va="bottom" if above else "top", fontsize=7, color=ink2)
ax.set_xticks(range(len(methods)), list(methods.values()))
ax.set_xlim(-0.4, len(methods) - 0.6)
ax.set_ylim(-8, 55)
ax.set_ylabel("points over closed-book", color=ink2, fontsize=8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(axis)
ax.tick_params(colors=ink2, labelsize=8)
ax.legend(frameon=False, labelcolor=ink2, loc="upper left", fontsize=8)
fig.suptitle("Manual grade gain over closed-book at T = 0 · qwen2.5-1.5b vs qwen2.5-7b", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(data / "gain_1.5b_vs_7b.png")
print(data / "gain_1.5b_vs_7b.png")
