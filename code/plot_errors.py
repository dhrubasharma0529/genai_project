import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

data = Path(__file__).parent.parent / "data" / "processed"
cats = [
    ("Correct", "#5d1a8b", "white"),
    ("Partly correct", "#b9a3cc", "black"),
    ("Wrong, evidence in context", "#555555", "white"),
    ("Wrong, evidence not in context", "#d0d0d0", "black"),
]
models = {"7b": "Qwen2.5-7B", "1.5b": "Qwen2.5-1.5B"}

grades = {r["id"]: float(r["grade"]) for r in csv.DictReader(open(data / "grading.csv", encoding="utf-8-sig"))}
counts = {m: Counter() for m in models}
for r in csv.DictReader(open(data / "grading_key.csv", encoding="utf-8")):
    if not r["evidence_in_context"]:
        continue
    g = grades[r["id"]]
    if g == 1:
        cat = 0
    elif g == 0.5:
        cat = 1
    else:
        cat = 2 if r["evidence_in_context"] == "True" else 3
    counts[r["model"]][cat] += 1

fig, ax = plt.subplots(figsize=(7.4, 1.9), dpi=300)
total = max(sum(c.values()) for c in counts.values())
for i, (model, label) in enumerate(models.items()):
    left = 0
    for k, (_, color, text) in enumerate(cats):
        v = counts[model][k]
        ax.barh(i, v, left=left, color=color, height=0.55)
        if v:
            ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=8, color=text)
        left += v
ax.set_yticks(range(len(models)), list(models.values()))
ax.set_xlim(0, total)
ax.set_xlabel(f"RAG answers (6 pipelines × 20 questions = {total} per model)", fontsize=8, color="#555555")
ax.tick_params(labelsize=8, colors="#555555")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in cats], [n for n, _, _ in cats], ncol=4, fontsize=7,
          frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1)
fig.savefig(data / "error_patterns.png", bbox_inches="tight", facecolor="white")
print(data / "error_patterns.png", {models[m]: [counts[m][k] for k in range(4)] for m in models})
