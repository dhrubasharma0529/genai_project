import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

scores_path = Path(sys.argv[1])
rows = list(csv.DictReader(open(scores_path, encoding="utf-8")))
meta = json.loads(open(scores_path.with_name(scores_path.name.replace("_scores.csv", ".jsonl")), encoding="utf-8").readline())
model = meta.get("model", "qwen2.5-1.5b")
if "chunker" in meta:
    title = f"{model} · RAG · chunking: {meta['chunker']} · retriever: {meta['retriever']}\n{meta['window']}-token window · temperature {meta['temperature']}"
else:
    title = f"{model} · Closed-book (no retrieval)\ntemperature {meta.get('temperature', 0.0)}"

color, ink2, axis = "#257de0", "#666666", "#c2c2c2"
markers = {"metrics-generated": "o", "domain-relevant": "s", "novel-generated": "^"}

fig, ax = plt.subplots(figsize=(6, 5), dpi=150)

for name, marker in markers.items():
    pts = [(float(r["precision"]), float(r["recall"])) for r in rows if r["question_type"] == name]
    ax.scatter(*zip(*pts), s=50, marker=marker, facecolor="none", edgecolor=color, linewidth=1.5, label=name)

zeros = sum(1 for r in rows if float(r["precision"]) == 0 and float(r["recall"]) == 0)
ax.annotate(f"{zeros} questions at 0, 0", xy=(0, 0), xytext=(0.035, 0), va="center", color=ink2, fontsize=9)

ax.set_xlim(-0.02, 1.04)
ax.set_ylim(-0.02, 1.04)
ax.set_xlabel("Precision", color=ink2)
ax.set_ylabel("Recall", color=ink2)
ax.set_title(title, loc="left", fontsize=11)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(axis)
ax.tick_params(colors=ink2)
ax.legend(frameon=False, labelcolor=ink2)

fig.tight_layout()
out = scores_path.with_name(scores_path.stem.replace("_scores", "") + "_scatter.png")
fig.savefig(out)
print(out)
