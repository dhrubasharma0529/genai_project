import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

data = Path(__file__).parent.parent / "data" / "processed"
methods = {
    "closed_book": ("Closed-book", "closed\nbook"),
    "page_tfidf": ("RAG page + TF-IDF", "page\ntfidf"),
    "page_bge": ("RAG page + bge-m3", "page\nbge"),
    "small2big_tfidf": ("RAG small-to-big + TF-IDF", "s2b\ntfidf"),
    "small2big_bge": ("RAG small-to-big + bge-m3", "s2b\nbge"),
    "section_tfidf": ("RAG section + TF-IDF", "section\ntfidf"),
    "section_bge": ("RAG section + bge-m3", "section\nbge"),
    "gold": ("Gold evidence (upper bound)", "gold\nevidence"),
}
models = {"1.5b": "#b5b5b5", "7b": "#257de0"}
types = [("All", None), ("Metrics", "metrics-generated"), ("Domain", "domain-relevant"), ("Novel", "novel-generated")]
ink2, axis = "#666666", "#c2c2c2"

grades = {r["id"]: float(r["grade"]) for r in csv.DictReader(open(data / "grading.csv", encoding="utf-8-sig"))}
qtype = {q["financebench_id"]: q["question_type"] for q in map(json.loads, open(data / "questions_20.jsonl", encoding="utf-8"))}
cells = defaultdict(list)
for r in csv.DictReader(open(data / "grading_key.csv", encoding="utf-8")):
    g = grades[r["id"]]
    cells[r["method"], r["model"], None].append(g)
    cells[r["method"], r["model"], qtype[r["financebench_id"]]].append(g)
    if r["evidence_in_context"]:
        cells["rag", r["model"], r["evidence_in_context"]].append(g)


def pct(xs):
    return 100 * sum(xs) / len(xs)


def style(ax, labels, title):
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_title(title, loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=ink2, labelsize=8)


def bars(ax, groups, values):
    width = 0.36
    for i, (model, color) in enumerate(models.items()):
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(groups))]
        vals = [values(g, model) for g in groups]
        ax.bar(xs, vals, width, color=color, label=f"qwen2.5-{model}")
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=ink2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(data / name)
    print(data / name)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, gridspec_kw={"width_ratios": [3.5, 1]})
bars(a1, list(methods), lambda m, s: pct(cells[m, s, None]))
style(a1, [v[1] for v in methods.values()], "Manual grade, % of 20")
a1.legend(frameon=False, labelcolor=ink2, loc="upper left", fontsize=8, ncol=2)
bars(a2, ["True", "False"], lambda e, s: pct(cells["rag", s, e]))
style(a2, ["evidence\nin context", "evidence\nnot in"], "All RAG runs, %")
fig.suptitle("Manual grade at T = 0 · qwen2.5-1.5b vs qwen2.5-7b", x=0.01, ha="left", fontsize=11)
save(fig, "grades_overview_1.5b_vs_7b.png")
plt.close(fig)

for key, (title, _) in methods.items():
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    bars(ax, [t for _, t in types], lambda t, s: pct(cells[key, s, t]))
    style(ax, [n for n, _ in types], "Manual grade by question type, %")
    ax.legend(frameon=False, labelcolor=ink2, loc="upper right", fontsize=8)
    fig.suptitle(f"{title} (T = 0) · qwen2.5-1.5b vs qwen2.5-7b", x=0.01, ha="left", fontsize=11)
    save(fig, f"grades_{key}_1.5b_vs_7b.png")
    plt.close(fig)
