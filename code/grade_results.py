import csv
from collections import defaultdict
from pathlib import Path

here = Path(__file__).parent.parent / "data" / "processed"
grades = {r["id"]: r["grade"].strip() for r in csv.DictReader(open(here / "grading.csv", encoding="utf-8-sig"))}
key = list(csv.DictReader(open(here / "grading_key.csv", encoding="utf-8")))
missing = [r["id"] for r in key if grades[r["id"]] == ""]
if missing:
    raise SystemExit(f"{len(missing)} rows have no grade, first ids: {missing[:10]}")

methods = ["closed_book", "page_tfidf", "page_bge", "small2big_tfidf", "small2big_bge", "section_tfidf", "section_bge", "gold"]
cells = defaultdict(list)
for r in key:
    g = float(grades[r["id"]])
    cells[r["method"], r["model"], "all"].append(g)
    if r["evidence_in_context"]:
        cells[r["method"], r["model"], "in" if r["evidence_in_context"] == "True" else "out"].append(g)
        cells["rag", r["model"], "in" if r["evidence_in_context"] == "True" else "out"].append(g)


def fmt(xs):
    return f"{sum(xs):g}/{len(xs)} ({sum(xs) / len(xs):.0%})" if xs else "-"


rows = []
for m in methods:
    rows.append([m] + [fmt(cells[m, size, part]) for size in ["1.5b", "7b"] for part in ["all", "in", "out"]])
rows.append(["all RAG"] + [fmt(cells["rag", size, part]) if part != "all" else "" for size in ["1.5b", "7b"] for part in ["all", "in", "out"]])

header = ["method", "1.5b all", "1.5b evidence in", "1.5b evidence out", "7b all", "7b evidence in", "7b evidence out"]
with open(here / "grading_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
print("| " + " | ".join(header) + " |")
print("|" + "---|" * len(header))
for r in rows:
    print("| " + " | ".join(r) + " |")
