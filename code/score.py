import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

data = Path(__file__).parent.parent / "data" / "processed"
results_path = Path(sys.argv[1])
questions = {r["financebench_id"]: r for r in map(json.loads, open(data / "questions_20.jsonl", encoding="utf-8"))}

NUM = r"-?\d+(?:\.\d+)?"


def tokens(text):
    text = text.lower().replace(",", "").replace("$", "")
    out = []
    for t in re.findall(NUM + r"|[a-z]+", text):
        if re.fullmatch(NUM, t):
            t = f"{float(t):g}"
        if t not in {"a", "an", "the"}:
            out.append(t)
    return out


def prf(pred, gold):
    p, g = tokens(pred), tokens(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    precision, recall = common / len(p), common / len(g)
    return precision, recall, 2 * precision * recall / (precision + recall)


def number_match(pred, gold):
    g = re.findall(NUM, gold.replace(",", ""))
    if not g:
        return None
    g = float(g[0])
    return any(abs(float(x) - g) <= max(abs(g) * 0.01, 0.01) for x in re.findall(NUM, pred.replace(",", "")))


def final_answer(text):
    found = re.findall(r"answer:\s*(.+)", text, flags=re.IGNORECASE)
    return found[-1] if found else None


rows = []
for r in map(json.loads, open(results_path, encoding="utf-8")):
    qtype = questions[r["financebench_id"]]["question_type"]
    final = final_answer(r["model_answer"])
    pred = final if final is not None else r["model_answer"]
    p, rc, f = prf(pred, r["gold_answer"])
    nm = number_match(pred, r["gold_answer"]) if qtype == "metrics-generated" else None
    rows.append({"financebench_id": r["financebench_id"], "question_type": qtype, "precision": round(p, 3), "recall": round(rc, 3), "f1": round(f, 3), "number_match": nm, "answer_line": final is not None})
    if "evidence_pages" in r:
        found = sum(p in r["context_pages"] for p in r["evidence_pages"])
        rows[-1]["evidence_recall"] = round(found / len(r["evidence_pages"]), 3)
        rows[-1]["evidence_ranks"] = r["evidence_ranks"]

with open(results_path.with_name(results_path.stem + "_scores.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"{'type':<20}{'n':>4}{'precision':>11}{'recall':>8}{'f1':>7}{'num_match':>11}")
for t in ["metrics-generated", "domain-relevant", "novel-generated", "all"]:
    s = [r for r in rows if t in (r["question_type"], "all")]
    avg = lambda k: sum(r[k] for r in s) / len(s)
    nm = [r["number_match"] for r in s if r["number_match"] is not None]
    nm_txt = f"{sum(nm)}/{len(nm)}" if nm else "-"
    print(f"{t:<20}{len(s):>4}{avg('precision'):>11.3f}{avg('recall'):>8.3f}{avg('f1'):>7.3f}{nm_txt:>11}")
print(f"missing 'Answer:' line: {sum(not r['answer_line'] for r in rows)}/{len(rows)}")
if "evidence_recall" in rows[0]:
    print(f"evidence recall (evidence pages inside context): {sum(r['evidence_recall'] for r in rows) / len(rows):.3f}")
    print(f"questions with all evidence in context: {sum(r['evidence_recall'] == 1 for r in rows)}/{len(rows)}")
