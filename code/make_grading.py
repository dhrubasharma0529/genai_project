import csv
import json
import random
import re
from pathlib import Path

here = Path(__file__).parent.parent / "data" / "processed"
METHODS = {
    "closed_book": "results_closed_book_qwen2.5-{m}_t0.0_s0.jsonl",
    "page_tfidf": "results_rag_qwen2.5-{m}_page_tfidf_w32768_t0.0_s0.jsonl",
    "page_bge": "results_rag_qwen2.5-{m}_page_bge_w32768_t0.0_s0.jsonl",
    "small2big_tfidf": "results_rag_qwen2.5-{m}_small2big_tfidf_w32768_t0.0_s0.jsonl",
    "small2big_bge": "results_rag_qwen2.5-{m}_small2big_bge_w32768_t0.0_s0.jsonl",
    "section_tfidf": "results_rag_qwen2.5-{m}_section_tfidf_w32768_t0.0_s0.jsonl",
    "section_bge": "results_rag_qwen2.5-{m}_section_bge_w32768_t0.0_s0.jsonl",
    "gold": "results_gold_qwen2.5-{m}_t0.0_s0.jsonl",
}
MODELS = ["1.5b", "7b"]


def final_answer(text):
    found = re.findall(r"answer:\s*(.+)", text, flags=re.IGNORECASE)
    return found[-1] if found else ""


suggestions = {}
if (here / "grading_suggestions.csv").exists():
    for s in csv.DictReader(open(here / "grading_suggestions.csv", encoding="utf-8")):
        suggestions[s["financebench_id"], s["model"], s["method"]] = (s["grade"], s["note"])

done = {}
if (here / "grading.csv").exists() and (here / "grading_key.csv").exists():
    entered = {r["id"]: r["grade"] for r in csv.DictReader(open(here / "grading.csv", encoding="utf-8-sig"))}
    for k in csv.DictReader(open(here / "grading_key.csv", encoding="utf-8")):
        done[k["financebench_id"], k["model"], k["method"]] = entered.get(k["id"], "")

questions = [json.loads(l) for l in open(here / "questions_20.jsonl", encoding="utf-8")]
order = [q["financebench_id"] for q in questions]
qtype = {q["financebench_id"]: q["question_type"] for q in questions}

items = []
for method, pattern in METHODS.items():
    for m in MODELS:
        for r in map(json.loads, open(here / pattern.format(m=m), encoding="utf-8")):
            r["method"], r["size"] = method, m
            r["in_context"] = "" if method in ("closed_book", "gold") else set(r["evidence_pages"]) <= set(r["context_pages"])
            items.append(r)

random.Random(0).shuffle(items)
items.sort(key=lambda r: order.index(r["financebench_id"]))

with open(here / "grading.csv", "w", newline="", encoding="utf-8-sig") as g, open(here / "grading_key.csv", "w", newline="", encoding="utf-8") as k:
    gw, kw = csv.writer(g), csv.writer(k)
    gw.writerow(["id", "question_no", "question_type", "question", "gold_answer", "final_answer", "full_answer", "suggested_grade", "suggested_note", "grade"])
    kw.writerow(["id", "financebench_id", "model", "method", "evidence_in_context"])
    for i, r in enumerate(items, 1):
        k = (r["financebench_id"], r["size"], r["method"])
        grade, note = suggestions.get(k, ("", ""))
        gw.writerow([i, order.index(r["financebench_id"]) + 1, qtype[r["financebench_id"]], r["question"], r["gold_answer"], final_answer(r["model_answer"]), r["model_answer"], grade, note, done.get(k, "")])
        kw.writerow([i, r["financebench_id"], r["size"], r["method"], r["in_context"]])
print(len(items), "rows,", sum(1 for r in items if (r["financebench_id"], r["size"], r["method"]) in suggestions), "with suggestions")
