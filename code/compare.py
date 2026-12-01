import csv
import json
import sys
from pathlib import Path

types = ["metrics-generated", "domain-relevant", "novel-generated"]
print("| Model | Method | P | R | F1 | F1 metrics | F1 domain | F1 novel | Number match | Missing `Answer:` | Evidence recall |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for path in map(Path, sys.argv[1:]):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    meta = json.loads(open(path.with_name(path.name.replace("_scores.csv", ".jsonl")), encoding="utf-8").readline())
    method = f"RAG {meta['chunker']} + {meta['retriever']}, {meta['window']} window" if "chunker" in meta else "Gold evidence" if path.name.startswith("results_gold_") else "Closed-book"
    avg = lambda k, s: sum(float(r[k]) for r in s) / len(s)
    by_type = [avg("f1", [r for r in rows if r["question_type"] == t]) for t in types]
    nm = [r["number_match"] == "True" for r in rows if r["number_match"]]
    recall = f"{avg('evidence_recall', rows):.3f}" if "evidence_recall" in rows[0] else "-"
    print(f"| {meta.get('model', 'qwen2.5-1.5b')} | {method}, T={meta['temperature']} | {avg('precision', rows):.3f} | {avg('recall', rows):.3f} | {avg('f1', rows):.3f} | "
          + " | ".join(f"{f:.3f}" for f in by_type)
          + f" | {sum(nm)}/{len(nm)} | {sum(r['answer_line'] == 'False' for r in rows)}/{len(rows)} | {recall} |")
