import json
import sys
from pathlib import Path

from llm import MODEL, NO_CONTEXT, generate

data = Path(__file__).parent.parent / "data" / "processed"
temperature, seed = float(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(line) for line in open(data / "questions_20.jsonl", encoding="utf-8")]

with open(data / f"results_closed_book_{MODEL}_t{temperature}_s{seed}.jsonl", "w", encoding="utf-8") as out:
    for i, row in enumerate(rows, 1):
        answer = generate(NO_CONTEXT, row["question"], temperature, seed)
        out.write(json.dumps({
            "financebench_id": row["financebench_id"],
            "doc_name": row["doc_name"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "model_answer": answer,
            "model": MODEL,
            "temperature": temperature,
            "seed": seed,
        }, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i}/{len(rows)} {row['financebench_id']}")
