import json
import sys
from pathlib import Path

from llm import MODEL, generate, prompt_len

data = Path(__file__).parent.parent / "data" / "processed"
temperature, seed = float(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(line) for line in open(data / "questions_20.jsonl", encoding="utf-8")]

with open(data / f"results_gold_{MODEL}_t{temperature}_s{seed}.jsonl", "w", encoding="utf-8") as out:
    for i, row in enumerate(rows, 1):
        pages = {int(e["evidence_page_num"]): e["evidence_text_full_page"] for e in row["evidence"]}
        context = "\n\n".join(pages[p].strip() for p in sorted(pages))
        answer = generate(context, row["question"], temperature, seed)
        out.write(json.dumps({
            "financebench_id": row["financebench_id"],
            "doc_name": row["doc_name"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "model_answer": answer,
            "model": MODEL,
            "temperature": temperature,
            "seed": seed,
            "prompt_tokens": prompt_len(context, row["question"]),
            "context_pages": sorted(pages),
            "evidence_pages": sorted(pages),
            "evidence_ranks": list(range(1, len(pages) + 1)),
        }, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i}/{len(rows)} {row['financebench_id']} pages {sorted(pages)}")
