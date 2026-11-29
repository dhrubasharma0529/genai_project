import json
import sys
import time
from pathlib import Path

import torch

import llm

rows = [json.loads(line) for line in open(Path(__file__).parent / "financebench" / "financebench_merged.jsonl", encoding="utf-8")]
target = rows[0]
pages = [e["evidence_text_full_page"] for r in rows for e in r["evidence"]]
window = int(sys.argv[1]) if len(sys.argv) > 1 else llm.CONTEXT_WINDOW

context, _ = llm.fit_context(pages, target["question"], window)
n = llm.prompt_len(context, target["question"])
llm.model()
torch.cuda.reset_peak_memory_stats()
start = time.time()
answer = llm.generate(context, target["question"])

print(f"window: {window}")
print(f"prompt tokens: {n} (+{llm.MAX_NEW_TOKENS} answer = {n + llm.MAX_NEW_TOKENS})")
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB of {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GB")
print(f"time: {time.time() - start:.1f} s")
print(f"gold answer: {target['answer']}")
print(f"model answer:\n{answer}")
