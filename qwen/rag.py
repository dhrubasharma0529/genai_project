import json
import sys
from pathlib import Path

import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import llm

here = Path(__file__).parent


def chunk_pages(doc_name):
    return [{"pages": [i], "text": page.get_text()} for i, page in enumerate(pymupdf.open(here / "pdfs" / f"{doc_name}.pdf"))]


def chunk_tokens(doc_name, size=512, overlap=64):
    ids, pages = [], []
    for i, page in enumerate(pymupdf.open(here / "pdfs" / f"{doc_name}.pdf")):
        page_ids = llm.tokenizer(page.get_text(), add_special_tokens=False)["input_ids"]
        ids += page_ids
        pages += [i] * len(page_ids)
    return [{"pages": sorted(set(pages[s:s + size])), "text": llm.tokenizer.decode(ids[s:s + size])} for s in range(0, len(ids) - overlap, size - overlap)]


def tfidf(chunks, question):
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    scores = linear_kernel(vectorizer.transform([question]), matrix)[0]
    return sorted(range(len(chunks)), key=lambda i: -scores[i])


CHUNKERS = {"page": chunk_pages, "token512": chunk_tokens}
RETRIEVERS = {"tfidf": tfidf}

chunker, retriever, temperature, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
window = int(sys.argv[5]) if len(sys.argv) > 5 else llm.CONTEXT_WINDOW
rows = [json.loads(line) for line in open(here / "eval" / "questions_20.jsonl", encoding="utf-8")]

with open(here / "eval" / f"results_rag_{llm.MODEL}_{chunker}_{retriever}_w{window}_t{temperature}_s{seed}.jsonl", "w", encoding="utf-8") as out:
    for i, row in enumerate(rows, 1):
        chunks = CHUNKERS[chunker](row["doc_name"])
        ranking = RETRIEVERS[retriever](chunks, row["question"])
        context, used = llm.fit_context([chunks[j]["text"] for j in ranking], row["question"], window)
        evidence_pages = sorted({int(e["evidence_page_num"]) for e in row["evidence"]})
        answer = llm.generate(context, row["question"], temperature, seed)
        out.write(json.dumps({
            "financebench_id": row["financebench_id"],
            "doc_name": row["doc_name"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "model_answer": answer,
            "model": llm.MODEL,
            "temperature": temperature,
            "seed": seed,
            "chunker": chunker,
            "retriever": retriever,
            "window": window,
            "prompt_tokens": llm.prompt_len(context, row["question"]),
            "chunks_total": len(chunks),
            "chunks_in_context": used,
            "context_pages": [p for j in ranking[:used] for p in chunks[j]["pages"]],
            "evidence_pages": evidence_pages,
            "evidence_ranks": [next(r for r, j in enumerate(ranking, 1) if p in chunks[j]["pages"]) for p in evidence_pages],
        }, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i}/{len(rows)} {row['financebench_id']} chunks {used}/{len(chunks)}")
