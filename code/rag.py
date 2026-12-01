import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import pymupdf
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from transformers import AutoModel, AutoTokenizer

import llm

here = Path(__file__).parent
data = here.parent / "data"


def pdf(doc_name):
    return pymupdf.open(data / "original" / "pdfs" / f"{doc_name}.pdf")


def ids_of(text):
    return llm.tokenizer(text, add_special_tokens=False)["input_ids"]


def chunk_pages(doc_name):
    return [{"pages": [i], "text": page.get_text()} for i, page in enumerate(pdf(doc_name))]


def chunk_small(doc_name, size=128):
    chunks = []
    for i, page in enumerate(pdf(doc_name)):
        ids = ids_of(page.get_text())
        chunks += [{"pages": [i], "text": llm.tokenizer.decode(ids[s:s + size])} for s in range(0, len(ids), size)]
    return chunks


def chunk_sections(doc_name, size=512):
    lines = []
    for i, page in enumerate(pdf(doc_name)):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if spans:
                    lines.append((i, " ".join(s["text"].strip() for s in spans), max(s["size"] for s in spans), all(s["flags"] & 16 for s in spans)))
    sizes = Counter()
    for _, text, font, _ in lines:
        sizes[round(font)] += len(text)
    body = sizes.most_common(1)[0][0]
    sections = [{"heading": "", "ids": [], "pages": []}]
    for page, text, font, bold in lines:
        if (bold or font >= body + 1.5) and len(text) <= 120 and any(c.isalpha() for c in text):
            if sections[-1]["ids"] or len(sections[-1]["heading"]) + len(text) > 200:
                sections.append({"heading": "", "ids": [], "pages": []})
            sections[-1]["heading"] = (sections[-1]["heading"] + " " + text).strip()
        else:
            ids = ids_of(text + "\n")
            sections[-1]["ids"] += ids
            sections[-1]["pages"] += [page] * len(ids)
    chunks = []
    for s in sections:
        head = ids_of(s["heading"] + "\n") if s["heading"] else []
        step = size - len(head)
        chunks += [{"pages": sorted(set(s["pages"][k:k + step])), "text": llm.tokenizer.decode(head + s["ids"][k:k + step])} for k in range(0, len(s["ids"]), step)]
    return chunks


def pages_from_small(doc_name, chunks, ranking):
    pages = chunk_pages(doc_name)
    order = list(dict.fromkeys(chunks[j]["pages"][0] for j in ranking))
    return pages, order + [p for p in range(len(pages)) if p not in order]


def tfidf(chunks, question):
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    scores = linear_kernel(vectorizer.transform([question]), matrix)[0]
    return sorted(range(len(chunks)), key=lambda i: -scores[i])


@cache
def embedder():
    path = here / "bge-m3"
    return AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path, dtype=torch.float16).cuda().eval()


@torch.no_grad()
def embed(texts, batch=8):
    tok, model = embedder()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vecs = [None] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        inputs = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=8192, return_tensors="pt").to("cuda")
        out = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:, 0].float(), dim=-1)
        for i, v in zip(idx, out):
            vecs[i] = v
    return torch.stack(vecs)


def bge(chunks, question):
    scores = (embed([c["text"] for c in chunks]) @ embed([question])[0]).tolist()
    return sorted(range(len(chunks)), key=lambda i: -scores[i])


CHUNKERS = {"page": chunk_pages, "small2big": chunk_small, "section": chunk_sections}
RETRIEVERS = {"tfidf": tfidf, "bge": bge}

chunker, retriever, temperature, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
window = int(sys.argv[5]) if len(sys.argv) > 5 else llm.CONTEXT_WINDOW
rows = [json.loads(line) for line in open(data / "processed" / "questions_20.jsonl", encoding="utf-8")]

retrieved = []
for row in rows:
    chunks = CHUNKERS[chunker](row["doc_name"])
    ranking = RETRIEVERS[retriever](chunks, row["question"])
    if chunker == "small2big":
        chunks, ranking = pages_from_small(row["doc_name"], chunks, ranking)
    retrieved.append((chunks, ranking))
embedder.cache_clear()
torch.cuda.empty_cache()

with open(data / "processed" / f"results_rag_{llm.MODEL}_{chunker}_{retriever}_w{window}_t{temperature}_s{seed}.jsonl", "w", encoding="utf-8") as out:
    for i, (row, (chunks, ranking)) in enumerate(zip(rows, retrieved), 1):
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
            "evidence_ranks": [next((r for r, j in enumerate(ranking, 1) if p in chunks[j]["pages"]), None) for p in evidence_pages],
        }, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i}/{len(rows)} {row['financebench_id']} chunks {used}/{len(chunks)}")
