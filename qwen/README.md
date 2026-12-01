# FinanceBench RAG: Qwen2.5-1.5B vs Qwen2.5-7B

This folder contains everything needed to reproduce the experiments: the code, the question set, the notebook, the saved answers and the manual grades. Models and PDFs are downloaded by the notebook, so they are not included.

## Data and models

| Item | Source |
|---|---|
| Questions | `eval/questions_20.jsonl`: 20 questions from FinanceBench (PatronusAI), 7 metrics-generated, 7 domain-relevant, 6 novel-generated. Each includes the gold answer and the gold evidence pages. |
| Filings (PDF) | Downloaded by the notebook from `github.com/AI-App/Patronus-AI.FinanceBench` (`pdfs/`) |
| Qwen2.5-1.5B-Instruct | Hugging Face `Qwen/Qwen2.5-1.5B-Instruct`, fp16 |
| Qwen2.5-7B-Instruct | Hugging Face `Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 (bitsandbytes) |
| Embedding model | Hugging Face `BAAI/bge-m3`, fp16 |

## Experiment settings

The same for every run:

- **Prompt:** the one in `llm.py`.
- **Answer cap:** 512 tokens.
- **Seed:** 0.
- **Context window:** 32,768 tokens (32,256 for prompt and context, plus 512 for the answer).

| Run | Script | Temperatures |
|---|---|---|
| Closed-book (no context) | `closed_book.py T 0` | 0, 0.5, 1 |
| RAG page + TF-IDF | `rag.py page tfidf T 0` | 0, 0.5, 1 |
| RAG page + bge-m3 | `rag.py page bge 0 0` | 0 |
| RAG small-to-big + TF-IDF | `rag.py small2big tfidf 0 0` | 0 |
| RAG small-to-big + bge-m3 | `rag.py small2big bge 0 0` | 0 |
| RAG section + TF-IDF | `rag.py section tfidf 0 0` | 0 |
| RAG section + bge-m3 | `rag.py section bge 0 0` | 0 |
| Gold evidence (upper bound) | `gold.py 0 0` | 0 |

Each line runs for both models, giving 24 result files.

## 1. Re-generate the answers on Kaggle (GPU)

1. On Kaggle, create a new notebook and choose **File → Import Notebook**, then select `kaggle_reproduce.ipynb`.
2. **Optional:** add this folder as input, via **Add Input → Upload → Dataset**, uploading the `qwen` folder. Without it, the notebook clones `https://github.com/dhrubasharma0529/genai_project`.
3. In the settings panel, set **Accelerator: GPU T4 x2** and **Internet: On**.
4. Leave the first cell as `MODEL = 'qwen2.5-1.5b'` and click **Save Version → Save & Run All (Commit)**.
5. When it finishes, change the first cell to `MODEL = 'qwen2.5-7b'` and run it again as a new version.
6. From each version, open **Output** and download all files. Each model gives 12 `results_*.jsonl` files and 12 `*_scores.csv` files.

Each session takes several hours, and the 7B session is the longest. Kaggle stops a session after 12 hours. To split a session, delete entries from the `RUNS` list in the first cell and run the rest in another version.

## 2. Rebuild the scores, tables and charts (any computer, CPU)

Put the downloaded result files into `eval/`, replacing the saved ones, then run from this folder:

```
pip install matplotlib==3.11.2
cd eval
for f in results_*.jsonl; do python score.py "$f"; done
python compare.py *_scores.csv
python plot_compare.py closed_book
python plot_compare.py rag_tfidf
for s in page_bge small2big_tfidf small2big_bge section_tfidf section_bge; do python plot_setup.py $s; done
python plot_overview.py
python grade_results.py
python plot_grades.py
```

On Windows PowerShell, replace the two `for` loops with:

```
Get-ChildItem results_*.jsonl | ForEach-Object { python score.py $_.Name }
foreach ($s in 'page_bge','small2big_tfidf','small2big_bge','section_tfidf','section_bge') { python plot_setup.py $s }
```

| Output | Script | Used for |
|---|---|---|
| `*_scores.csv` | `score.py` | Token precision, recall and F1, number match, missing `Answer:` line, evidence recall per question |
| Comparison table (printed) | `compare.py` | Results tables in the reports |
| `closed_book_1.5b_vs_7b.png`, `rag_tfidf_1.5b_vs_7b.png` | `plot_compare.py` | F1 and number match across temperatures |
| `<setup>_1.5b_vs_7b.png` | `plot_setup.py` | F1 by question type and number match, per RAG setup |
| `overview_1.5b_vs_7b.png` | `plot_overview.py` | Evidence in context, F1 and number match for all methods |
| `grading_results.csv` (and printed table) | `grade_results.py` | Manual-grade accuracy per method and model, split by evidence in or out of context |
| `grades_*.png` | `plot_grades.py` | Manual-grade charts |

## Manual grades

All 320 answers (8 methods × 2 models × 20 questions, at T = 0) were graded by hand, blind to model and method. Grades are 1 for correct and 0 for wrong or no answer. Partly correct answers get 0.5: right digits with the wrong unit, off by rounding, or the right verdict with wrong figures.

| File | Contents |
|---|---|
| `grading.csv` | The blind sheet: question, gold answer, model answer, suggested grade and note, and the final `grade` |
| `grading_key.csv` | Maps each row `id` to its question, model, method and whether the evidence was in context |
| `grading_suggestions.csv` | The suggested grades, keyed by question, model and method |
| `grading_results.csv` | Accuracy computed from `grading.csv` |

The grades belong to the saved answers in `eval/`. If a re-generated answer differs from the saved one, its grade has to be checked again. `make_grading.py` rebuilds the sheet from the current result files and keeps any grade already entered for the same question, model and method.

## Reproducibility notes

- **T = 0** uses greedy decoding, so re-runs should give the same answers. A different GPU, driver or library build can still change an occasional word.
- **T = 0.5 and T = 1** use seed 0. They should repeat on the same setup, but small differences are possible.
- **Retrieval is deterministic.** The retrieved pages (`context_pages`) and prompt lengths (`prompt_tokens`) in the result files should match exactly.
- **Package versions** are pinned in the notebook: transformers 5.24.1, accelerate 1.16.0, pymupdf 2.2, bitsandbytes 0.50.2.
