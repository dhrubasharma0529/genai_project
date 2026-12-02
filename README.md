# FinanceBench RAG: Qwen2.5-1.5B vs Qwen2.5-7B

This project tests retrieval-augmented generation (RAG) on 20 FinanceBench questions. Each question is answered with no context (closed-book), with six RAG methods, and with the gold evidence pages, by two models: Qwen2.5-1.5B and Qwen2.5-7B. The folder holds the code, the data, the saved answers, the manual grades and the charts. Models are downloaded by the notebook, so they are not included.

## Folder structure

```
README.md
requirements.txt
code/
  project.ipynb          main notebook: runs every experiment on a Kaggle GPU and scores the answers
  llm.py                 loads the model, holds the prompt, fills the 32,768-token context, generates answers
  rag.py                 chunks a filing (page, small-to-big, section), ranks chunks (TF-IDF, bge-m3), answers
  closed_book.py         answers with no context (baseline)
  gold.py                answers from the gold evidence pages only (upper bound)
  download_model.py      downloads a model from Hugging Face into code/
  score.py               scores one result file: token F1, number match, Answer: line, evidence recall
  make_grading.py        builds the blind manual-grading sheet from the T = 0 answers
  grade_results.py       totals the manual grades per method and model
  compare.py             prints a results table from score files
  plot_compare.py        chart: closed-book or page + TF-IDF across temperatures
  plot_setup.py          chart: one RAG setup, F1 by question type and number match
  plot_overview.py       chart: all methods, evidence in context, F1, number match
  plot_grades.py         charts: manual grades per method and by question type
  plot_gain.py           chart: manual-grade gain of each method over closed-book
  plot_errors.py         chart: RAG answers split into correct, partly correct and the two kinds of failure
data/
  original/
    financebench_merged.jsonl   the 150-question FinanceBench open sample
    financebench_README.md      its dataset card
    pdfs/                       the 17 filings the 20 questions use
  processed/
    questions_20.jsonl          the 20 questions used, with gold answers and evidence pages
    results_*.jsonl             saved model answers, one file per run
    results_*_scores.csv        scores of each run
    grading.csv                 blind manual-grading sheet with the final grades
    grading_key.csv             maps each grading row to its question, model and method
    grading_suggestions.csv     suggested grade and note for each answer, shown in the sheet
    grading_results.csv         manual-grade totals per method and model
    *.png                       the charts
  source_and_licence.txt
```

## Data and models

| Item | Source |
|---|---|
| Questions | `data/processed/questions_20.jsonl`: 20 questions from FinanceBench (PatronusAI), 7 metrics-generated, 7 domain-relevant, 6 novel-generated. Each includes the gold answer and the gold evidence pages. |
| Filings (PDF) | `data/original/pdfs/`. If any is missing, the notebook downloads it from `github.com/AI-App/Patronus-AI.FinanceBench` (`pdfs/`). |
| Qwen2.5-1.5B-Instruct | Hugging Face `Qwen/Qwen2.5-1.5B-Instruct`, fp16 |
| Qwen2.5-7B-Instruct | Hugging Face `Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 (bitsandbytes) |
| Embedding model | Hugging Face `BAAI/bge-m3`, fp16 |

Sources and licences are listed in `data/source_and_licence.txt`.

## Experiment settings

The same for every run:

- **Prompt:** the one in `code/llm.py`.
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

1. On Kaggle, create a new notebook and choose **File → Import Notebook**, then select `code/project.ipynb`.
2. **Optional:** add this folder as input, via **Add Input → Upload → Dataset**, uploading the whole project folder. Without it, the notebook clones `https://github.com/dhrubasharma0529/genai_project`.
3. In the settings panel, set **Accelerator: GPU T4 x2** and **Internet: On**.
4. Leave the first cell as `MODEL = 'qwen2.5-1.5b'` and click **Save Version → Save & Run All (Commit)**.
5. When it finishes, change the first cell to `MODEL = 'qwen2.5-7b'` and run it again as a new version.
6. From each version, open **Output** and download all files. Each model gives 12 `results_*.jsonl` files and 12 `*_scores.csv` files.

**Outside Kaggle** (Colab, or a local Jupyter with an NVIDIA GPU): open `code/project.ipynb` from the unzipped folder, or start Jupyter in the project folder, and run all cells. The notebook finds `code/` and runs in place, and results are written to `data/processed/`. If it is started anywhere else, it clones the GitHub repo into a temporary folder first. The 7B model needs about 16 GB of GPU memory.

Each session takes several hours, and the 7B session is the longest. Kaggle stops a session after 12 hours. To split a session, delete entries from the `RUNS` list in the first cell and run the rest in another version.

## 2. Rebuild the scores and charts (any computer, CPU)

Put the downloaded result files into `data/processed/`, replacing the saved ones. To draw the charts from the saved answers, skip this step. Then run from the `code/` folder:

```
pip install matplotlib==3.11.2
cd code
for f in ../data/processed/results_*.jsonl; do python score.py "$f"; done
python plot_compare.py closed_book
python plot_compare.py rag_tfidf
for s in page_bge small2big_tfidf small2big_bge section_tfidf section_bge; do python plot_setup.py $s; done
python plot_overview.py
python plot_grades.py
python plot_gain.py
python plot_errors.py
```

On Windows PowerShell, replace the two `for` loops with:

```
Get-ChildItem ../data/processed/results_*.jsonl | ForEach-Object { python score.py $_.FullName }
foreach ($s in 'page_bge','small2big_tfidf','small2big_bge','section_tfidf','section_bge') { python plot_setup.py $s }
```

All outputs are written to `data/processed/`.

| Output | Script | Used for |
|---|---|---|
| `*_scores.csv` | `score.py` | Token precision, recall and F1, number match, missing `Answer:` line, evidence recall per question |
| Results table (printed) | `compare.py *_scores.csv` | Side-by-side table of any score files |
| `closed_book_1.5b_vs_7b.png`, `rag_tfidf_1.5b_vs_7b.png` | `plot_compare.py` | F1 and number match across temperatures |
| `<setup>_1.5b_vs_7b.png` | `plot_setup.py` | F1 by question type and number match, per RAG setup |
| `overview_1.5b_vs_7b.png` | `plot_overview.py` | Evidence in context, F1 and number match for all methods |
| `grades_*.png` | `plot_grades.py` | Manual-grade charts |
| `gain_1.5b_vs_7b.png` | `plot_gain.py` | Manual-grade gain of each method over closed-book |
| `error_patterns.png` | `plot_errors.py` | RAG answers by outcome: correct, partly correct, wrong with or without the evidence in context |

## Manual grades

All 320 answers (8 methods × 2 models × 20 questions, at T = 0) were graded by hand, blind to model and method. Grades are 1 for correct and 0 for wrong or no answer. Partly correct answers get 0.5: right digits with the wrong unit, off by rounding, or the right verdict with wrong figures.

| File | Contents |
|---|---|
| `data/processed/grading.csv` | The blind sheet: question, gold answer, model answer, suggested grade and note, and the final `grade` |
| `data/processed/grading_key.csv` | Maps each row `id` to its question, model, method and whether the evidence was in context |

| `data/processed/grading_suggestions.csv` | A suggested grade and note for each answer, copied into the sheet as `suggested_grade` and `suggested_note` |
| `data/processed/grading_results.csv` | Grade totals per method and model, overall and split by evidence in context |

`make_grading.py` builds the sheet: it shuffles the 320 answers with a fixed seed, hides model and method, adds the suggestions, and keeps any grades already entered. `grade_results.py` totals the final grades. From the `code/` folder:

```
python make_grading.py
python grade_results.py
```

The grades belong to the saved answers. If a re-generated answer differs from the saved one, its grade has to be checked again.

## Reproducibility notes

- **T = 0** uses greedy decoding, so re-runs should give the same answers. A different GPU, driver or library build can still change an occasional word.
- **T = 0.5 and T = 1** use seed 0. They should repeat on the same setup, but small differences are possible.
- **Retrieval is deterministic.** The retrieved pages (`context_pages`) and prompt lengths (`prompt_tokens`) in the result files should match exactly.
- **Package versions** are pinned in the notebook (transformers 5.24.1, accelerate 1.16.0, pymupdf 2.2, bitsandbytes 0.50.2) and in `requirements.txt` for a local run.
