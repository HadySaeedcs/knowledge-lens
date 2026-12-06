# KnowledgeLens — Semantic Document Search

CSAI 302 Lab 09 | A small, offline retrieval-augmented question-answering application over the original Labs 02–08 Markdown guides.

KnowledgeLens turns a question into a TF-IDF vector, retrieves relevant passages using exact cosine k-NN or a simplified HNSW graph, then extracts source wording with numbered citations. It abstains when evidence is missing. No paid services, model weights, or database server are necessary.

## Setup

Use Python 3.11–3.13 (tested on 3.13.5) and run commands from this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead. Dependencies are pinned to the versions used for the recorded run. A supported platform must have compatible NumPy/scikit-learn wheels.

## Acquire the documents

The coursework submission contains the exact eight guide files used for the experiments. The public source-only export deliberately excludes course material and verbatim retrieval logs. Obtain the guides from the original [CSAI302 course repository](https://github.com/7ossam-amir/csai302-course) or the provided course ZIP (snapshot dated 2026-11-20). Either import that archive:

```bash
python main.py --import-zip /path/to/csai302-course-main.zip
```

Or point at an existing checkout of the course repository:

```bash
python main.py "What is sequential flooding?" --corpus /path/to/csai302-course
```

The expected paths are `labs/lab02/README.md` through `labs/lab08/README.md`, plus `labs/lab08/disaster_recovery_plan.md`. `CORPUS_MANIFEST.json` records the hashes of the actual snapshot used; subsequent upstream edits may change results. Practice instructions, starter code, other file types and previous student solutions are not indexed. Section headings in guides are preserved as metadata.

## Run the application

```bash
python main.py "What is sequential flooding?"
python main.py "What is selectivity and what is a tombstone?" --method hnsw --k 5 --M 8 --ef 50 --diagnostic
python main.py "How does the buffer pool use blockchain mining?" --diagnostic
python main.py "What is selectivity?" --chunk-size 200 --overlap 40 --min-similarity 0.05 --min-coverage 1.0
```

| Flag | Default | Meaning |
|---|---|---|
| `--method` | exact | exact or hnsw |
| `--k` | 5 | number of distinct retrieved passages |
| `--M` | 8 | nearest prior nodes linked per insertion and layer |
| `--ef` | 50 | HNSW retained candidate count, raised to at least k |
| `--seed` | 42 | random HNSW level seed |
| `--chunk-size` | 100 | maximum whitespace-delimited words per passage |
| `--overlap` | 20 | shared words between consecutive windows within a section |
| `--min-similarity` | 0.05 | minimum cosine score for an answer excerpt |
| `--min-coverage` | 1.0 | minimum fraction of question content words in an excerpt |
| `--diagnostic` | off | print prompt before extraction; then ranked text, scores, answer and references |

Source IDs use the course-relative path and a section-window ordinal, e.g. `labs/lab02/README.md#006`. `[1]` means the first retrieved passage in that query, not a global document ID. The application shows references after each answer. Diagnostic output shows all retrieval results even when the answer abstains. `--help` lists all flags.

## Experiments and tests

```bash
python -m unittest -v test_search
python benchmark.py
python evaluate_rag.py
```

When the corpus is elsewhere: `python evaluate_rag.py --corpus /path/to/csai302-course`.

- `benchmark.py`: fixed-seed 1,000-vector/10-query experiment, exact versus HNSW at ef=10 and 50; records recall, per-query times, build time, and actual traversal in `outputs/benchmark.json`.
- `evaluate_rag.py`: reads the five predeclared cases in `rag_questions.json`, evaluates them and compares k=2/5 and size/overlap=100/20 and 200/40. Writes every ranked passage, prompt, answer and citation to `outputs/rag_evaluation.json`. `REPORT.md` contains human evidence checks; source-match checks alone do not establish correctness.
- `test_search.py`: 16 executable unit tests using synthetic fixtures, so the public code-only package can run tests without downloading course materials.

The coursework ZIP includes actual execution logs. The public source-only version excludes the local `outputs/` directory; the commands above reproduce it. The baseline benchmark uses a single BLAS thread for repeatability; timings remain machine-dependent.

## Code map

| File | Responsibility |
|---|---|
| `documents.py` | Acquire source guides, preserve heading hierarchy, split word windows and assign stable chunk IDs |
| `search.py` | Normalize vectors, score exact cosine k-NN, construct the HNSW graph and traverse it |
| `rag.py` | Fit TF-IDF, embed queries, rank passages, construct prompts, extract cited evidence and abstain |
| `main.py` | Command-line interface and diagnostic output |
| `benchmark.py` | Synthetic vector experiment and HNSW query trace |
| `evaluate_rag.py` | Course question evaluation and comparison experiments |
| `rag_questions.json` | Predeclared evaluation questions and expected sources |
| `test_search.py` | Unit tests |
| `REPORT.md` | Design, observed results, evidence checks and limitations |

Flow: **Markdown → chunks → TF-IDF → exact/HNSW → ranked passages → numbered prompt → offline evidence extraction → answer + citations or abstention.**

The extraction method quotes source passages rather than synthesizing new claims. It checks local content words and explicit definition cues for “What is/are X?” questions. A similarity score alone is not sufficient. The rule is conservative and does not implement a semantic entailment classifier; see the limitations in the report.

## Technical references

The implementation uses the documented APIs below; the search, graph traversal, chunking and evidence pipeline are implemented directly, without a vector database or RAG framework.

- [NumPy: `linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) — unit-vector normalization.
- [NumPy: `lexsort`](https://numpy.org/doc/stable/reference/generated/numpy.lexsort.html) — deterministic ranking with tie-breaking.
- [Python: `heapq`](https://docs.python.org/3/library/heapq.html) — min-heap priority queues.
- [scikit-learn: `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) — shared vocabulary, IDF, n-grams, L2 normalization.
- [HNSW paper: Malkov and Yashunin](https://arxiv.org/abs/1603.09320) — conceptual basis; the lab graph intentionally simplifies construction and pruning.

Course guides are attributed to the upstream course repository, not to this project. No license was found in the supplied course archive, so the public export avoids republishing those guides. The project does not include secret credentials or downloaded weights.
