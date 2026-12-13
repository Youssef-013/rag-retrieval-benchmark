# rag-retrieval-benchmark

## Exercise 1 status

The 15 raw articles and their manifest have been downloaded (reported by the
project owner). Corpus preparation is implemented in `src/preprocessing.py` with
standard-library tests and an inspection notebook at `notebooks/01_corpus.ipynb`.
The existing `data/processed/corpus.json` was successfully loaded and validated
as input to Exercise 2: 15 nonempty documents. Preprocessing was not rerun during
Exercise 2.

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_preprocessing.py -v
.\.venv\Scripts\python.exe -m src.preprocessing
```

The second command requires exactly 15 nonempty UTF-8 documents matching the
manifest, preserves all document metadata, writes the cleaned JSON, and verifies
its round trip. It does not change raw documents or download anything.

## Exercise 2 status

Completed with the Python standard library: all 13 configurations in
`configs/chunking.json` were executed on the 15 existing cleaned documents.
The run produced **11,761 chunks across configurations**, with one JSON per
configuration in `data/processed/chunks/` and descriptive statistics in
`results/metrics/chunking_statistics.csv`. P1 produced 610 chunks, each at most
1,000 characters. These counts include repeated content across configurations
and overlap; they are not counts of distinct source passages.

All 13 targeted tests passed. Saved outputs were checked for exact text slices,
exclusive character offsets, full coverage, unique IDs, preserved source
metadata and sections, size/overlap limits, and agreement with the CSV. The
source corpus remained byte-for-byte unchanged.

`notebooks/02_chunking.ipynb` contains the methods and limitations, computed
statistics, three representative chunks per configuration, the six academic
answers, and saved outputs from sequential execution of its pure Python cells
using the standard library (no Jupyter kernel required for that execution).
Sentence segmentation uses a simple punctuation heuristic, not a linguistic
model; words are whitespace-delimited units. No retrieval quality is inferred.

To reproduce from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_chunking.py -v
.\.venv\Scripts\python.exe -m src.chunking
```

A reproducible academic benchmark comparing **four chunking techniques** and
**three embedding models** to evaluate retrieval quality with FAISS.

**Course project:** Master 2 ISI, FSSM · Alaoui Youssef · Academic year 2026–2027.

## Scope

Follow the eight exercises of the academic assignment. Implementations, model
choices, evaluation protocols, and metrics will be added as each exercise is
requested. Exercise 2 reports descriptive chunking statistics only;
retrieval experiments have not been run.

## Tools and setup

Planned stack: Python, VS Code, Jupyter, FAISS, and Sentence Transformers.
Python 3.11 is preferred. The initial local environment uses Python 3.10.3
because Python 3.11 is unavailable on this machine.

In PowerShell, activate the existing environment:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

Alternatively, use `.\.venv\Scripts\python.exe` directly. In VS Code, select
this executable as the Python interpreter. Dependencies are intentionally not
installed; `requirements.txt` will be populated when implementation requires them.

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/raw/` | Original source documents |
| `data/processed/` | Prepared text and chunks |
| `data/annotations/` | Evaluation queries and relevance annotations |
| `notebooks/` | Requested exploratory notebooks |
| `src/` | Reusable benchmark code |
| `configs/` | Experiment configurations |
| `tests/` | Relevant automated checks |
| `results/metrics/` | Measured retrieval metrics |
| `results/figures/` | Evaluation plots |
| `results/screenshots/` | Evidence for the academic report |
| `report/` | Report sources and deliverables |
| `docs/` | Project documentation |

## Working conventions

Implement only the requested exercise or task, keep code simple and modular,
and record actual measurements with their experiment settings. Never fabricate
results. Obtain approval before large downloads. Keep secrets, downloaded models,
large indexes, the academic assignment, and non-redistributable data out of Git.
Raw and processed data are ignored by default; track annotations only when their
redistribution is permitted. Do not commit or push without explicit authorization.

