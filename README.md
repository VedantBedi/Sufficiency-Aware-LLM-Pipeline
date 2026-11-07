# CS561 Sufficiency-Aware QASPER RAG

A pipeline for preparing QASPER papers, retrieving top-ranked paragraphs across a complete split with a hybrid dense-and-sparse retriever, checking context sufficiency with local Qwen, and generating an answer or abstention with local Qwen.

The project converts QASPER's structured papers into one JSON file per paper and generates BGE paragraph embeddings. At runtime, it searches every paragraph in the selected split and combines normalized dense similarity with BM25. Local Qwen classifies the retrieved context as `SUFFICIENT`, `NOT SUFFICIENT`, or `INCOMPLETE`; incomplete context triggers two expanded retrieval rounds before the pipeline abstains.

## Repository structure

```text
.
├── main.py                         # Cross-paper retrieval + local Qwen pipeline
├── retriever.py                    # Whole-split hybrid paragraph retriever
├── classifier.py                   # local Qwen context-sufficiency classifier
├── generator.py                    # local Qwen grounded answer generation
├── qwen_local.py                   # Shared local model loading and inference
├── requirements.txt                # Python dependencies
└── scripts/
    └── qasper.py                   # QASPER download, parsing, and embedding
```

Generated data, downloaded models, virtual environments, and logs are excluded from Git.

## Setup

Use Python 3.11 or newer. The pipeline runs on Windows, macOS, and Linux
with CPU inference. It automatically uses CUDA on supported NVIDIA systems or
MPS on supported Apple Silicon systems; accelerator support depends on the
installed PyTorch build and drivers.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare QASPER

Open `scripts/qasper.py` and edit the configuration block if needed. For a quick pilot, set:

```python
LIMIT_PAPERS_PER_SPLIT = 2
```

Use `None` to process all 1,585 papers. Run:

```bash
python scripts/qasper.py
```

The script reads Hugging Face's maintained Parquet conversion, preserves the official train/validation/test split, and writes one JSON per paper under `data/papers_json/`. Paragraph IDs increase globally through train, validation, and test. Interrupted runs are resumable.

The pinned embedding model is `BAAI/bge-small-en-v1.5`, producing normalized 384-dimensional vectors. The first run requires an internet connection to download the dataset and model. Their cache and generated data are stored under this project.

## Run retrieval, classification, and answer generation

The default model is `Qwen/Qwen2.5-3B-Instruct` (3 billion parameters).
No API key is needed. All three language-model tasks run on your machine and
share one loaded model. Weights download automatically on the first run into
`data/cache/models/` (roughly 6 GB); allow additional memory for inference.
CPU uses float32; CUDA and Apple MPS use float16.

```bash
python qwen_local.py  # Download and run a short smoke test
python main.py --split test --query "What is the seed lexicon?"
```

Optionally set `QWEN_MODEL` in `.env`, or pass `--qwen-model` to select another
compatible local model path or Hugging Face model ID. Existing Gemini environment
variables are ignored. Use `--device cpu`, `--device mps`, or `--device cuda` to
select hardware. `--offline` requires Qwen weights already cached; retrieval also
needs its separately cached BGE embedding model and prepared data.
Classification uses constrained decoding to return exactly one supported label.
Oversized prompts produce an explicit error; reduce retrieval counts if needed.

The first round retrieves the top `--initial-k` paragraphs across the split (default 5). If local Qwen labels the context `INCOMPLETE`, the pipeline increases `k` and retries the original query. If the second result is also `INCOMPLETE`, local Qwen expands the original query using the previous round's retrieved evidence; the pipeline increases `k` again and uses the expanded query for the third and final retrieval. The classifier returns only one label. The pipeline stops after three classification rounds:

- `SUFFICIENT`: local Qwen answers using only the retrieved context.
- `NOT SUFFICIENT`: immediately replies, “Not enough context to answer the question.”
- `INCOMPLETE`: retries retrieval twice; if still incomplete, replies, “Not enough context to answer the question.”

Set `--round-k` to control how many additional paragraphs each retry adds (default 5), or `--qwen-model` to choose another local model. `--paper-id` is an optional subject-paper hint; retrieval remains cross-paper. Retrieval uses:

```text
alpha × min-max(dense cosine) + (1 - alpha) × min-max(BM25)
```

The default dense weight is `alpha = 0.7`. You can still search across a complete split with:

```bash
python retriever.py --split test --query "What is the seed lexicon?" --k 5
```

## Current verification

For QASPER paper `1909.00694` and the question “What is the seed lexicon?”, the annotated evidence paragraph is retrieved within the top five candidates. This validates the first-stage retrieval path; ranking quality must be evaluated over the complete QASPER test split rather than inferred from one example.

## Reproducibility

The QASPER Parquet revision and BGE model revision are pinned in `scripts/qasper.py`. The preparation script records its configuration and per-paper status under `data/manifests/` during each run.

## Local web dashboard

Activate the existing environment and launch the dashboard:

```bash
source .venv/bin/activate
python dashboard.py
```

Open http://127.0.0.1:8501 in your browser. Type a question and press Enter or
click **Enter**. The dashboard runs the existing `main.py --split test --query`
command with the same Python interpreter, streams its actual stdout and stderr,
and displays the final answer (including abstentions) in a green box. Only one
query runs at a time. Each submission loads the model afresh, just like the CLI.
No additional dependencies are required. Use `--port 8502` if port 8501 is busy.
