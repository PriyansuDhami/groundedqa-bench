# GroundedQA Bench

Retrieval and evidence-quotation evaluation.

Compare lexical TF-IDF, low-rank LSA and hybrid retrieval on **16 original educational passages** and 24 authored questions, split into 12 development/12 held-out questions. The corpus is shared; the benchmark does not establish transfer to unseen documents or an independently annotated dataset.

Read [evaluation](reports/EVALUATION.md) and [metrics](reports/metrics.json). All eight answerable held-out questions retrieve gold evidence in the top three, but two of four absent-answer questions are falsely accepted at the development-selected threshold. This tiny benchmark is deliberately reported with its limitations; no universal hallucination or safety claim is made.

Answers are exact source quotations with IDs, not free-form generative output. LSA projects TF-IDF into eight dense latent dimensions; it is not a pretrained transformer embedding or an external LLM. Citation provenance is checked, but validity does not establish arbitrary claim support.

Run `python -m uvicorn app:app --host 127.0.0.1 --port 8022`; POST `/ask` with `{"question":"What does cache TTL control?"}`. The API has no tool execution or network-model dependency. Documents and questions are authored fixtures. Query strings that contain instructions remain input data. It is a local, unauthenticated prototype, not a public production service.

## Reproduce locally

Requires Python 3.12 for the tested environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python benchmark.py
.\.venv\Scripts\python -m pytest -q
```

On Linux/macOS use `.venv/bin/python`. Data downloads require internet; unit/API contract tests use local synthetic fixtures. Generated aggregate reports are committed, while raw data and executable model artifacts are generated locally.

## Verification

The main pipeline and local tests were run on 14 December 2026. The included workflow runs offline tests; its presence alone does not certify a remote CI pass. These are portfolio prototypes, not production deployments. See `reports/environment.json` for the tested runtime.

## Optional container

Train locally first when this project needs an artifact, then `docker build -t groundedqa-bench .` and `docker run --rm -p 127.0.0.1:8020:8000 groundedqa-bench`. The recipe is provided; a container build/run was not verified in this session. Model artifacts are excluded from Git but included in a local build context when present.
