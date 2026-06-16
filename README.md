# Hybrid RAG Toolkit

A compact, production-shaped Retrieval-Augmented Generation system: **hybrid
retrieval (BM25 + dense vectors fused with Reciprocal Rank Fusion)**, optional
**reranking** and **multi-query expansion**, **citation-grounded generation**
(Anthropic / any OpenAI-compatible endpoint), and a built-in **evaluation
harness** (Recall@k, MRR, nDCG, MAP, plus LLM-judged faithfulness / relevancy).

Ships as a library with three surfaces — **CLI**, **FastAPI** service, and a
**Streamlit** demo — plus tests, CI, and a Dockerfile. Core install needs only
`numpy`; everything heavier (embedding models, web framework, LLM SDK) is an
optional extra, so it runs fully offline out of the box.

```
            ┌──────────────┐
  question  │ query        │  multi-query expansion (LLM or lexical)
 ──────────▶│ transform    │
            └──────┬───────┘
                   ▼
        ┌──────────────────────┐   BM25 (sparse, exact terms)
        │   hybrid retrieval    │ ─┤
        │   fused with RRF      │   dense vectors (semantic, cosine)
        └──────────┬───────────┘
                   ▼
        ┌──────────────────────┐  retrieve top-20 → rerank to top-5
        │  rerank (optional)    │  heuristic | cross-encoder | LLM
        └──────────┬───────────┘
                   ▼
        ┌──────────────────────┐  answer cites sources inline as [n];
        │  grounded generation  │  extractive fallback when no LLM key
        └──────────────────────┘
        every stage is timed (trace) and answers are cached
```

## Why this design

| Concern | Approach |
|---|---|
| Exact terms **and** paraphrases | Hybrid BM25 + dense, fused with **RRF** (no score normalisation needed) |
| Precision of the final context | Retrieve-broad-then-rerank-precise (top-20 → top-5) |
| Recall on differently-phrased questions | Optional **multi-query** expansion, re-fused with RRF |
| Trust / verifiability | Answers **cite sources** inline; strict "answer only from context" prompt |
| "Does it actually work?" | First-class **evaluation harness** wired into CI |
| Runs anywhere | numpy-only core; deterministic offline embedder; LLM optional |
| Reproducibility | Deterministic hashing embedder (process-stable), pinned RRF/BM25 params |

## Quickstart

```bash
pip install -e .            # core (numpy only)
# optional extras:
pip install -e ".[api]"     # FastAPI service
pip install -e ".[ui]"      # Streamlit demo
pip install -e ".[anthropic]"  # Claude generation
pip install -e ".[dev]"     # tests + lint
```

### CLI

```bash
rag-demo ingest --docs data/docs --index storage/index
rag-demo ask "How does Reciprocal Rank Fusion work?" --rerank --show-context
rag-demo eval --qa data/eval/qa.jsonl --k 3      # retrieval metrics (offline)
rag-demo eval --qa data/eval/qa.jsonl --generate # + LLM-judged answer metrics
```

Generated answers require an LLM key; without one, `ask` returns the top cited
contexts (extractive fallback):

```bash
export ANTHROPIC_API_KEY=sk-...        # uses claude-opus-4-8 by default
# or any OpenAI-compatible endpoint:
export OPENAI_API_KEY=...  OPENAI_BASE_URL=https://api.openai.com/v1
```

### FastAPI service

```bash
uvicorn rag_project.api:app --reload      # OpenAPI docs at /docs
curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question":"How does RRF work?","rerank":true}'
```

### Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

### Docker

```bash
docker build -t hybrid-rag .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-... hybrid-rag
```

## Pluggable backends

| Layer | Default (no deps) | Options |
|---|---|---|
| Embeddings | `hashing` (deterministic, offline) | `openai` (OpenAI-compatible `/embeddings`), `sentence-transformers` |
| Reranker | `heuristic` (term coverage) | `cross-encoder`, `llm` |
| Generation | extractive fallback | `anthropic` (SDK), `openai` (stdlib HTTP) |

Every backend sits behind one interface, so swapping the embedder or reranker
never touches the pipeline.

## Evaluation

Retrieval is graded against `data/eval/qa.jsonl` (12 labelled questions over a
6-document corpus). Ablation on the retrieval channel (`k=3`):

| Configuration | Recall@3 | MRR | nDCG@3 |
|---|---|---|---|
| BM25 only      | 0.917 | 0.875 | 0.886 |
| Dense only (hashing embedder) | 0.833 | 0.833 | 0.833 |
| **Hybrid (BM25 + dense, RRF)** | **0.917** | **0.875** | **0.886** |

Hybrid never underperforms the stronger single retriever. The default `hashing`
embedder is lexical, so BM25 dominates on this corpus; swap in `openai` or
`sentence-transformers` embeddings and the dense channel contributes genuine
semantic recall. With an LLM configured, `--generate` adds **faithfulness** and
**answer relevancy** (LLM-as-judge) to the report.

## Configuration

Everything is centralised in `RagConfig` and overridable by env var or CLI flag:

| Env var | Default | Meaning |
|---|---|---|
| `RAG_EMBEDDING_BACKEND` | `hashing` | `hashing` / `openai` / `sentence-transformers` |
| `RAG_TOP_K` / `RAG_CANDIDATE_K` | `5` / `20` | final / first-stage result counts |
| `RAG_DENSE_WEIGHT` | `0.5` | RRF weight (0 = BM25 only, 1 = dense only) |
| `RAG_RERANK` / `RAG_RERANK_BACKEND` | `false` / `llm` | enable + choose reranker |
| `RAG_MULTI_QUERY` | `false` | multi-query expansion |
| `RAG_LLM_BACKEND` / `RAG_MODEL` | `auto` / — | `auto`/`anthropic`/`openai`/`none` |

## Project layout

```
rag_project/
  config.py            # central RagConfig (env + defaults)
  text_splitter.py     # boundary-aware chunking
  embeddings.py        # pluggable embedders (hashing / openai / st)
  retrieval/
    bm25.py            # Okapi BM25
    dense.py           # numpy cosine vector index
    hybrid.py          # RRF fusion
  rerank.py            # heuristic / cross-encoder / LLM rerankers
  query_transform.py   # multi-query expansion
  llm.py               # Anthropic + OpenAI-compatible generation
  cache.py             # query cache
  pipeline.py          # orchestration + tracing
  store.py             # persistence (chunks.json + vectors.npy)
  eval/                # metrics + LLM judge + harness
  cli.py  api.py       # surfaces
app/streamlit_app.py
tests/                 # pytest suite
```

## Development

```bash
pip install -e ".[dev]"
pytest -q          # unit + integration tests
ruff check rag_project
```

CI (GitHub Actions) runs lint, tests, and an offline ingest+eval smoke test on
Python 3.9 / 3.11 / 3.12.

## License

MIT
