"""Evaluation harness: run a QA set through the pipeline and score it.

Dataset format — one JSON object per line (JSONL):
    {"question": "...", "relevant_sources": ["faq.md"], "ground_truth": "..."}

`relevant_sources` are the source files that should be retrieved (relevance is
matched by source). `ground_truth` is optional and only used for display. With
an LLM configured, faithfulness/relevancy are also reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ..config import RagConfig
from ..pipeline import RagPipeline
from .judge import answer_relevancy, faithfulness
from .metrics import (
    average_precision,
    hit_rate,
    mean,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def load_qa(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate(
    index_path: Path,
    qa_path: Path,
    config: RagConfig | None = None,
    k: int = 5,
    generate: bool = False,
) -> Dict[str, Any]:
    pipeline = RagPipeline.load(Path(index_path), config=config)
    qa = load_qa(qa_path)

    recalls, precisions, mrrs, ndcgs, hits, aps = [], [], [], [], [], []
    faiths, rels = [], []
    per_q = []

    for row in qa:
        question = row["question"]
        relevant = set(row.get("relevant_sources", []))
        response = pipeline.query(question, generate=generate)
        # Relevance is labelled per source, but several chunks may share one
        # source — dedupe (order-preserving) so metrics stay in [0, 1].
        retrieved_sources = list(dict.fromkeys(c.source for c in response.contexts))

        r = recall_at_k(retrieved_sources, relevant, k)
        p = precision_at_k(retrieved_sources, relevant, k)
        m = mrr(retrieved_sources, relevant, k)
        n = ndcg_at_k(retrieved_sources, relevant, k)
        h = hit_rate(retrieved_sources, relevant, k)
        ap = average_precision(retrieved_sources, relevant, k)
        recalls.append(r)
        precisions.append(p)
        mrrs.append(m)
        ndcgs.append(n)
        hits.append(h)
        aps.append(ap)

        row_metrics = {"recall": r, "precision": p, "mrr": m, "ndcg": n, "hit": h}
        if generate and pipeline.llm.available:
            f = faithfulness(pipeline.llm, response.answer, [c.text for c in response.contexts])
            ar = answer_relevancy(pipeline.llm, question, response.answer)
            if f is not None:
                faiths.append(f)
                row_metrics["faithfulness"] = f
            if ar is not None:
                rels.append(ar)
                row_metrics["answer_relevancy"] = ar

        per_q.append({"question": question, "retrieved": retrieved_sources, **row_metrics})

    summary = {
        "n": len(qa),
        "k": k,
        f"recall@{k}": round(mean(recalls), 4),
        f"precision@{k}": round(mean(precisions), 4),
        f"hit_rate@{k}": round(mean(hits), 4),
        "mrr": round(mean(mrrs), 4),
        f"ndcg@{k}": round(mean(ndcgs), 4),
        "map": round(mean(aps), 4),
    }
    if faiths:
        summary["faithfulness"] = round(mean(faiths), 4)
    if rels:
        summary["answer_relevancy"] = round(mean(rels), 4)

    return {"summary": summary, "per_question": per_q}


def format_summary(result: Dict[str, Any]) -> str:
    s = result["summary"]
    lines = [f"Evaluation over {s['n']} questions (k={s['k']}):", "-" * 40]
    for key, val in s.items():
        if key in {"n", "k"}:
            continue
        lines.append(f"  {key:<18} {val}")
    return "\n".join(lines)
