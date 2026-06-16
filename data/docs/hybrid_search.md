# Hybrid Search and Reranking

Modern retrieval systems combine two complementary signals. **Sparse retrieval**
(BM25) scores documents by exact term overlap, rewarding rare query terms and
penalising long documents. It excels at keyword, code, and identifier matches.
**Dense retrieval** embeds the query and documents into a vector space and ranks
by cosine similarity, capturing paraphrases and synonyms that BM25 misses.

## Reciprocal Rank Fusion (RRF)

Hybrid search fuses the two rankings. Reciprocal Rank Fusion combines ranked
lists without needing to normalise incomparable score scales: a document at rank
`r` contributes `1 / (k + r)` to its fused score, where `k` (commonly 60) damps
the influence of lower ranks. RRF is robust because it trusts only the order of
results, not the raw BM25 or cosine magnitudes.

## Reranking

After fusion, a reranker re-scores the top candidates with a stronger but slower
model. The standard pattern is retrieve-broad-then-rerank-precise: fetch the top
20 candidates, then rerank down to the top 5. A cross-encoder reranker reads the
query and passage together and is far more accurate than the bi-encoder used for
first-stage dense retrieval, at the cost of running once per candidate.
