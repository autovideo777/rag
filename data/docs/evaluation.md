# Evaluating RAG Systems

A RAG system has two failure surfaces, and you must measure both.

## Retrieval metrics

Retrieval quality is graded with information-retrieval metrics computed against a
labelled set of relevant documents per query:

- **Recall@k** — fraction of relevant documents found in the top k.
- **Precision@k** — fraction of the top k that are relevant.
- **MRR** (Mean Reciprocal Rank) — rewards placing the first relevant result high.
- **nDCG@k** — discounts relevant results that appear lower in the ranking.
- **MAP** (Mean Average Precision) — averages precision across recall levels.

## Answer metrics

Generation quality is commonly judged by an LLM:

- **Faithfulness** — is every claim in the answer supported by the retrieved context?
- **Answer relevancy** — does the answer actually address the question?

A frequently cited statistic is that roughly 70% of RAG systems ship without any
systematic evaluation, which makes quality regressions invisible. Wiring an
evaluation harness into CI is the single highest-leverage practice for a
production RAG system.
