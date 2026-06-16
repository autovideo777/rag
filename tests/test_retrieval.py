"""Unit tests for the retrieval primitives: BM25, dense, RRF, hybrid."""

import unittest

from rag_project.embeddings import HashingEmbedder
from rag_project.retrieval import BM25Index, DenseIndex, HybridRetriever, reciprocal_rank_fusion

DOCS = [
    "remote work requires a one day advance application in the system",
    "expense reimbursement requires an invoice and manager approval",
    "reciprocal rank fusion combines ranked lists for hybrid search",
]


class BM25Test(unittest.TestCase):
    def test_ranks_keyword_match_first(self):
        bm25 = BM25Index(DOCS)
        hits = bm25.search("reimbursement invoice", top_k=3)
        self.assertEqual(hits[0][1], 1)
        self.assertGreater(hits[0][0], 0)

    def test_no_match_returns_empty(self):
        bm25 = BM25Index(DOCS)
        self.assertEqual(bm25.search("zzz qqq", top_k=3), [])


class DenseTest(unittest.TestCase):
    def test_cosine_in_unit_range_and_ranks(self):
        emb = HashingEmbedder(dim=256)
        dense = DenseIndex.build(emb, DOCS)
        hits = dense.search("rank fusion hybrid", top_k=3)
        self.assertEqual(hits[0][1], 2)
        for score, _ in hits:
            self.assertLessEqual(score, 1.0 + 1e-6)


class RRFTest(unittest.TestCase):
    def test_fusion_rewards_agreement(self):
        # doc 2 is top of list A and present in list B -> should win
        fused = reciprocal_rank_fusion([[2, 0, 1], [2, 1]], k=60)
        self.assertEqual(fused[0][1], 2)

    def test_weights_shift_ranking(self):
        a, b = [0, 1], [1, 0]
        dense_heavy = reciprocal_rank_fusion([a, b], weights=[0.0, 1.0])
        self.assertEqual(dense_heavy[0][1], 1)


class HybridTest(unittest.TestCase):
    def test_hybrid_returns_topk(self):
        emb = HashingEmbedder(dim=256)
        hybrid = HybridRetriever(BM25Index(DOCS), DenseIndex.build(emb, DOCS))
        hits = hybrid.search("invoice approval", top_k=2, candidate_k=3)
        self.assertLessEqual(len(hits), 2)
        self.assertEqual(hits[0][1], 1)


if __name__ == "__main__":
    unittest.main()
