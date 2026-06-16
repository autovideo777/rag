"""End-to-end tests: build -> retrieve -> answer (extractive) -> cache, plus persistence."""

import tempfile
import unittest
from pathlib import Path

from rag_project import KnowledgeBase, RagConfig, RagPipeline
from rag_project.rag import build_index, retrieve
from rag_project.text_splitter import split_text


class TextSplitterTest(unittest.TestCase):
    def test_split_preserves_source_and_bounds(self):
        chunks = split_text("alpha beta gamma delta", source="demo.md", chunk_size=10, overlap=2)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].source, "demo.md")
        self.assertGreater(chunks[0].end, chunks[0].start)


class PipelineTest(unittest.TestCase):
    def _build(self, tmp: Path) -> Path:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "faq.md").write_text(
            "远程办公需要提前一天在系统申请，并说明原因。\n\nReimbursement is processed within five working days.",
            encoding="utf-8",
        )
        (docs / "rag.md").write_text(
            "Reciprocal Rank Fusion combines ranked lists; a doc at rank r scores 1/(k+r).",
            encoding="utf-8",
        )
        index = tmp / "index"
        build_index(docs, index, RagConfig(chunk_size=200, chunk_overlap=20))
        return index

    def test_build_and_retrieve(self):
        with tempfile.TemporaryDirectory() as t:
            index = self._build(Path(t))
            results = retrieve(index, "远程办公怎么申请", top_k=1)
            self.assertEqual(results[0][1].source, "faq.md")

    def test_hybrid_finds_keyword_doc(self):
        with tempfile.TemporaryDirectory() as t:
            index = self._build(Path(t))
            results = retrieve(index, "Reciprocal Rank Fusion", top_k=1)
            self.assertEqual(results[0][1].source, "rag.md")

    def test_answer_extractive_fallback_and_cache(self):
        with tempfile.TemporaryDirectory() as t:
            index = self._build(Path(t))
            pipe = RagPipeline.load(index, RagConfig())
            r1 = pipe.query("Reciprocal Rank Fusion", generate=True)
            self.assertTrue(r1.contexts)
            self.assertEqual(r1.trace["cache"], "miss")
            r2 = pipe.query("Reciprocal Rank Fusion", generate=True)
            self.assertEqual(r2.trace["cache"], "hit")

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            index = self._build(Path(t))
            kb = KnowledgeBase.load(index)
            self.assertGreater(len(kb.chunks), 0)
            self.assertEqual(kb.dense.matrix.shape[0], len(kb.chunks))


if __name__ == "__main__":
    unittest.main()
