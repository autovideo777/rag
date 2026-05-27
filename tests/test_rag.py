import tempfile
import unittest
from pathlib import Path

from rag_project.index import TfidfIndex
from rag_project.rag import build_index, retrieve
from rag_project.text_splitter import Chunk, split_text


class TextSplitterTest(unittest.TestCase):
    def test_split_text_preserves_source_and_bounds(self):
        chunks = split_text("alpha beta gamma delta", source="demo.md", chunk_size=10, overlap=2)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].source, "demo.md")
        self.assertEqual(chunks[0].start, 0)
        self.assertGreater(chunks[0].end, chunks[0].start)


class RetrievalTest(unittest.TestCase):
    def test_tfidf_returns_relevant_chunk(self):
        chunks = [
            Chunk(id="a", text="remote work requires one day advance application", source="a.md", start=0, end=10),
            Chunk(id="b", text="expense reimbursement requires invoice upload", source="b.md", start=0, end=10),
        ]
        index = TfidfIndex(chunks)

        results = index.search("How to apply for remote work?", top_k=1)

        self.assertEqual(results[0][1].source, "a.md")

    def test_build_and_retrieve_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "faq.md").write_text("远程办公需要提前一天申请，并说明工作内容。", encoding="utf-8")
            index_path = root / "index.json"

            count = build_index(docs, index_path, chunk_size=100, overlap=10)
            results = retrieve(index_path, "远程办公怎么申请", top_k=1)

            self.assertEqual(count, 1)
            self.assertEqual(results[0][1].source, "faq.md")


if __name__ == "__main__":
    unittest.main()

