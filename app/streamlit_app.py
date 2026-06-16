"""Streamlit demo UI for the hybrid RAG pipeline.

    streamlit run app/streamlit_app.py

Lets you build an index from a docs folder, ask questions, toggle hybrid /
rerank / multi-query, and inspect the cited contexts and per-stage timing.
Install with the UI extra: pip install 'minimal-rag-project[ui]'.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag_project import RagConfig, RagPipeline
from rag_project.store import KnowledgeBase

st.set_page_config(page_title="Hybrid RAG Demo", page_icon="🔎", layout="wide")
st.title("🔎 Hybrid RAG — BM25 + Dense + RRF")

with st.sidebar:
    st.header("Index")
    docs_dir = st.text_input("Docs folder", "data/docs")
    index_path = st.text_input("Index path", "storage/index")
    if st.button("Build / rebuild index"):
        with st.spinner("Building index..."):
            kb = KnowledgeBase.build(Path(docs_dir), RagConfig())
            kb.save(Path(index_path))
        st.success(f"Indexed {len(kb.chunks)} chunks ({kb.embedder.name}).")

    st.header("Retrieval")
    top_k = st.slider("top_k", 1, 10, 5)
    candidate_k = st.slider("candidate_k", 5, 50, 20)
    dense_weight = st.slider("dense weight (0=BM25, 1=dense)", 0.0, 1.0, 0.5, 0.1)
    rerank = st.checkbox("Rerank", value=True)
    multi_query = st.checkbox("Multi-query expansion", value=False)
    generate = st.checkbox("Generate answer (needs LLM key)", value=True)


@st.cache_resource(show_spinner=False)
def load_pipeline(path: str, cfg_tuple) -> RagPipeline:
    cfg = RagConfig.from_dict(dict(cfg_tuple))
    return RagPipeline.load(Path(path), cfg)


question = st.text_input("Ask a question", "How does Reciprocal Rank Fusion work?")

if st.button("Search", type="primary") and question:
    if not (Path(index_path) / "meta.json").exists():
        st.error(f"No index at {index_path}. Build one from the sidebar first.")
    else:
        cfg_tuple = tuple({
            "top_k": top_k, "candidate_k": candidate_k, "dense_weight": dense_weight,
            "rerank": rerank, "rerank_backend": "heuristic", "multi_query": multi_query,
        }.items())
        pipeline = load_pipeline(index_path, cfg_tuple)
        with st.spinner("Retrieving..."):
            resp = pipeline.query(question, generate=generate)

        if generate:
            st.subheader("Answer")
            st.markdown(resp.answer)

        st.subheader("Retrieved context")
        for i, c in enumerate(resp.contexts, 1):
            with st.expander(f"[{i}] {c.source} — score {c.score}"):
                st.write(c.text)

        cols = st.columns(2)
        cols[0].metric("Cache", resp.trace.get("cache", "-"))
        cols[1].json(resp.trace.get("timing_ms", {}))
        st.caption(f"Queries used: {resp.trace.get('queries')}")
