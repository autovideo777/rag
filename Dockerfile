# Hybrid RAG API image.
#   docker build -t hybrid-rag .
#   docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-... hybrid-rag
FROM python:3.11-slim

WORKDIR /app

# Install deps first for better layer caching.
COPY pyproject.toml README.md ./
COPY rag_project ./rag_project
RUN pip install --no-cache-dir ".[api,anthropic]"

# Bundle sample corpus and build an index at image-build time so the API is
# ready to serve immediately (rebuild at runtime via POST /ingest).
COPY data ./data
RUN rag-demo ingest --docs data/docs --index storage/index

ENV RAG_INDEX_PATH=storage/index
EXPOSE 8000
CMD ["uvicorn", "rag_project.api:app", "--host", "0.0.0.0", "--port", "8000"]
