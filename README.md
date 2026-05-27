# Minimal RAG Project

这是一个可以直接运行的轻量 RAG 项目，用于把本地 Markdown/TXT 文档变成可问答的知识库。

## 功能

- 读取 `data/docs` 下的 `.md` 和 `.txt` 文档
- 自动切块并建立本地 TF-IDF 检索索引
- 查询时召回最相关的上下文
- 默认不依赖任何第三方 Python 包
- 设置 `OPENAI_API_KEY` 后，可调用 OpenAI-compatible Chat Completions 接口生成答案

## 快速开始

```bash
cd /home/yongcheng/rag_project
python -m rag_project.cli ingest --docs data/docs --index storage/index.json
python -m rag_project.cli ask "RAG 系统通常包含哪些步骤？" --index storage/index.json
```

只看检索上下文：

```bash
python -m rag_project.cli ask "远程办公需要怎么申请？" --show-context
```

启用生成式回答：

```bash
export OPENAI_API_KEY="你的 API Key"
export RAG_MODEL="gpt-4o-mini"
python -m rag_project.cli ask "报销多久能处理？"
```

如果你使用的是兼容 OpenAI API 的服务：

```bash
export OPENAI_BASE_URL="https://your-provider.example/v1"
export OPENAI_API_KEY="你的 API Key"
export RAG_MODEL="your-model"
```

## 项目结构

```text
rag_project/
  data/docs/              # 放知识库文档
  storage/index.json      # ingest 后生成
  rag_project/
    cli.py                # 命令行入口
    rag.py                # RAG 编排
    text_splitter.py      # 文档加载与切块
    index.py              # TF-IDF 检索索引
    llm.py                # LLM 调用与 fallback
```

## 后续升级方向

- 把 TF-IDF 替换为 embedding + FAISS/Chroma/pgvector
- 增加 PDF、Word、HTML 加载器
- 增加 reranker，提高召回上下文质量
- 增加 FastAPI 或 Streamlit 前端
- 记录问答日志，做离线评测集和命中率评估

