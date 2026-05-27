import json
import os
import urllib.error
import urllib.request
from typing import List, Tuple

from .text_splitter import Chunk


SYSTEM_PROMPT = (
    "你是一个严谨的 RAG 问答助手。只能基于给定上下文回答；"
    "如果上下文不足，请明确说不知道，并给出还需要什么资料。"
)


def build_context(results: List[Tuple[float, Chunk]]) -> str:
    blocks = []
    for idx, (score, chunk) in enumerate(results, start=1):
        blocks.append(
            f"[{idx}] source={chunk.source} score={score:.4f}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, results: List[Tuple[float, Chunk]]) -> str:
    context = build_context(results)
    return (
        f"问题：{question}\n\n"
        f"上下文：\n{context}\n\n"
        "请用中文回答，并在答案末尾列出使用的 source。"
    )


def extractive_answer(question: str, results: List[Tuple[float, Chunk]]) -> str:
    if not results:
        return "没有检索到相关上下文，无法回答。"

    lines = [
        "未配置 LLM API，先返回检索到的候选上下文。你可以设置 OPENAI_API_KEY 后启用生成式回答。",
        "",
        f"问题：{question}",
        "",
        "Top contexts:",
    ]
    for idx, (score, chunk) in enumerate(results, start=1):
        preview = " ".join(chunk.text.split())
        if len(preview) > 360:
            preview = preview[:360] + "..."
        lines.append(f"[{idx}] score={score:.4f} source={chunk.source}")
        lines.append(preview)
    return "\n".join(lines)


def call_openai_compatible(question: str, results: List[Tuple[float, Chunk]]) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return extractive_answer(question, results)

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("RAG_MODEL", "gpt-4o-mini")
    url = f"{base_url}/chat/completions"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, results)},
        ],
        "temperature": 0.2,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return f"LLM API 调用失败：{exc}\n\n" + extractive_answer(question, results)

    return body["choices"][0]["message"]["content"]

