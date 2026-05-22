from __future__ import annotations

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from rag.config import Settings


NO_CONTEXT_ANSWER = "知识库中没有足够信息回答这个问题。"


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: list[dict[str, str]]


def answer_question(question: str, vector_store: Chroma, *, settings: Settings, top_k: int = 4) -> AnswerResult:
    documents = vector_store.similarity_search(question, k=top_k)
    if not documents:
        return AnswerResult(answer=NO_CONTEXT_ANSWER, sources=[])

    llm = ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=0.1,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一个本地知识库问答助手。只能根据给定的知识库片段回答。"
                "如果片段中没有足够依据，必须回答：知识库中没有足够信息回答这个问题。"
                "回答要简洁、准确，并优先使用中文。",
            ),
            (
                "human",
                "问题：{question}\n\n知识库片段：\n{context}\n\n请给出答案。",
            ),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": _format_context(documents)})

    return AnswerResult(answer=response.content, sources=_format_sources(documents))


def _format_context(documents: list[Document]) -> str:
    parts: list[str] = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page")
        location = f"{source} 第 {page} 页" if page else source
        parts.append(f"[{index}] {location}\n{document.page_content}")
    return "\n\n".join(parts)


def _format_sources(documents: list[Document]) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata
        source = str(metadata.get("source", "unknown"))
        page = metadata.get("page")
        title = f"{index}. {source}" + (f" - 第 {page} 页" if page else "")
        preview = " ".join(document.page_content.split())[:500]
        sources.append(
            {
                "title": title,
                "metadata": _format_metadata(metadata),
                "preview": preview,
            }
        )
    return sources


def _format_metadata(metadata: dict) -> str:
    items = []
    for key in ("source", "page", "type", "path"):
        if key in metadata:
            items.append(f"{key}: {metadata[key]}")
    return " | ".join(items)
