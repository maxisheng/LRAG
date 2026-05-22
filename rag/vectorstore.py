from __future__ import annotations

import gc
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from rag.config import Settings


CHROMA_SQLITE_FILE = "chroma.sqlite3"
REQUIRED_CHROMA_TABLES = {"tenants", "databases", "collections"}


def build_embeddings(settings: Settings) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)


def build_vector_store(documents: list[Document], *, settings: Settings, reset: bool = False) -> Chroma:
    if (reset or _has_invalid_index(settings.chroma_dir)) and settings.chroma_dir.exists():
        reset_vector_store(settings)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)

    return Chroma.from_documents(
        documents=documents,
        embedding=build_embeddings(settings),
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_dir),
    )


def load_vector_store(settings: Settings) -> Chroma:
    if not index_exists(settings.chroma_dir):
        raise RuntimeError(
            "本地 Chroma 索引不存在或已损坏。请勾选“重建索引”后重新构建知识库。"
        )

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=build_embeddings(settings),
        persist_directory=str(settings.chroma_dir),
    )


def close_vector_store(vector_store: Any) -> None:
    client = getattr(vector_store, "_client", None)
    close = getattr(client, "close", None)
    if callable(close):
        close()


def reset_vector_store(settings: Settings) -> None:
    if settings.chroma_dir.exists():
        _release_cached_chroma_system(settings.chroma_dir)
        gc.collect()
        try:
            shutil.rmtree(settings.chroma_dir)
        except PermissionError as exc:
            raise RuntimeError(
                "Chroma 索引文件正在被占用。请关闭正在使用该知识库的 "
                "Streamlit/Python 进程后重试。"
            ) from exc


def index_exists(chroma_dir: Path) -> bool:
    sqlite_path = chroma_dir / CHROMA_SQLITE_FILE
    if not sqlite_path.exists() or sqlite_path.stat().st_size == 0:
        return False

    try:
        with sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True) as connection:
            rows = connection.execute(
                "select name from sqlite_master where type = 'table'"
            ).fetchall()
    except sqlite3.Error:
        return False

    table_names = {row[0] for row in rows}
    return REQUIRED_CHROMA_TABLES.issubset(table_names)


def index_has_files(chroma_dir: Path) -> bool:
    return chroma_dir.exists() and any(chroma_dir.iterdir())


def _has_invalid_index(chroma_dir: Path) -> bool:
    return index_has_files(chroma_dir) and not index_exists(chroma_dir)


def _release_cached_chroma_system(chroma_dir: Path) -> None:
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
    except ImportError:
        return

    identifiers = {str(chroma_dir), str(chroma_dir.resolve())}
    for identifier in identifiers:
        system = _pop_private_mapping(
            SharedSystemClient, "_identifier_to_system", identifier
        )
        _pop_private_mapping(SharedSystemClient, "_identifier_to_refcount", identifier)
        if system is not None:
            stop = getattr(system, "stop", None)
            if callable(stop):
                stop()


def _pop_private_mapping(owner: Any, name: str, key: str) -> Any:
    mapping = getattr(owner, name, None)
    if isinstance(mapping, dict):
        return mapping.pop(key, None)
    return None
