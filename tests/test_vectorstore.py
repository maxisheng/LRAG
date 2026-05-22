from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from rag.config import Settings
from rag.vectorstore import close_vector_store, index_exists, reset_vector_store


def test_index_exists_detects_non_empty_directory(tmp_path: Path) -> None:
    assert not index_exists(tmp_path / "missing")

    index_dir = tmp_path / "chroma"
    index_dir.mkdir()
    assert not index_exists(index_dir)

    with sqlite3.connect(index_dir / "chroma.sqlite3") as connection:
        connection.execute("create table tenants (id text)")
        connection.execute("create table databases (id text)")
        connection.execute("create table collections (id text)")
    assert index_exists(index_dir)


def test_index_exists_rejects_empty_chroma_sqlite(tmp_path: Path) -> None:
    index_dir = tmp_path / "chroma"
    index_dir.mkdir()
    (index_dir / "chroma.sqlite3").write_bytes(b"")

    assert not index_exists(index_dir)


def test_close_vector_store_closes_underlying_client() -> None:
    closed = False

    class FakeClient:
        def close(self) -> None:
            nonlocal closed
            closed = True

    close_vector_store(SimpleNamespace(_client=FakeClient()))

    assert closed


def test_reset_vector_store_reports_locked_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir()
    settings = Settings(
        ollama_base_url="http://localhost:11434",
        chat_model="chat",
        embed_model="embed",
        upload_dir=tmp_path / "uploads",
        chroma_dir=chroma_dir,
        collection_name="collection",
    )

    def raise_permission_error(path: Path) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr("rag.vectorstore.shutil.rmtree", raise_permission_error)

    with pytest.raises(RuntimeError, match="Chroma 索引文件正在被占用"):
        reset_vector_store(settings)
