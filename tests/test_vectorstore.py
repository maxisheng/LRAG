from pathlib import Path
import sqlite3

from rag.vectorstore import index_exists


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
