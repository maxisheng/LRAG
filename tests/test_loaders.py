from pathlib import Path

from rag.loaders import load_document, load_documents_from_directory


def test_load_text_document_keeps_source_metadata(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text("LangChain 可以连接本地大模型。", encoding="utf-8")

    documents = load_document(file_path)

    assert len(documents) == 1
    assert "本地大模型" in documents[0].page_content
    assert documents[0].metadata["source"] == "notes.txt"
    assert documents[0].metadata["type"] == "txt"


def test_load_markdown_from_directory(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("# 指南\n\n支持 Markdown。", encoding="utf-8")
    (tmp_path / "skip.json").write_text("{}", encoding="utf-8")

    documents = load_documents_from_directory(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "guide.md"
