from langchain_core.documents import Document

from rag.splitter import split_documents


def test_split_documents_preserves_source_metadata() -> None:
    documents = [
        Document(
            page_content="第一段。" * 200,
            metadata={"source": "manual.txt", "type": "txt"},
        )
    ]

    chunks = split_documents(documents, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "manual.txt" for chunk in chunks)
