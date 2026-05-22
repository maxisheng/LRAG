from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


def save_uploaded_files(uploaded_files: Iterable, upload_dir: Path) -> list[Path]:
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for uploaded_file in uploaded_files:
        destination = upload_dir / Path(uploaded_file.name).name
        destination.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(destination)

    return saved_paths


def load_document(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return []

    if suffix == ".pdf":
        return _load_pdf(path)

    return [_load_text(path)]


def load_documents_from_directory(directory: Path) -> list[Document]:
    if not directory.exists():
        return []

    documents: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.extend(load_document(path))

    return [document for document in documents if document.page_content.strip()]


def _load_text(path: Path) -> Document:
    content = path.read_text(encoding="utf-8", errors="ignore")
    return Document(
        page_content=content,
        metadata={
            "source": path.name,
            "path": str(path),
            "type": path.suffix.lower().lstrip("."),
        },
    )


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        content = page.extract_text() or ""
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": path.name,
                    "path": str(path),
                    "page": page_number,
                    "type": "pdf",
                },
            )
        )

    return documents
