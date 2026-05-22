from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    chat_model: str
    embed_model: str
    upload_dir: Path
    chroma_dir: Path
    collection_name: str

    def ensure_directories(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    load_dotenv()

    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:14b"),
        embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        upload_dir=Path(os.getenv("KB_UPLOAD_DIR", "data/uploads")),
        chroma_dir=Path(os.getenv("KB_CHROMA_DIR", "data/chroma")),
        collection_name=os.getenv("KB_COLLECTION_NAME", "local_knowledge_base"),
    )
