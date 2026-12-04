"""Runtime configuration and chunking parameters."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_data_dir() -> Path:
    """Choose a user-writable, platform-appropriate persistence directory."""

    if local_app_data := os.getenv("LOCALAPPDATA"):
        return Path(local_app_data) / "RAG-PDF"
    if xdg_data_home := os.getenv("XDG_DATA_HOME"):
        return Path(xdg_data_home) / "rag-pdf"
    return Path.home() / ".local" / "share" / "rag-pdf"


@dataclass(frozen=True)
class ChunkConfig:
    """Token-aware chunking configuration."""

    size_tokens: int = 256
    overlap_percent: int = 15

    def __post_init__(self) -> None:
        if not 16 <= self.size_tokens <= 500:
            raise ValueError("Chunk size must be between 16 and 500 tokens.")
        if not 0 <= self.overlap_percent <= 40:
            raise ValueError("Chunk overlap must be between 0% and 40%.")
        if self.overlap_tokens >= self.size_tokens:
            raise ValueError("Chunk overlap must be smaller than the chunk size.")

    @property
    def overlap_tokens(self) -> int:
        """Calculate overlap dynamically from the configured percentage."""

        return round(self.size_tokens * self.overlap_percent / 100)


@dataclass(frozen=True)
class PDFRules:
    """Validation rules matching the assignment constraints."""

    min_pages: int = 1
    max_pages: int = 20
    max_file_bytes: int = 20 * 1024 * 1024
    min_total_characters: int = 1_000
    min_characters_per_text_page: int = 80
    min_text_page_ratio: float = 0.60
    min_english_probability: float = 0.70


@dataclass(frozen=True)
class Settings:
    """Environment-backed application settings."""

    groq_api_key: str
    groq_model: str = "openai/gpt-oss-20b"
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "auto"
    embedding_batch_size: int = 64
    data_dir: Path = field(default_factory=default_data_dir)
    usek_crawl_dir: Path | None = None
    usek_prepared_dir: Path | None = None
    llm_provider: str = "groq"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma3:4b"
    ollama_context_tokens: int = 12288
    azure_speech_key: str = field(default="", repr=False)
    azure_speech_region: str = ""

    @property
    def usek_source(self) -> Path:
        return self.usek_crawl_dir or self.data_dir / "usek" / "full"

    @property
    def usek_package(self) -> Path:
        if self.usek_prepared_dir:
            return self.usek_prepared_dir
        if self.usek_crawl_dir:
            return self.usek_crawl_dir.parent / "prepared"
        return self.data_dir / "presentations" / "usek-full"

    @classmethod
    def from_env(cls) -> Settings:
        configured_data_dir = os.getenv("RAG_DATA_DIR", "").strip()
        data_dir = (
            Path(os.path.expandvars(configured_data_dir)).expanduser()
            if configured_data_dir
            else default_data_dir()
        )
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
            ollama_model=os.getenv("OLLAMA_MODEL", "gemma3:4b").strip(),
            ollama_context_tokens=int(os.getenv("OLLAMA_CONTEXT_TOKENS", "12288")),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            azure_speech_key=os.getenv("AZURE_SPEECH_KEY", "").strip(),
            azure_speech_region=os.getenv("AZURE_SPEECH_REGION", "").strip().lower(),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
            embedding_device=os.getenv("EMBEDDING_DEVICE", "auto").strip(),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
            data_dir=data_dir,
            usek_crawl_dir=(
                Path(os.path.expandvars(os.environ["USEK_CRAWL_DIR"])).expanduser()
                if os.getenv("USEK_CRAWL_DIR", "").strip()
                else None
            ),
            usek_prepared_dir=(
                Path(os.path.expandvars(os.environ["USEK_PREPARED_DIR"])).expanduser()
                if os.getenv("USEK_PREPARED_DIR", "").strip()
                else None
            ),
        )
