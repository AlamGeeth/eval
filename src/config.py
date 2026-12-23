"""Centralized configuration for the Mentimeter live-quiz agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_gemini_api_key() -> str:
    """Read Gemini API key from env (supports both `Gemini` and `GEMINI_API_KEY`)."""
    return (
        os.getenv("Gemini")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()


@dataclass
class Settings:
    # Auth
    gemini_api_key: str = field(default_factory=_get_gemini_api_key)

    # Models
    primary_model: str = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
    race_model: str | None = os.getenv("RACE_MODEL") or None
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

    # Timing & Resilience
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "8.0"))
    max_llm_retries: int = int(os.getenv("MAX_LLM_RETRIES", "2"))
    max_join_retries: int = int(os.getenv("MAX_JOIN_RETRIES", "3"))
    poll_interval_seconds: float = float(os.getenv("POLL_INTERVAL_SECONDS", "0.5"))
    min_submit_buffer_seconds: float = float(
        os.getenv("MIN_SUBMIT_BUFFER_SECONDS", "1.5")
    )

    # RAG Settings
    docs_dir: Path = PROJECT_ROOT / "docs"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    collection_name: str = os.getenv("CHROMA_COLLECTION", "menti_docs")
    retrieval_strategy: str = os.getenv("RETRIEVAL_STRATEGY", "hybrid")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "420"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "60"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    # Normalized relevance score thresholds (strategy-specific defaults in retriever)
    min_retrieval_score: float | None = None
    confidence_threshold: str = os.getenv("CONFIDENCE_THRESHOLD", "medium")

    # Browser & Logging
    menti_url: str = os.getenv("MENTI_URL", "https://www.menti.com")
    headless: bool = os.getenv("HEADLESS", "false").lower() == "true"
    runs_dir: Path = PROJECT_ROOT / "runs"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    def ensure_dirs(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
