"""Document loading and deterministic passage-level chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PASSAGE_ID_RE = re.compile(r"^\[([A-Za-z0-9_-]+)\]\s*(.+)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_name: str
    text: str


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text exceeding chunk_size with character overlap on word boundaries."""
    if len(text) <= chunk_size:
        return [text]

    parts: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            space_pos = text.rfind(" ", start, end)
            if space_pos > start + chunk_size // 2:
                end = space_pos
        part = text[start:end].strip()
        if part:
            parts.append(part)
        if end >= len(text):
            break
        start = max(start + 1, end - chunk_overlap)
    return parts


def load_and_chunk_docs(
    docs_dir: Path,
    chunk_size: int = 420,
    chunk_overlap: int = 60,
) -> list[Chunk]:
    """Load Markdown/text documents from docs_dir and split into cited chunks.

    If a paragraph begins with an explicit `[DOC1-P01]` tag, that ID is preserved
    as the chunk_id (or suffixed `-a`, `-b` if split due to chunk_size). Otherwise
    a deterministic `<stem>_P01` ID is assigned.
    """
    chunks: list[Chunk] = []
    if not docs_dir.exists():
        return chunks

    files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    for path in files:
        content = path.read_text(encoding="utf-8")
        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
        auto_idx = 1
        for block in raw_blocks:
            # Skip pure markdown headings
            if block.startswith("#") and "\n" not in block:
                continue
            cleaned = re.sub(r"\s+", " ", block).strip()
            match = PASSAGE_ID_RE.match(cleaned)
            if match:
                base_id, body = match.group(1), match.group(2).strip()
            else:
                base_id = f"{path.stem}_P{auto_idx:02d}"
                body = cleaned
                auto_idx += 1

            sub_parts = _split_long_text(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            if len(sub_parts) == 1:
                chunks.append(Chunk(chunk_id=base_id, doc_name=path.name, text=sub_parts[0]))
            else:
                for i, part in enumerate(sub_parts):
                    suffix = chr(ord("a") + i)
                    chunks.append(
                        Chunk(chunk_id=f"{base_id}-{suffix}", doc_name=path.name, text=part)
                    )
    return chunks
