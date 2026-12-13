"""Split long documents into overlapping chunks that are small enough to search and to fit in a prompt."""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str  # human-readable name of the document
    url: str  # where a student can read the original
    index: int  # position of this chunk within its document

    @property
    def id(self) -> str:
        return f"{self.source}::{self.index}"


def clean_text(text: str) -> str:
    """Collapse runs of spaces and blank lines left over from web pages and PDFs."""
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of about `chunk_size` characters.

    Chunks end at a paragraph or sentence break where possible, and each chunk
    repeats the last `overlap` characters of the previous one, so an answer that
    straddles a boundary is still found whole in at least one chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = clean_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer to cut at a paragraph, then a sentence, then a space,
            # but only in the second half of the window so chunks stay big.
            window = text[start:end]
            for sep in ("\n\n", "\n", "。", ". ", "! ", "? ", " "):
                cut = window.rfind(sep)
                if cut > chunk_size // 2:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(text: str, source: str, url: str, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    return [
        Chunk(text=piece, source=source, url=url, index=i)
        for i, piece in enumerate(split_text(text, chunk_size, overlap))
    ]
