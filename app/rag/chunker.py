"""Chunking: split a `LoadedDocument` into overlapping `DocumentChunk`s.

This is **step 3** of the RAG pipeline:

    Document -> Load -> Clean -> [SPLIT] -> Embed -> Store

## Why chunk at all?

1. **Embedding quality.** An embedding model compresses text into one vector.
   Averaging a 40-page policy into a single vector produces a blurry "average
   meaning" that matches nothing well. Focused chunks produce sharp vectors.
2. **Context window limits.** We can only send so much text to the LLM.
   Retrieving 4 relevant chunks beats sending the whole corpus.
3. **Citation precision.** "Page 3, section 3" is far more useful than
   "somewhere in hr_leave_policy.md".

## Why overlap?

A sentence that answers the question may straddle a chunk boundary. If we cut
strictly, that sentence is split across two chunks and neither embeds well.
Overlapping the tail of one chunk onto the head of the next preserves
boundary-spanning meaning (e.g. "employees may carry forward up to 5 days").
Typical overlap is 10-20% of chunk size.

## Why split on paragraphs first?

Cutting mid-sentence damages meaning and looks bad in citations. We split on
blank lines (paragraphs) where possible, and only fall back to hard character
cuts for a paragraph that is itself larger than the chunk size.

## Chunk ids

`chunk_id` is a deterministic hash of (source path, page, chunk index). That
means re-ingesting the same file produces the *same* ids, so the vector store
upserts instead of accumulating duplicates.
"""

from __future__ import annotations

import hashlib

from app.config import get_settings
from app.logging_config import get_logger
from app.models.schemas import DocumentChunk, DocumentMetadata
from app.rag.loader import LoadedDocument

logger = get_logger(__name__)


def make_chunk_id(source: str, page_number: int | None, index: int, text: str) -> str:
    """Build a stable, collision-resistant id for a chunk.

    Deterministic on purpose: the same document chunk always gets the same id,
    which makes re-ingestion idempotent.
    """
    fingerprint = f"{source}|{page_number}|{index}|{text[:120]}"
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    return f"chunk_{digest[:24]}"


def split_into_windows(
    text: str, chunk_size: int, overlap: int
) -> list[str]:
    """Split text into overlapping windows, preferring paragraph boundaries.

    Args:
        text: Cleaned document text.
        chunk_size: Target maximum characters per chunk.
        overlap: Characters of overlap between consecutive chunks.

    Returns:
        A list of chunk strings, in document order.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Split on blank lines -> paragraphs. This keeps semantic units intact.
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[str] = []
    current = ""

    def flush() -> None:
        """Push the current buffer as a chunk and seed the next with its tail."""
        nonlocal current
        if not current.strip():
            return
        chunks.append(current.strip())
        # Carry the last `overlap` characters into the next chunk so meaning
        # spanning the boundary is not lost.
        current = current[-overlap:] if overlap > 0 else ""

    for paragraph in paragraphs:
        # A paragraph that alone exceeds chunk_size must be hard-split.
        if len(paragraph) > chunk_size:
            flush()
            for i in range(0, len(paragraph), chunk_size - overlap):
                piece = paragraph[i : i + chunk_size]
                if piece.strip():
                    chunks.append(piece.strip())
            current = ""
            continue

        # Would adding this paragraph overflow the current chunk?
        candidate_len = len(current) + len(paragraph) + (2 if current else 0)
        if candidate_len > chunk_size and current:
            flush()

        current = f"{current}\n\n{paragraph}" if current else paragraph

    flush()

    # Drop any duplicates created by the overlap tail, and any tiny remainders.
    deduped: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        key = chunk.strip()
        if len(key) < 20 or key in seen:
            continue
        seen.add(key)
        deduped.append(key)

    return deduped


def chunk_document(
    document: LoadedDocument,
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[DocumentChunk]:
    """Turn one loaded document into many metadata-carrying chunks.

    Args:
        document: Output of `app.rag.loader.load_document`.
        chunk_size: Override the configured chunk size (useful in tests).
        overlap: Override the configured overlap.

    Returns:
        Chunks in document order. Empty list for an empty document.
    """
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.rag_chunk_size
    lap = overlap if overlap is not None else settings.rag_chunk_overlap

    # For paginated formats we chunk each page separately, so every chunk can
    # carry the correct page number for its citation.
    pages = document.page_texts or [document.text]

    chunks: list[DocumentChunk] = []
    index = 0

    for page_offset, page_text in enumerate(pages):
        if not page_text.strip():
            continue

        page_number = page_offset + 1 if len(pages) > 1 else None

        for piece in split_into_windows(page_text, size, lap):
            metadata = DocumentMetadata(
                document_name=document.metadata.document_name,
                document_type=document.metadata.document_type,
                page_number=page_number,
                department=document.metadata.department,
                source=document.metadata.source,
                created_date=document.metadata.created_date,
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(
                        document.metadata.source, page_number, index, piece
                    ),
                    text=piece,
                    metadata=metadata,
                )
            )
            index += 1

    logger.debug(
        "Chunked %s into %d chunks (size=%d, overlap=%d)",
        document.metadata.document_name,
        len(chunks),
        size,
        lap,
    )
    return chunks
