"""Document loading: turn files on disk into `LoadedDocument` objects.

This is **step 1** of the RAG pipeline:

    Document -> [LOAD] -> Clean -> Split -> Embed -> Store

A `LoadedDocument` is the *whole* file plus its metadata. Chunking (step 3)
happens later in `chunker.py`, because splitting depends on chunk-size
settings that the loader should not care about.

Supported formats:
    .pdf   read page by page (so we can cite "page 3")
    .docx  read paragraph by paragraph
    .txt   read as plain text
    .md    read as plain text (Markdown is already readable)

Design notes:
- Every loader returns `LoadResult` rather than raising, so one corrupt file
  in a folder of 500 does not abort the whole ingestion run. The caller
  decides what to do with the errors.
- `page_number` is only meaningful for PDFs. For other formats we leave it
  `None` and the citation simply omits a page.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from app.logging_config import get_logger
from app.models.schemas import DocumentMetadata

logger = get_logger(__name__)

# Extensions we know how to read.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown"})

# Substrings in the filename or folder that hint at a department. Used only as
# a *fallback* when the document does not declare its own department, and only
# for display/citation purposes - never for access control.
_DEPARTMENT_HINTS: dict[str, str] = {
    "hr": "HR",
    "human": "HR",
    "leave": "HR",
    "policy": "HR",
    "finance": "Finance",
    "invoice": "Finance",
    "revenue": "Finance",
    "sales": "Sales",
    "customer": "Sales",
    "support": "Support",
    "ticket": "Support",
    "engineering": "Engineering",
    "security": "Security",
    "compliance": "Compliance",
    "legal": "Legal",
}


class LoadedDocument(BaseModel):
    """A fully loaded file, before chunking.

    Attributes:
        text: The whole document text, with cleaning already applied.
        metadata: Provenance information used later for citations.
        page_texts: When the format has pages (PDF/DOCX-by-page), the text of
            each page in order. Empty for flat formats.
    """

    text: str
    metadata: DocumentMetadata
    page_texts: list[str] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """True when the file contained no usable text."""
        return not self.text.strip()


class LoadResult(BaseModel):
    """Outcome of loading one file. Never raises; carries errors instead."""

    source: str
    document: LoadedDocument | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.document is not None and self.error is None


# ===========================================================================
# Text cleaning
# ===========================================================================
def clean_text(text: str) -> str:
    """Normalise raw extracted text.

    Why this matters: PDF and DOCX extraction is messy. It commonly produces
    hard-wrapped lines, repeated spaces, ligature characters, and stray
    control characters. Cleaning before chunking means:
    - chunk boundaries fall on real sentence/paragraph breaks,
    - embeddings are not polluted by formatting noise,
    - citations look readable.

    What we do NOT do: remove content. We collapse whitespace and drop
    non-printable characters, nothing else.
    """
    if not text:
        return ""

    # 1. Normalise line endings so we can reason about \n consistently.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Remove control characters (except tab and newline) that PDF
    #    extraction sometimes emits.
    text = "".join(
        ch for ch in text if ch == "\n" or ch == "\t" or ch.isprintable()
    )

    # 3. Replace non-breaking spaces and other odd spacing with a normal space.
    text = text.replace("\xa0", " ").replace("\u200b", "")

    # 4. Collapse runs of spaces/tabs into one space (per line).
    lines = []
    for raw_line in text.split("\n"):
        line = " ".join(raw_line.split())
        lines.append(line)

    # 5. Collapse 3+ blank lines into exactly one blank line, keeping
    #    paragraph structure that helps the chunker.
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if line:
            blank_run = 0
            cleaned_lines.append(line)
        else:
            blank_run += 1
            if blank_run == 1:
                cleaned_lines.append("")

    return "\n".join(cleaned_lines).strip()


# ===========================================================================
# Metadata helpers
# ===========================================================================
def infer_department(path: Path) -> str:
    """Guess a department from the file/folder name.

    This is a *convenience* default only. If it guesses wrong nothing breaks -
    the department appears in the citation and nothing else. Real access
    control belongs in the Oracle layer, not here.
    """
    haystack = f"{path.parent.name} {path.stem}".lower()
    for hint, department in _DEPARTMENT_HINTS.items():
        if hint in haystack:
            return department
    return "general"


def is_supported(path: Path) -> bool:
    """True when we have a loader for this file type."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def _file_created_date(path: Path) -> date | None:
    """Best-effort file creation/modification date."""
    try:
        return date.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None


# ===========================================================================
# Format-specific loaders
# ===========================================================================
def _load_pdf(path: Path) -> tuple[str, list[str]]:
    """Extract text page by page from a PDF.

    Returns (full_text, page_texts). `pypdf` is imported lazily so the rest of
    the app imports fine even if the PDF dependency is missing.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "PDF support requires the 'pypdf' package. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001 - one bad page shouldn't fail the file
            logger.warning("Failed to extract a page from %s: %s", path.name, exc)
            pages.append("")

    return "\n\n".join(pages), pages


def _load_docx(path: Path) -> tuple[str, list[str]]:
    """Extract text from a Word document, paragraph by paragraph.

    DOCX has no real "pages" - pagination is a rendering concern - so we
    produce paragraph texts instead and report a single logical page.
    """
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "DOCX support requires 'python-docx'. Install it with: pip install python-docx"
        ) from exc

    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs]

    # Tables are common in policy documents; include their cell text too.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    text = "\n".join(paragraphs)
    return text, [text]


def _load_text(path: Path) -> tuple[str, list[str]]:
    """Read a plain-text or Markdown file.

    `errors="replace"` keeps a wrongly-encoded file usable instead of raising -
    important when ingesting a folder of documents from many sources.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    return text, [text]


def _extract(path: Path) -> tuple[str, list[str]]:
    """Dispatch to the right loader based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix in {".txt", ".md", ".markdown"}:
        return _load_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")


# ===========================================================================
# Public API
# ===========================================================================
def load_document(path: Path, *, department: str | None = None) -> LoadedDocument:
    """Load and clean a single document.

    Args:
        path: File to load.
        department: Override the auto-detected department.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the extension is unsupported.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if not is_supported(path):
        raise ValueError(
            f"Unsupported file type '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    raw_text, page_texts = _extract(path)
    cleaned = clean_text(raw_text)

    metadata = DocumentMetadata(
        document_name=path.name,
        document_type=path.suffix.lower().lstrip("."),
        page_number=None,  # assigned per-chunk later, when chunking page texts
        department=department or infer_department(path),
        source=str(path.resolve()),
        created_date=_file_created_date(path),
    )

    return LoadedDocument(
        text=cleaned,
        metadata=metadata,
        page_texts=[clean_text(p) for p in page_texts],
    )


def load_document_safe(path: Path, *, department: str | None = None) -> LoadResult:
    """Load a document without raising - errors are returned in `LoadResult`.

    Use this when ingesting a whole folder so a single bad file is reported
    rather than aborting the run.
    """
    try:
        document = load_document(path, department=department)
    except Exception as exc:  # noqa: BLE001 - deliberate: report, don't crash
        logger.warning("Could not load %s: %s", path, exc)
        return LoadResult(source=str(path), error=f"{type(exc).__name__}: {exc}")
    return LoadResult(source=str(path), document=document)


def discover_documents(root: Path) -> list[Path]:
    """Recursively find all supported documents under `root`, sorted by path.

    Sorting matters: it makes ingestion deterministic, so re-running produces
    the same chunk ids and the vector store stays stable.
    """
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        (p for p in root.rglob("*") if p.is_file() and is_supported(p)),
        key=lambda p: str(p).lower(),
    )
