"""Scientific RAG helpers for citation-aware ingestion and retrieval.

The functions in this module deliberately avoid framework dependencies so they
can be tested without a live Supabase, OpenAI, or LangChain environment. They
operate on LangChain-like document objects with ``page_content`` and
``metadata`` attributes.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import re
from typing import Any, Iterable


SCIENTIFIC_SECTION_ALIASES = {
    "abstract": "Abstract",
    "summary": "Abstract",
    "introduction": "Introduction",
    "background": "Background",
    "related work": "Related Work",
    "methods": "Methods",
    "method": "Methods",
    "methodology": "Methods",
    "materials and methods": "Methods",
    "experimental setup": "Methods",
    "experiments": "Experiments",
    "results": "Results",
    "findings": "Results",
    "discussion": "Discussion",
    "limitations": "Limitations",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "references": "References",
}

SECTION_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?("
    + "|".join(re.escape(section) for section in sorted(SCIENTIFIC_SECTION_ALIASES, key=len, reverse=True))
    + r")\s*:?\s*$",
    re.IGNORECASE,
)


@dataclass
class ScientificChunk:
    content: str
    metadata: dict[str, Any]


def _metadata(document: Any) -> dict[str, Any]:
    value = getattr(document, "metadata", {}) or {}
    return dict(value)


def _content(document: Any) -> str:
    return str(getattr(document, "page_content", "") or "")


def _clone_document(document: Any, content: str, metadata: dict[str, Any]) -> Any:
    try:
        cloned = copy(document)
        cloned.page_content = content
        cloned.metadata = metadata
        return cloned
    except Exception:
        return ScientificChunk(content=content, metadata=metadata)


def normalize_citation(citation: Any) -> dict[str, Any]:
    if not isinstance(citation, dict):
        return {"title": "", "year": 0, "authors": []}

    authors = citation.get("authors") or []
    normalized_authors = []
    for author in authors:
        if isinstance(author, dict):
            name = author.get("name") or author.get("author") or ""
        else:
            name = str(author)
        if name:
            normalized_authors.append(name)

    year = citation.get("year") or 0
    try:
        year = int(year)
    except (TypeError, ValueError):
        year = 0

    return {
        "title": citation.get("title") or citation.get("name") or "",
        "year": year,
        "authors": normalized_authors,
        "doi": citation.get("doi") or citation.get("DOI") or "",
        "url": citation.get("url") or "",
    }


def citation_key(citation: dict[str, Any], fallback: str = "source") -> str:
    authors = citation.get("authors") or []
    first_author = str(authors[0]).split()[-1] if authors else fallback
    first_author = re.sub(r"[^A-Za-z0-9]+", "", first_author) or fallback
    year = citation.get("year") or "n.d."
    return f"{first_author}{year}"


def normalize_section_name(value: str | None) -> str:
    if not value:
        return "Body"
    return SCIENTIFIC_SECTION_ALIASES.get(value.strip().lower(), value.strip().title())


def detect_section(line: str) -> str | None:
    match = SECTION_HEADING_RE.match(line.strip())
    if not match:
        return None
    return normalize_section_name(match.group(1))


def _iter_paragraphs(text: str) -> Iterable[str]:
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if paragraph:
            yield paragraph


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    return text[-overlap:].lstrip()


def split_scientific_text(text: str, max_chars: int = 2000, overlap: int = 160) -> list[tuple[str, str]]:
    """Split text into section-aware chunks while preserving local context."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    chunks: list[tuple[str, str]] = []
    current_section = "Body"
    current_parts: list[str] = []

    def flush() -> None:
        nonlocal current_parts
        content = "\n\n".join(part for part in current_parts if part).strip()
        if content:
            chunks.append((content, current_section))
        current_parts = []

    for paragraph in _iter_paragraphs(text):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if len(lines) == 1:
            section = detect_section(lines[0])
            if section:
                flush()
                current_section = section
                current_parts = [lines[0]]
                continue

        tentative = "\n\n".join([*current_parts, paragraph]).strip()
        if current_parts and len(tentative) > max_chars:
            previous = "\n\n".join(current_parts).strip()
            chunks.append((previous, current_section))
            tail = _overlap_tail(previous, overlap)
            current_parts = [tail, paragraph] if tail else [paragraph]
        else:
            current_parts.append(paragraph)

    flush()
    return chunks


def build_chunk_metadata(
    base_metadata: dict[str, Any],
    citation: dict[str, Any],
    section: str,
    chunk_index: int,
    source_type: str,
) -> dict[str, Any]:
    key = citation_key(citation, fallback=source_type)
    page_number = base_metadata.get("page_number") or base_metadata.get("page")
    locator = f"p. {page_number}" if page_number else section

    return {
        **base_metadata,
        "rag_source_type": source_type,
        "scientific_section": section,
        "scientific_chunk_index": chunk_index,
        "citation": citation,
        "citation_key": key,
        "citation_locator": locator,
        "provenance": {
            "source_type": source_type,
            "source_id": base_metadata.get("sourceId") or base_metadata.get("source_id") or base_metadata.get("upload_id"),
            "page_number": page_number,
            "section": section,
            "citation_key": key,
        },
    }


def build_scientific_chunks(
    documents: Iterable[Any],
    citation: Any,
    max_chars: int = 2000,
    overlap: int = 160,
    source_type: str = "upload",
) -> list[Any]:
    """Return document chunks with scientific section and citation metadata."""
    normalized_citation = normalize_citation(citation)
    chunks: list[Any] = []

    for document in documents:
        base_metadata = _metadata(document)
        text = clean_scientific_text(_content(document))
        if not text:
            continue

        split_chunks = split_scientific_text(text, max_chars=max_chars, overlap=overlap)
        for content, section in split_chunks:
            metadata = build_chunk_metadata(
                base_metadata=base_metadata,
                citation=normalized_citation,
                section=section,
                chunk_index=len(chunks),
                source_type=source_type,
            )
            chunks.append(_clone_document(document, content, metadata))

    return chunks


def clean_scientific_text(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)
    lines = []
    for line in text.splitlines():
        stripped = re.sub(r"[ \t]+", " ", line).strip()
        if not stripped:
            lines.append("")
            continue
        if detect_section(stripped):
            if lines and lines[-1]:
                lines.append("")
            lines.extend([stripped, ""])
            continue
        lines.append(stripped)

    text = "\n".join(lines)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_scientific_context(chunks: Iterable[Any], max_chars: int = 8000) -> str:
    """Format retrieved chunks for an LLM prompt with stable citation labels."""
    parts: list[str] = []
    total = 0

    for index, chunk in enumerate(chunks, 1):
        metadata = _metadata(chunk)
        citation = normalize_citation(metadata.get("citation"))
        key = metadata.get("citation_key") or citation_key(citation)
        locator = metadata.get("citation_locator") or metadata.get("scientific_section") or "source"
        title = citation.get("title") or metadata.get("title") or "Untitled source"
        content = _content(chunk)
        block = f"[{index}] {key}, {locator}: {title}\n{content}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n\n".join(parts)
