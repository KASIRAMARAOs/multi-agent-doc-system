"""
Document Parser Service
Handles extraction of raw text from PDF, DOCX, and TXT files.
Splits text into overlapping chunks for LLM context windows.
"""
import os
import io
import chardet
import logging
from typing import List, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentParseError(Exception):
    pass


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text from plain text file with encoding detection."""
    detected = chardet.detect(file_bytes)
    encoding = detected.get("encoding") or "utf-8"
    try:
        return file_bytes.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        return file_bytes.decode("utf-8", errors="replace")


def extract_text_from_pdf(file_bytes: bytes) -> Tuple[str, int]:
    """Extract text from PDF, return (text, page_count)."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(f"[Page {i+1}]\n{text}")
            except Exception as e:
                logger.warning(f"Failed to extract page {i+1}: {e}")
        return "\n\n".join(pages), len(reader.pages)
    except Exception as e:
        raise DocumentParseError(f"PDF parsing failed: {e}")


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX file preserving paragraph structure."""
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(io.BytesIO(file_bytes))
        paragraphs = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)
        # Also extract from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs)
    except Exception as e:
        raise DocumentParseError(f"DOCX parsing failed: {e}")


def parse_document(file_bytes: bytes, file_type: str) -> Tuple[str, int, int]:
    """
    Parse a document and return (raw_text, page_count, word_count).
    file_type: 'pdf', 'txt', 'docx', 'md'
    """
    file_type = file_type.lower().lstrip(".")

    if file_type == "pdf":
        text, pages = extract_text_from_pdf(file_bytes)
    elif file_type in ("txt", "text", "md", "markdown", "rst", "log", "csv"):
        text = extract_text_from_txt(file_bytes)
        pages = max(1, len(text) // 3000)
    elif file_type in ("docx", "doc"):
        text = extract_text_from_docx(file_bytes)
        pages = max(1, len(text) // 3000)
    else:
        raise DocumentParseError(f"Unsupported file type: {file_type}")

    # Clean up whitespace
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = "\n\n".join(block for block in text.split("\n\n") if block.strip())

    words = len(text.split())
    return text, pages, words


def chunk_text(text: str, chunk_size: int = 3000, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks for LLM processing.
    Tries to split on paragraph boundaries first, then sentence boundaries.
    """
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:])
            break

        # Try to split at paragraph boundary
        split_pos = text.rfind("\n\n", start, end)
        if split_pos == -1 or split_pos <= start:
            # Try sentence boundary
            split_pos = text.rfind(". ", start + chunk_size // 2, end)
            if split_pos == -1 or split_pos <= start:
                # Hard split
                split_pos = end

        chunk = text[start:split_pos].strip()
        if chunk:
            chunks.append(chunk)

        start = max(start + 1, split_pos - overlap)

    return [c for c in chunks if c.strip()]


def get_context_for_llm(text: str, max_chars: int = 12000) -> str:
    """
    Get a representative context window from a document for LLM agents.
    For large docs, uses beginning + middle + end strategy.
    """
    if len(text) <= max_chars:
        return text

    # Take first 40%, last 30%, middle 30%
    first = text[:int(max_chars * 0.4)]
    last = text[-int(max_chars * 0.3):]
    mid_start = len(text) // 2 - int(max_chars * 0.15)
    mid_end = len(text) // 2 + int(max_chars * 0.15)
    middle = text[mid_start:mid_end]

    return (
        f"{first}\n\n[... document continues ...]\n\n"
        f"{middle}\n\n[... document continues ...]\n\n"
        f"{last}"
    )
