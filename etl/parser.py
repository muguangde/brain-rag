"""Document parsing: PDF, Word, Excel -> Markdown."""
import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from unstructured.partition.auto import partition
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False


def _clean_text(text: str) -> str:
    """Remove noise, normalize encoding."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_to_markdown(file_path: str) -> str:
    """
    Parse document to Markdown.
    Supports PDF, Word (.docx), Excel, plain text.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()

    if ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return _clean_text(f.read())

    if UNSTRUCTURED_AVAILABLE:
        elements = partition(filename=str(path))
        parts = []
        for el in elements:
            if hasattr(el, "text"):
                parts.append(str(el))
            else:
                parts.append(str(el))
        return _clean_text("\n\n".join(parts))

    raise ValueError(f"Unsupported format: {ext}. Install 'unstructured' for PDF/Word/Excel.")


def get_supported_extensions() -> list:
    """Return list of supported file extensions."""
    if UNSTRUCTURED_AVAILABLE:
        return [".pdf", ".docx", ".xlsx", ".md", ".txt"]
    return [".md", ".txt"]
