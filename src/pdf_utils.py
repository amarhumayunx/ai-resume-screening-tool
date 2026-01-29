"""
PDF text extraction for resume uploads.
"""
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


def extract_text_from_pdf(source: Union[str, Path, bytes]) -> str:
    """
    Extract text from a PDF file or bytes.
    Returns concatenated page text. Raises on failure.
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("Install pdfplumber: pip install pdfplumber") from None

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        with pdfplumber.open(path) as pdf:
            chunks = [p.extract_text() or "" for p in pdf.pages]
    elif isinstance(source, (bytes, bytearray)):
        import io
        with pdfplumber.open(io.BytesIO(source)) as pdf:
            chunks = [p.extract_text() or "" for p in pdf.pages]
    else:
        raise TypeError("source must be path or bytes")

    text = "\n".join(c for c in chunks if c and c.strip())
    logger.info("Extracted %d chars from PDF", len(text))
    return text
