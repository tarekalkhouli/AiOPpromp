"""Read the text out of an uploaded PDF."""
import re

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class PaperReadError(ValueError):
    """Explain why an uploaded paper cannot be used."""


def extract_text(file) -> str:
    """Return all text in the PDF as one string (file = path or file-like object)."""
    try:
        reader = PdfReader(file)
        if reader.is_encrypted and not reader.decrypt(""):
            raise PaperReadError("This PDF is password-protected. Upload an unlocked copy.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PaperReadError:
        raise
    except (PyPdfError, OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise PaperReadError("This PDF could not be read. Try downloading it again or uploading another PDF.") from exc
    text = "\n\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)       # collapse repeated spaces
    text = re.sub(r"\n{3,}", "\n\n", text)    # collapse empty lines
    text = text.strip()
    if not text:
        raise PaperReadError("No selectable text was found. Use a text-based PDF or run OCR on the scan first.")
    return text


def rough_token_count(text: str) -> int:
    """Very rough estimate: about 4 characters per token for English text."""
    return len(text) // 4
