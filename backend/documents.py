"""Safe text extraction from uploaded PDF / DOCX job descriptions.

Uploads are untrusted: we enforce size, type (extension + magic bytes), page and
decompression limits, and never execute anything from the file. Extracted text
is later passed to the LLM only as delimited data (see prompts.wrap_untrusted_jd).
"""
from __future__ import annotations

import io
import os
import zipfile

from fastapi import HTTPException, UploadFile

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MAX_PDF_PAGES = 15
MAX_DOCX_UNCOMPRESSED = 20 * 1024 * 1024  # zip-bomb guard


class BadUpload(HTTPException):
    def __init__(self, message: str, status: int = 400):
        super().__init__(status_code=status, detail=message)


async def read_limited(file: UploadFile) -> bytes:
    data = bytearray()
    while chunk := await file.read(64 * 1024):
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise BadUpload(f"File is too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).", 413)
    if not data:
        raise BadUpload("The uploaded file is empty.")
    return bytes(data)


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise BadUpload("Password-protected PDFs are not supported.")
        pages = reader.pages[:MAX_PDF_PAGES]
        return "\n".join((p.extract_text() or "") for p in pages)
    except BadUpload:
        raise
    except (PyPdfError, ValueError, KeyError, OSError, RecursionError):
        raise BadUpload("I couldn't read that PDF. Try another file or paste the text instead.", 422)


def _extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if sum(i.file_size for i in zf.infolist()) > MAX_DOCX_UNCOMPRESSED:
                raise BadUpload("That document is too large to process.", 413)
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    except BadUpload:
        raise
    except Exception:  # noqa: BLE001 - python-docx raises many types on corrupt files
        raise BadUpload("I couldn't read that Word document. Try another file or paste the text instead.", 422)


def extract_text(filename: str, data: bytes) -> str:
    """Sync (CPU-bound) - call via run_in_threadpool."""
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        if not data.startswith(b"%PDF"):
            raise BadUpload("That file doesn't look like a valid PDF.")
        text = _extract_pdf(data)
    elif name.endswith(".docx"):
        if not data.startswith(b"PK"):
            raise BadUpload("That file doesn't look like a valid .docx document.")
        text = _extract_docx(data)
    else:
        raise BadUpload("Unsupported file type. Please upload a .pdf or .docx file.", 415)
    text = text.replace("\x00", "").strip()
    if len(text) < 30:
        raise BadUpload(
            "I couldn't find readable text in that file (scanned image PDFs aren't supported). Paste the text instead.",
            422,
        )
    return text
