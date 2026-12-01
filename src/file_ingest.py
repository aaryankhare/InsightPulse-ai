"""Document ingestion (PDF, DOCX, TXT/MD) and upload size validation."""

from __future__ import annotations

import io
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from pypdf import PdfReader

MB = 1024 * 1024
MAX_DOCUMENT_MB = 20
MAX_MEDIA_MB = 25
MAX_DOCUMENT_BYTES = MAX_DOCUMENT_MB * MB
MAX_MEDIA_BYTES = MAX_MEDIA_MB * MB

DOCUMENT_EXTENSIONS = ("pdf", "docx", "txt", "md")
AUDIO_EXTENSIONS = ("mp3", "wav", "m4a", "ogg", "flac", "webm")
VIDEO_EXTENSIONS = ("mp4", "webm", "mpeg")
MEDIA_EXTENSIONS = tuple(dict.fromkeys(AUDIO_EXTENSIONS + VIDEO_EXTENSIONS))

_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def format_size_mb(size_bytes: int) -> str:
    """Return a human-readable size string in MB."""
    return f"{size_bytes / MB:.2f} MB"


def validate_upload_size(file_bytes: bytes, filename: str, max_bytes: int) -> None:
    """Ensure uploaded bytes are non-empty and within the configured size limit."""
    if not file_bytes:
        raise ValueError(f"'{filename}' is empty.")
    if len(file_bytes) > max_bytes:
        limit_mb = max_bytes // MB
        raise ValueError(
            f"'{filename}' is {format_size_mb(len(file_bytes))}, which exceeds the {limit_mb} MB limit."
        )


def _extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[str] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    extracted = "\n\n".join(pages).strip()
    if not extracted:
        raise ValueError(
            "No selectable text found in this PDF. If it is a scanned PDF, please paste the text directly."
        )
    return extracted


def _extract_docx_text(file_bytes: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise ValueError("Invalid .docx file: missing word/document.xml.")
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid or corrupted .docx file.") from exc

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.iter(f"{_WORD_NS}p"):
        runs = [node.text for node in para.iter(f"{_WORD_NS}t") if node.text]
        line = "".join(runs).strip()
        if line:
            paragraphs.append(line)

    extracted = "\n".join(paragraphs).strip()
    if not extracted:
        raise ValueError("No text found inside this .docx document.")
    return extracted


def _extract_plain_text(file_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = file_bytes.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Could not decode text file encoding.")

    if not text:
        raise ValueError("No text found in the uploaded file.")
    return text


def extract_text_from_document(file_bytes: bytes, filename: str) -> str:
    """Validate document size (<= 20 MB) and extract text from PDF, DOCX, TXT, or MD."""
    validate_upload_size(file_bytes, filename, MAX_DOCUMENT_BYTES)
    ext = Path(filename).suffix.lower().lstrip(".")

    if ext == "pdf":
        return _extract_pdf_text(file_bytes)
    if ext == "docx":
        return _extract_docx_text(file_bytes)
    if ext in ("txt", "md"):
        return _extract_plain_text(file_bytes)
    if ext == "doc":
        raise ValueError(
            "Legacy .doc binary files are not supported. Please save as .docx, .pdf, or .txt."
        )
    raise ValueError(
        f"Unsupported document type '.{ext}'. Allowed: {', '.join(DOCUMENT_EXTENSIONS)}."
    )
