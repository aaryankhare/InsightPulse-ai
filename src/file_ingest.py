"""Document ingestion (PDF, DOCX, TXT/MD), media compression/chunking, and upload validation."""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from pypdf import PdfReader

MB = 1024 * 1024
MAX_DOCUMENT_MB = 20
MAX_MEDIA_MB = 200
WHISPER_LIMIT_MB = 25
WHISPER_SAFE_MB = 24

MAX_DOCUMENT_BYTES = MAX_DOCUMENT_MB * MB
MAX_MEDIA_BYTES = MAX_MEDIA_MB * MB
WHISPER_SAFE_BYTES = WHISPER_SAFE_MB * MB

DOCUMENT_EXTENSIONS = ("pdf", "docx", "txt", "md")
AUDIO_EXTENSIONS = ("mp3", "wav", "m4a", "ogg", "flac", "webm")
VIDEO_EXTENSIONS = ("mp4", "mov", "mkv", "avi", "webm", "mpeg")
MEDIA_EXTENSIONS = tuple(dict.fromkeys(AUDIO_EXTENSIONS + VIDEO_EXTENSIONS))
WHISPER_NATIVE_EXTENSIONS = {"mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm", "ogg", "flac"}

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


def get_ffmpeg_executable() -> str:
    """Locate system ffmpeg or the bundled imageio-ffmpeg binary."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg is not available to compress or split files larger than 25 MB."
        ) from exc


def prepare_media_chunks_for_whisper(
    media_bytes: bytes,
    filename: str,
    *,
    max_chunk_bytes: int = WHISPER_SAFE_BYTES,
    chunk_seconds: int = 1200,
) -> list[tuple[str, bytes]]:
    """
    Validate media size (<= 200 MB) and prepare <= 24 MB chunks for Whisper.

    Small Whisper-native files pass through untouched. Larger files or containers
    like .mov/.mkv/.avi have their speech audio extracted to mono 64 kbps MP3 and,
    if still above max_chunk_bytes, split into sequential MP3 chunks.
    """
    validate_upload_size(media_bytes, filename, MAX_MEDIA_BYTES)
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in MEDIA_EXTENSIONS:
        raise ValueError(
            f"Unsupported media type '.{ext}'. Allowed: {', '.join(MEDIA_EXTENSIONS)}."
        )

    if len(media_bytes) <= max_chunk_bytes and ext in WHISPER_NATIVE_EXTENSIONS:
        return [(filename, media_bytes)]

    ffmpeg_exe = get_ffmpeg_executable()
    stem = Path(filename).stem or "recording"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        in_path = tmp_path / f"input.{ext}"
        compressed_path = tmp_path / f"{stem}_speech.mp3"
        in_path.write_bytes(media_bytes)

        compress_cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(in_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(compressed_path),
        ]
        res = subprocess.run(compress_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not compressed_path.exists() or compressed_path.stat().st_size == 0:
            detail = (res.stderr or "").strip().splitlines()[-1:] or ["unknown FFmpeg error"]
            raise RuntimeError(
                f"Could not extract audio from '{filename}' ({detail[0]})."
            )

        compressed_bytes = compressed_path.read_bytes()
        if len(compressed_bytes) <= max_chunk_bytes:
            return [(compressed_path.name, compressed_bytes)]

        # Split long compressed speech MP3 into smaller sequential chunks
        chunk_pattern = tmp_path / f"{stem}_part_%03d.mp3"
        split_cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(compressed_path),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_seconds),
            "-c",
            "copy",
            str(chunk_pattern),
        ]
        split_res = subprocess.run(split_cmd, capture_output=True, text=True, check=False)
        chunk_files = sorted(tmp_path.glob(f"{stem}_part_*.mp3"))
        if split_res.returncode != 0 or not chunk_files:
            raise RuntimeError(f"Failed to split '{filename}' into Whisper-sized chunks.")

        return [(cf.name, cf.read_bytes()) for cf in chunk_files if cf.stat().st_size > 0]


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
