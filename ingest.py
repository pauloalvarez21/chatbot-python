"""Extracción de texto y troceado (chunking): el corazón de la ingesta."""

from pathlib import Path

# Formatos que sabemos leer como texto plano sin dependencias extra.
TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".py", ".log", ".rst"}


class UnsupportedFormat(ValueError):
    """El archivo no es de un formato que podamos extraer."""


def extract_text(path: Path) -> str:
    """Devuelve el texto de un documento ya guardado en disco."""
    suffix = path.suffix.lower()

    if suffix in TEXT_EXTENSIONS:
        raw = path.read_bytes()
        if b"\x00" in raw:  # un .txt lleno de NUL suele ser un binario disfrazado
            raise UnsupportedFormat(f"{path.name} parece binario, no texto plano")
        # Probamos codificaciones habituales; latin-1 nunca falla, es el último recurso.
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise UnsupportedFormat(
                "Para leer PDF instala 'pypdf' (pip install pypdf)"
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise UnsupportedFormat(
                "Para leer DOCX instala 'python-docx' (pip install python-docx)"
            ) from exc
        return "\n".join(paragraph.text for paragraph in Document(str(path)).paragraphs)

    raise UnsupportedFormat(
        f"Formato no soportado: {suffix or 'sin extensión'}. "
        f"Admitidos: {', '.join(sorted(TEXT_EXTENSIONS))} (+ .pdf/.docx opcionales)"
    )


def chunk_text(text: str, max_words: int = 200, overlap: int = 40) -> list[str]:
    """Parte el texto en trozos de `max_words` palabras con `overlap` de solape.

    El solapamiento evita cortar una idea justo en la frontera entre dos trozos:
    el final de un chunk también aparece al principio del siguiente.
    """
    if max_words <= 0:
        raise ValueError("max_words debe ser mayor que 0")
    if not 0 <= overlap < max_words:
        raise ValueError("overlap debe estar entre 0 y max_words - 1")

    words = text.split()  # split() ya normaliza espacios y saltos repetidos
    if not words:
        return []

    step = max_words - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start:start + max_words]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + max_words >= len(words):
            break
    return chunks
