"""Embeddings locales con FastEmbed (ONNX, sin PyTorch).

El modelo se descarga la primera vez y se guarda en EMBED_CACHE_DIR.
"""

import os
from functools import lru_cache

# Modelo multilingüe pequeño (384 dims, ~220 MB). Funciona bien en español.
MODEL_NAME = os.environ.get(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
CACHE_DIR = os.environ.get("EMBED_CACHE_DIR", "data/models")


class EmbeddingsUnavailable(RuntimeError):
    """No se pudo cargar/usar el modelo de embeddings."""


@lru_cache(maxsize=1)
def _model():
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise EmbeddingsUnavailable(
            "Instala 'fastembed' para activar la búsqueda semántica"
        ) from exc

    try:
        return TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
    except Exception as exc:  # descarga fallida, modelo inexistente, etc.
        raise EmbeddingsUnavailable(f"No se pudo cargar '{MODEL_NAME}': {exc}") from exc


def embedding_size() -> int:
    """Dimensión del vector sin descargar el modelo (metadata del registro)."""
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise EmbeddingsUnavailable(
            "Instala 'fastembed' para activar la búsqueda semántica"
        ) from exc
    return TextEmbedding.get_embedding_size(MODEL_NAME)


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Vectores de los trozos de un documento (lo que guardamos al ingerir)."""
    return [vector.tolist() for vector in _model().embed(texts)]


def embed_query(text: str) -> list[float]:
    """Vector de la consulta. Algunos modelos (E5) necesitan un prefijo distinto."""
    return next(_model().query_embed(text)).tolist()
