"""Reranker opcional (cross-encoder) para ordenar mejor los trozos recuperados.

Desactivado por defecto (RERANK_ENABLED=0) porque añade otra descarga de modelo
y algo de latencia en cada pregunta.
"""

import os
import re
from functools import lru_cache

MODEL_NAME = os.environ.get(
    "RERANK_MODEL",
    "BAAI/bge-reranker-v2-m3-int8",  # multilingüe, ~570 MB
)
CACHE_DIR = os.environ.get("EMBED_CACHE_DIR", "data/models")


class RerankUnavailable(RuntimeError):
    """No se pudo cargar/usar el modelo de reranking."""


@lru_cache(maxsize=1)
def _model():
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as exc:
        raise RerankUnavailable(
            "Instala 'fastembed' para activar el reranker"
        ) from exc

    try:
        return TextCrossEncoder(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
    except Exception as exc:
        raise RerankUnavailable(f"No se pudo cargar '{MODEL_NAME}': {exc}") from exc


def should_rerank(query: str, min_words: int) -> bool:
    """Solo merece la pena reordenar preguntas con cierto contenido.

    Un "hola" o "¿qué es un coche?" ya queda bien ordenado por la búsqueda
    híbrida; el cross-encoder aporta más en preguntas largas.
    """
    return len(re.findall(r"\w+", query, flags=re.UNICODE)) >= min_words


def rerank(query: str, docs: list[dict], limit: int) -> list[dict]:
    """Reordena los trozos por relevancia real pregunta↔texto y corta a `limit`."""
    if not docs:
        return docs

    try:
        scores = list(_model().rerank(query, [doc["content"] for doc in docs]))
    except Exception as exc:
        raise RerankUnavailable(str(exc)) from exc

    ranked = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in ranked[:limit]]
