"""Búsqueda por palabras (FTS5), semántica (vectores) e híbrida (RRF)."""

import html
import re

from db import connection
from embeddings import embed_query
from reranking import RerankUnavailable, rerank as rerank_docs
from vectors import search_vectors

# Marcadores internos de FTS5 para el resaltado; nunca llegan al navegador.
HL_START = "\x01"
HL_END = "\x02"


# Mensajes que no merecen buscar contexto (evita inyectar documentos en un "hola").
SMALL_TALK = {
    "hola", "buenas", "buenos dias", "buenos días", "hey", "hi", "hello",
    "gracias", "thanks", "ok", "vale", "adios", "adiós", "chao", "hasta luego",
}


def build_match(text: str) -> str:
    """Convierte una pregunta en una consulta FTS5 segura (términos entre comillas)."""
    terms = re.findall(r"\w+", text, flags=re.UNICODE)
    return " OR ".join(f'"{term}"' for term in terms)


def retrieve(
    query: str,
    limit: int = 4,
    *,
    semantic: bool = True,
    margin: float = 0.25,
    rerank: bool = False,
) -> list[dict]:
    """Trozos más relevantes para una pregunta (los usa el chat como contexto).

    `margin` es relativo al mejor resultado: se descartan los solo-semánticos
    que estén más lejos que best * (1 + margin). Así el umbral se adapta al
    modelo y al tipo de texto, en vez de depender de una distancia absoluta.

    Con `rerank=True` se piden más candidatos y un cross-encoder los reordena;
    si el modelo falla, se devuelve el orden híbrido sin romper el chat.
    """
    cleaned = query.strip().lower().strip("¡!¿?.,;: ")
    if not cleaned or cleaned in SMALL_TALK:
        return []

    match = build_match(query)
    if not match:
        return []
    if not semantic:
        return keyword_search(match, limit)

    candidates = limit * 3 if rerank else limit
    results, _ = hybrid_search(query, match, candidates)

    distances = [
        result["distance"]
        for result in results
        if result.get("distance") is not None
    ]
    if distances:
        best = min(distances)
        results = [
            result
            for result in results
            if "keyword" in result["sources"]
            or result.get("distance") is None
            or result["distance"] <= best * (1 + margin)
        ]

    if rerank and results:
        try:
            results = rerank_docs(query, results, limit)
        except RerankUnavailable:
            pass

    return results[:limit]


def keyword_search(match: str, limit: int, *, highlight: bool = False) -> list[dict]:
    """Busca palabras exactas con FTS5 y ordena por bm25."""
    snippet_sql = (
        "snippet(chunks_fts, 0, char(1), char(2), '…', 12) AS snippet,"
        if highlight
        else ""
    )
    with connection() as conn:
        rows = conn.execute(
            f"""
            SELECT c.id AS chunk_id, c.document_id, d.filename, c.chunk_index,
                   c.content, {snippet_sql} bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks    c ON c.id = chunks_fts.rowid
            JOIN documents d ON d.id = c.document_id
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        if highlight:
            item["snippet"] = _highlight(item["snippet"])
        results.append(item)
    return results


def semantic_search(query_text: str, limit: int) -> list[dict]:
    """Busca por significado: vectoriza la consulta y busca los más cercanos."""
    return search_vectors(embed_query(query_text), limit)


def hybrid_search(
    query_text: str,
    match: str,
    limit: int = 8,
    *,
    highlight: bool = False,
) -> tuple[list[dict], bool]:
    """Combina ambas búsquedas con Reciprocal Rank Fusion (RRF).

    Devuelve (resultados, semantica_disponible).
    """
    keyword = keyword_search(match, limit, highlight=highlight)

    try:
        semantic = semantic_search(query_text, limit)
        semantic_ok = True
    except Exception:  # modelo caído, tabla ausente, etc. -> seguimos con palabras
        semantic = []
        semantic_ok = False

    return _fuse(keyword, semantic), semantic_ok


def _fuse(keyword: list[dict], semantic: list[dict], k: float = 60.0) -> list[dict]:
    """RRF: cada resultado suma 1/(k + posición) por cada lista donde aparece."""
    scores: dict[int, float] = {}
    items: dict[int, dict] = {}

    def add(item: dict, source: str, rank: int) -> None:
        key = item["chunk_id"]
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        if key in items:
            items[key]["sources"].add(source)
            for field in ("snippet", "distance", "rank"):
                if item.get(field) is not None:
                    items[key][field] = item[field]
        else:
            merged = dict(item)
            merged["sources"] = {source}
            items[key] = merged

    for rank, item in enumerate(keyword):
        add(item, "keyword", rank)
    for rank, item in enumerate(semantic):
        add(item, "semantic", rank)

    results = []
    for item in items.values():
        item["score"] = round(scores[item["chunk_id"]], 6)
        item["sources"] = sorted(item["sources"])
        item["source"] = "+".join(item["sources"])
        results.append(item)

    results.sort(key=lambda result: result["score"], reverse=True)
    return results


def _highlight(snippet: str | None) -> str:
    """Convierte los marcadores de FTS5 en <mark>, escapando antes el HTML.

    Escapamos primero y sustituimos después: si el documento contiene
    '<script>', sale como texto y no se ejecuta.
    """
    escaped = html.escape(snippet or "")
    return escaped.replace(HL_START, "<mark>").replace(HL_END, "</mark>")
