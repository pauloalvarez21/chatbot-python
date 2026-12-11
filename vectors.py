"""Tabla de vectores con sqlite-vec: creación, inserción y búsqueda KNN."""

import sqlite3

from db import VECTOR_SUPPORT, connection


def _serialize(vector: list[float]) -> bytes:
    import sqlite_vec

    return sqlite_vec.serialize_float32(vector)


def ensure_schema(model: str, dim: int) -> bool:
    """Crea la tabla `vec0` si falta y comprueba que el modelo no cambió.

    Devuelve False si sqlite-vec no está disponible en este sistema.
    """
    if not VECTOR_SUPPORT:
        return False

    with connection() as conn:
        stored = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        stored_model = stored.get("embed_model")
        stored_dim = stored.get("embed_dim")

        if stored_model and (stored_model != model or stored_dim != str(dim)):
            raise RuntimeError(
                f"La base de datos está indexada con '{stored_model}' ({stored_dim} dims) "
                f"pero la configuración usa '{model}' ({dim} dims). "
                "Borra data/app.db (o reindexa los documentos) para cambiar de modelo."
            )

        # La dimensión debe ser un literal: no se puede parametrizar en SQL.
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0("
            f"chunk_id INTEGER PRIMARY KEY, embedding FLOAT[{int(dim)}])"
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('embed_model', ?)",
            (model,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('embed_dim', ?)",
            (str(dim),),
        )
    return True


def insert_vectors(
    conn: sqlite3.Connection,
    chunk_ids: list[int],
    vectors: list[list[float]],
) -> None:
    """Inserta los vectores usando la MISMA transacción que los chunks."""
    conn.executemany(
        "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
        [
            (chunk_id, _serialize(vector))
            for chunk_id, vector in zip(chunk_ids, vectors)
        ],
    )


def search_vectors(query_vector: list[float], limit: int) -> list[dict]:
    """KNN: devuelve los chunks más cercanos con su distancia."""
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT v.chunk_id, v.distance, c.document_id, c.chunk_index,
                   c.content, d.filename
            FROM chunk_vectors v
            JOIN chunks    c ON c.id = v.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance
            """,
            (_serialize(query_vector), limit),
        ).fetchall()
    return [dict(row) for row in rows]

def _table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunk_vectors'"
    ).fetchone()
    return row is not None


def delete_for_document(conn: sqlite3.Connection, document_id: int) -> None:
    """Borra los vectores de un documento dentro de la transacción del llamador.

    vec0 no soporta claves foráneas, así que no se borran solos con el CASCADE.
    """
    if not VECTOR_SUPPORT or not _table_exists(conn):
        return

    chunk_ids = [
        row["id"]
        for row in conn.execute(
            "SELECT id FROM chunks WHERE document_id = ?", (document_id,)
        )
    ]
    conn.executemany(
        "DELETE FROM chunk_vectors WHERE chunk_id = ?",
        [(chunk_id,) for chunk_id in chunk_ids],
    )
