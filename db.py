"""Acceso a SQLite para la ingesta de documentos.

Todo lo de este módulo es bloqueante (sqlite3 no es async), así que las rutas
de main.py lo ejecutan con run_in_threadpool, igual que hacen con las imágenes.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Un único archivo .db para toda la aplicación (configurable por entorno).
DB_PATH = Path(os.environ.get("DB_PATH", "data/app.db"))

# Se pone a False si sqlite-vec no se puede cargar (así la app sigue con FTS5).
VECTOR_SUPPORT = True

# El esquema se crea solo la primera vez (IF NOT EXISTS), así que es seguro
# ejecutarlo en cada arranque.
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    filename     TEXT    NOT NULL,              -- nombre original que subió el usuario
    stored_name  TEXT    NOT NULL UNIQUE,       -- nombre en disco (uuid + extensión)
    content_type TEXT,
    size_bytes   INTEGER NOT NULL,
    sha256       TEXT    NOT NULL,              -- para detectar duplicados
    created_at   TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents (sha256);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,               -- posición del trozo dentro del documento
    content     TEXT    NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- Metadatos de la base (por ejemplo, el modelo de embeddings usado).
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Búsqueda de texto completo (FTS5) sobre los chunks.
-- 'content=chunks' + triggers = la tabla FTS es un índice, no duplica el texto.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, content)
    VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, content)
    VALUES ('delete', old.id, old.content);
    INSERT INTO chunks_fts (rowid, content) VALUES (new.id, new.content);
END;
"""


def _connect() -> sqlite3.Connection:
    """Abre una conexión nueva con los PRAGMA que nos interesan."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row  # filas accesibles como row["columna"]
    conn.execute("PRAGMA journal_mode = WAL")  # mejor concurrencia lectura/escritura
    conn.execute("PRAGMA foreign_keys = ON")   # que se cumpla ON DELETE CASCADE
    _load_vector_extension(conn)
    return conn


def _load_vector_extension(conn: sqlite3.Connection) -> None:
    """Carga sqlite-vec en esta conexión; si no está, seguimos sin vectores."""
    global VECTOR_SUPPORT
    if not VECTOR_SUPPORT:
        return

    try:
        import sqlite_vec
    except ImportError:
        VECTOR_SUPPORT = False
        return

    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
    except (sqlite3.OperationalError, AttributeError):
        VECTOR_SUPPORT = False
    finally:
        try:
            conn.enable_load_extension(False)
        except (sqlite3.OperationalError, AttributeError):
            pass


@contextmanager
def connection():
    """Conexión corta por operación: commit si va bien, rollback si falla, cierra siempre."""
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Crea las tablas e índices si no existen."""
    with connection() as conn:
        conn.executescript(SCHEMA)
