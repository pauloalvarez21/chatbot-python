import hashlib
import logging
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openai import AsyncOpenAI, OpenAI

import embeddings
from db import connection, init_db
from ingest import UnsupportedFormat, chunk_text, extract_text
from rag import build_context, done_payload, parse_user_message, sources_payload
from reranking import should_rerank
from search import build_match, hybrid_search, keyword_search, retrieve, semantic_search
from vectors import delete_for_document, ensure_schema, insert_vectors

load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Carpeta donde se guardan las imágenes generadas (configurable por entorno)
IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "static/images"))
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

# ─── Configuración de la ingesta de documentos ──────────────────────────────
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
CHUNK_WORDS = int(os.environ.get("CHUNK_WORDS", "200"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "40"))

# Crea data/app.db y sus tablas si aún no existen.
init_db()

# ─── Búsqueda semántica (FastEmbed + sqlite-vec) ────────────────────────────
logger = logging.getLogger("uvicorn.error")
EMBED_MODEL = embeddings.MODEL_NAME
VECTORS_ENABLED = os.environ.get("VECTORS_ENABLED", "1") == "1"

if VECTORS_ENABLED:
    try:
        EMBED_DIM = embeddings.embedding_size()
        VECTORS_ENABLED = ensure_schema(EMBED_MODEL, EMBED_DIM)
        if not VECTORS_ENABLED:
            logger.warning("sqlite-vec no disponible: búsqueda semántica desactivada")
    except Exception as exc:
        VECTORS_ENABLED = False
        logger.warning("Búsqueda semántica desactivada: %s", exc)

# ─── RAG: usar los documentos como contexto del chat ────────────────────────
RAG_ENABLED = os.environ.get("RAG_ENABLED", "1") == "1"
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "4"))
RAG_RELATIVE_MARGIN = float(os.environ.get("RAG_RELATIVE_MARGIN", "0.25"))
# Reranker opcional: reordena los candidatos con un cross-encoder (más lento).
RERANK_ENABLED = os.environ.get("RERANK_ENABLED", "0") == "1"
RERANK_MIN_WORDS = int(os.environ.get("RERANK_MIN_WORDS", "8"))

IMAGE_API_BASE = os.environ["IMAGE_API_BASE"].rstrip("/")
IMAGE_HOST = urllib.parse.urlparse(IMAGE_API_BASE).hostname

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ.get("OPENAI_API_BASE", None)  # opcional
)

# Cliente asíncrono para el streaming del WebSocket (no bloquea el event loop)
async_client = AsyncOpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ.get("OPENAI_API_BASE", None)
)

chat_responses = []

# ─── Ruta principal (chat) ───────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse(
        request=request, 
        name="home.html",
        context={"chat_responses": chat_responses}
        )

chat_log = [
    {
        'role': 'system',
        'content': (
            'You are a Python tutor AI, completely dedicated to teach users how to learn '
            'Python from scratch. Please provide clear instructions on Python concepts, '
            'best practices and syntax. Help create a path of learning for users to be able '
            'to create real life, production ready python applications.'
        )
    }
]

@app.websocket("/ws")
async def websocket_chat(websocket: WebSocket):

    await websocket.accept()

    # Historial propio de esta conexión (así dos usuarios no se mezclan)
    history = [chat_log[0]]

    try:
        while True:
            raw_input = await websocket.receive_text()
            only_documents, user_input = parse_user_message(raw_input)
            history.append({'role': 'user', 'content': user_input})

            # Recupera los trozos más relevantes de los documentos (bloqueante).
            docs: list[dict] = []
            if RAG_ENABLED and user_input.strip():
                use_rerank = RERANK_ENABLED and should_rerank(
                    user_input, RERANK_MIN_WORDS
                )
                try:
                    docs = await run_in_threadpool(
                        retrieve,
                        user_input,
                        RAG_TOP_K,
                        semantic=VECTORS_ENABLED,
                        margin=RAG_RELATIVE_MARGIN,
                        rerank=use_rerank,
                    )
                except Exception as exc:
                    logger.warning("RAG sin contexto: %s", exc)

            if not docs and only_documents:
                # Sin contexto no llamamos al modelo: evita que invente datos.
                notice = (
                    "No he encontrado nada en tus documentos para responder a eso. "
                    "Prueba con otras palabras o sube el documento en /ingest."
                )
                await websocket.send_text(notice)
                await websocket.send_text(done_payload())
                history.append({'role': 'assistant', 'content': notice})
                continue

            messages = list(history)
            if docs:
                # Justo antes del mensaje del usuario y NO se guarda en el
                # historial: el contexto de un turno no contamina los demás.
                messages.insert(
                    -1,
                    {
                        'role': 'system',
                        'content': build_context(docs, only_documents=only_documents),
                    },
                )
                await websocket.send_text(sources_payload(docs))

            try:
                # Cliente asíncrono: el streaming no bloquea el event loop.
                stream = await async_client.chat.completions.create(
                    model=os.environ.get("OPENAI_API_MODEL"),
                    messages=messages,
                    max_completion_tokens=int(os.environ.get("OPENAI_MAX_TOKENS", "2048")),
                    temperature=0.6,
                    stream=True,
                )

                parts = []
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:  # el trozo ya trae sus propios espacios
                        parts.append(delta)
                        await websocket.send_text(delta)
                ai_response = "".join(parts)
            except Exception as error:
                history.pop()  # no guardamos un turno que falló
                await websocket.send_text(f"\n⚠️ Error del modelo: {error}")
                await websocket.send_text(done_payload())
                continue

            # (No reenviar ai_response: los trozos ya se enviaron arriba)
            await websocket.send_text(done_payload())
            history.append({'role': 'assistant', 'content': ai_response})
            chat_responses.append(ai_response)
    except WebSocketDisconnect:
        pass



@app.post("/", response_class=HTMLResponse)
async def chat(request: Request, user_input: Annotated[str, Form()]):

    chat_log.append({'role': 'user', 'content': user_input})
    chat_responses.append(user_input)

    response = await run_in_threadpool(
        client.chat.completions.create,
        model=os.environ.get("OPENAI_API_MODEL"),
        messages=list(chat_log),
        max_completion_tokens=int(os.environ.get("OPENAI_MAX_TOKENS", "2048")),
        temperature=0.6,
    )

    bot_response = response.choices[0].message.content
    chat_log.append({'role': 'assistant', 'content': bot_response})
    chat_responses.append(bot_response)

    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"chat_responses": chat_responses},
    )

# ─── Ruta: /image (GET y POST) ───────────────────────────────────────────────

@app.get("/image", response_class=HTMLResponse)
async def image_page(request: Request):
    return templates.TemplateResponse(request=request, name="image.html")


@app.post("/image", response_class=HTMLResponse)
async def create_image(request: Request, user_input: Annotated[str, Form()]):

    try:
        image_url = await run_in_threadpool(generate_image, user_input)
        context = {"image_url": image_url, "prompt": user_input}
    except urllib.error.HTTPError as error:
        retry_after = error.headers.get("Retry-After", "unos segundos")
        context = {"error": f"El proveedor respondió {error.code}. Reintenta en {retry_after} s."}
    except urllib.error.URLError as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, socket.gaierror):
            context = {
                "error": (
                    f"No se pudo resolver {IMAGE_HOST}. "
                    "Ejecuta 'ipconfig /flushdns' o cambia el DNS a 1.1.1.1."
                )
            }
        else:
            context = {"error": f"No se pudo conectar: {reason}. Revisa tu conexión."}

    return templates.TemplateResponse(
        request=request,
        name="image.html",
        context=context,
    )


def generate_image(prompt: str) -> str:
    """Genera una imagen con el proveedor configurado y devuelve su URL pública."""
    base = IMAGE_API_BASE
    width, height = os.environ.get("IMAGE_SIZE", "768x768").lower().split("x")

    params = {
        "width": width,
        "height": height,
        "seed": os.environ.get("IMAGE_SEED", "42"),
    }
    if model := os.environ.get("IMAGE_MODEL"):
        params["model"] = model

    url = f"{base}/{urllib.parse.quote(prompt)}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url)
    if api_key := os.environ.get("IMAGE_API_KEY"):
        request.add_header("Authorization", f"Bearer {api_key}")

    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                content = response.read()
            break
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2)

    filename = f"{uuid.uuid4().hex}.jpg"
    (IMAGE_DIR / filename).write_bytes(content)
    return f"/images/{filename}"


# ─── Ingesta de documentos ───────────────────────────────────────────────────
#
# Flujo de POST /ingest:
#   1. llega el archivo (UploadFile)
#   2. comprobamos tamaño
#   3. lo guardamos en disco con un nombre único (uuid)
#   4. extraemos el texto (extract_text)
#   5. lo troceamos (chunk_text)
#   6. guardamos metadatos + trozos en SQLite (una sola transacción)


@app.post("/ingest", status_code=status.HTTP_201_CREATED)
async def ingest_document(response: Response, file: UploadFile = File(...)):
    """API JSON: sube un documento y lo deja indexado para búsquedas."""
    result = await _ingest_file(file)
    if result["duplicate"]:
        response.status_code = status.HTTP_200_OK  # ya existía: no creamos otro
    return result


@app.post("/ingest/ui", response_class=HTMLResponse)
async def ingest_from_page(file: UploadFile = File(...)):
    """Variante para el formulario HTML: redirige a /ingest con el resultado."""
    try:
        result = await _ingest_file(file)
    except HTTPException as exc:
        return RedirectResponse(
            url="/ingest?error=" + urllib.parse.quote(str(exc.detail)),
            status_code=status.HTTP_303_SEE_OTHER,
        )

    message = f"{result['filename']} — {result['chunks']} trozos"
    if result["duplicate"]:
        message += " (ya estaba indexado)"
    return RedirectResponse(
        url="/ingest?ok=" + urllib.parse.quote(message),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@app.get("/ingest", response_class=HTMLResponse)
async def ingest_page(
    request: Request,
    q: str | None = None,
    ok: str | None = None,
    error: str | None = None,
):
    """Página para subir documentos, ver los indexados y buscar en ellos."""
    def load() -> tuple[list[dict], list[dict], bool]:
        documents = _list_documents()
        results: list[dict] = []
        semantic_ok = False
        if q:
            match = build_match(q)
            if match:
                if VECTORS_ENABLED:
                    results, semantic_ok = hybrid_search(q, match, 8, highlight=True)
                else:
                    results = keyword_search(match, 8, highlight=True)
        return documents, results, semantic_ok

    documents, results, semantic_ok = await run_in_threadpool(load)
    return templates.TemplateResponse(
        request=request,
        name="ingest.html",
        context={
            "documents": documents,
            "results": results,
            "query": q or "",
            "ok": ok,
            "error": error,
            "max_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "chunk_words": CHUNK_WORDS,
            "chunk_overlap": CHUNK_OVERLAP,
            "semantic": semantic_ok,
            "vectors_enabled": VECTORS_ENABLED,
        },
    )


@app.post("/ingest/{document_id}/delete", response_class=HTMLResponse)
async def delete_document(document_id: int):
    """Borra un documento de SQLite (y sus trozos) y su archivo del disco."""
    deleted = await run_in_threadpool(_delete_document, document_id)
    if not deleted:
        message = f"No existe el documento {document_id}"
        return RedirectResponse(
            url="/ingest?error=" + urllib.parse.quote(message),
            status_code=status.HTTP_303_SEE_OTHER,
        )

    message = f"Documento {document_id} borrado"
    return RedirectResponse(
        url="/ingest?ok=" + urllib.parse.quote(message),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@app.get("/documents")
async def list_documents():
    """Lista los documentos ingeridos y cuántos trozos tiene cada uno."""
    return {"documents": await run_in_threadpool(_list_documents)}


@app.get("/search")
async def search_documents(
    q: str = Query(min_length=1, max_length=200),
    limit: int = Query(default=5, ge=1, le=50),
    mode: str = Query(default="hybrid", pattern="^(keyword|semantic|hybrid)$"),
):
    """Busca por palabras (`keyword`), por significado (`semantic`) o ambas (`hybrid`)."""
    # Comillas alrededor de cada término: FTS5 no interpreta sintaxis rara del usuario.
    match = build_match(q)
    if not match:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La búsqueda no contiene palabras",
        )

    if mode == "keyword":
        results = await run_in_threadpool(keyword_search, match, limit)
        return {"query": q, "mode": mode, "results": results}

    if not VECTORS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="La búsqueda semántica no está disponible (fastembed/sqlite-vec).",
        )

    if mode == "semantic":
        try:
            results = await run_in_threadpool(semantic_search, q, limit)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        return {"query": q, "mode": mode, "results": results}

    results, semantic_ok = await run_in_threadpool(hybrid_search, q, match, limit)
    return {"query": q, "mode": mode, "results": results, "semantic": semantic_ok}


async def _ingest_file(file: UploadFile) -> dict:
    """Lee y valida el archivo subido; lo comparten la API JSON y el formulario."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)  # un byte de más para detectar el exceso
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"El archivo supera el límite de {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El archivo está vacío",
        )

    return await run_in_threadpool(
        _store_document,
        file.filename or "documento",
        file.content_type,
        data,
    )


def _store_document(filename: str, content_type: str | None, data: bytes) -> dict:
    """Trabajo bloqueante de /ingest; se ejecuta en un hilo aparte."""
    digest = hashlib.sha256(data).hexdigest()

    # ¿Ya subimos este mismo contenido? Devolvemos el documento existente.
    with connection() as conn:
        row = conn.execute(
            """
            SELECT d.id, d.filename,
                   (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks
            FROM documents d
            WHERE d.sha256 = ?
            LIMIT 1
            """,
            (digest,),
        ).fetchone()

        has_vectors = False
        if row and VECTORS_ENABLED:
            try:
                chunk_ids = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM chunks WHERE document_id = ?", (row["id"],)
                    )
                ]
                has_vectors = bool(chunk_ids) and all(
                    conn.execute(
                        "SELECT 1 FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)
                    ).fetchone()
                    for chunk_id in chunk_ids
                )
            except Exception:
                has_vectors = False

    if row:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "chunks": row["chunks"],
            "duplicate": True,
            "vectors": has_vectors,
        }

    # Nombre en disco: uuid + extensión original (nunca el nombre del usuario).
    suffix = Path(filename).suffix.lower()
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    stored_path = UPLOAD_DIR / stored_name
    stored_path.write_bytes(data)

    try:
        text = extract_text(stored_path)
        chunks = chunk_text(text, CHUNK_WORDS, CHUNK_OVERLAP)
        if not chunks:
            raise UnsupportedFormat("No se pudo extraer texto del documento")
    except UnsupportedFormat as exc:
        stored_path.unlink(missing_ok=True)  # no dejamos basura en disco
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc

    # Los vectores se calculan FUERA de la transacción: el modelo puede tardar
    # y no queremos retener el bloqueo de escritura de SQLite mientras tanto.
    vectors = None
    if VECTORS_ENABLED:
        try:
            vectors = embeddings.embed_passages(chunks)
        except Exception as exc:
            logger.warning("Sin vectores para %s: %s", filename, exc)

    try:
        # Metadatos, trozos y vectores se guardan juntos: o entra todo, o nada.
        with connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (filename, stored_name, content_type, size_bytes, sha256)
                VALUES (?, ?, ?, ?, ?)
                """,
                (filename, stored_name, content_type, len(data), digest),
            )
            document_id = cursor.lastrowid
            conn.executemany(
                """
                INSERT INTO chunks (document_id, chunk_index, content)
                VALUES (?, ?, ?)
                """,
                [(document_id, index, chunk) for index, chunk in enumerate(chunks)],
            )

            if vectors:
                chunk_ids = [
                    row["id"]
                    for row in conn.execute(
                        "SELECT id FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                        (document_id,),
                    )
                ]
                insert_vectors(conn, chunk_ids, vectors)
    except Exception:
        stored_path.unlink(missing_ok=True)
        raise

    return {
        "id": document_id,
        "filename": filename,
        "chunks": len(chunks),
        "duplicate": False,
        "vectors": bool(vectors),
    }


def _list_documents() -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.content_type, d.size_bytes, d.created_at,
                   COUNT(c.id) AS chunks
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def _delete_document(document_id: int) -> bool:
    """Borra el documento (los chunks caen por CASCADE) y luego el archivo.

    Se borra primero en SQLite y, solo si el commit fue bien, el archivo:
    así nunca queda una fila apuntando a un archivo que ya no existe.
    """
    with connection() as conn:
        row = conn.execute(
            "SELECT stored_name FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if row is None:
            return False
        # vec0 no tiene claves foráneas: borramos sus vectores a mano.
        delete_for_document(conn, document_id)
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    (UPLOAD_DIR / row["stored_name"]).unlink(missing_ok=True)
    return True
