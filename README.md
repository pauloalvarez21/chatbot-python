# chatbot-python

Aplicación web con **FastAPI** que combina dos funcionalidades:

- **Chat con IA** usando un proveedor compatible con la API de OpenAI (por defecto Groq).
- **Generación de imágenes** con Pollinations, un proveedor gratuito que no requiere API key.

## Requisitos

- Python 3.10 o superior
- Conexión a internet

## Instalación

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

## Configuración

Copia la plantilla y rellena tus claves:

```bash
copy .env.example .env       # Windows
# cp .env.example .env       # Linux / macOS
```

Variables disponibles:

| Variable | Descripción | Ejemplo |
|---|---|---|
| `OPENAI_API_KEY` | API key del proveedor de chat | `gsk_...` |
| `OPENAI_API_BASE` | URL base compatible con OpenAI | `https://api.groq.com/openai/v1` |
| `OPENAI_API_MODEL` | Modelo de chat | `qwen/qwen3.8-27b` |
| `IMAGE_API_BASE` | URL base del proveedor de imágenes | `https://image.pollinations.ai/prompt` |
| `IMAGE_SIZE` | Tamaño de imagen `ANCHOxALTO` | `768x768` |
| `IMAGE_SEED` | Semilla (misma semilla = misma imagen) | `42` |
| `IMAGE_DIR` | Carpeta donde se guardan las imágenes | `static/images` |
| `IMAGE_MODEL` | Modelo de imagen (opcional) | — |
| `IMAGE_API_KEY` | API key de imágenes (opcional) | — |
| `DB_PATH` | Archivo SQLite | `data/app.db` |
| `UPLOAD_DIR` | Carpeta donde se guardan los documentos | `uploads` |
| `MAX_UPLOAD_BYTES` | Tamaño máximo por archivo | `10485760` (10 MB) |
| `CHUNK_WORDS` | Palabras por trozo | `200` |
| `CHUNK_OVERLAP` | Palabras de solapamiento entre trozos | `40` |
| `VECTORS_ENABLED` | Activa la búsqueda semántica | `1` |
| `EMBED_MODEL` | Modelo de embeddings de FastEmbed | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `EMBED_CACHE_DIR` | Dónde se guarda el modelo descargado | `data/models` |
| `RAG_ENABLED` | Inyecta los documentos como contexto del chat | `1` |
| `RAG_TOP_K` | Trozos recuperados por mensaje | `4` |
| `RAG_RELATIVE_MARGIN` | Margen para descartar contexto poco relevante | `0.25` |
| `RERANK_ENABLED` | Reordena los trozos con un cross-encoder | `0` |
| `RERANK_MODEL` | Modelo del reranker (multilingüe) | `BAAI/bge-reranker-v2-m3-int8` |
| `RERANK_MIN_WORDS` | Palabras mínimas para activar el reranker | `8` |

> `.env` está en `.gitignore`: nunca se sube al repositorio.

## Ejecutar

```bash
venv\Scripts\python -m uvicorn main:app --reload
```

Abre `http://127.0.0.1:8000`.

## Rutas

| Ruta | Método | Descripción |
|---|---|---|
| `/` | GET | Página del chat |
| `/` | POST | Envía un mensaje al chat |
| `/image` | GET | Página de generación de imágenes |
| `/image` | POST | Genera una imagen a partir del prompt |
| `/images/<archivo>` | GET | Sirve las imágenes generadas |
| `/ingest` | POST | Sube e indexa un documento (`multipart/form-data`, campo `file`) |
| `/ingest` | GET | Página web de ingesta, documentos indexados y búsqueda |
| `/ingest/ui` | POST | Formulario HTML de subida (redirige a `/ingest`) |
| `/ingest/{id}/delete` | POST | Borra un documento (botón en la página `/ingest`) |
| `/documents` | GET | Lista los documentos ingeridos y sus trozos |
| `/search?q=...` | GET | Busca: `mode=hybrid` (defecto), `keyword` o `semantic` |

## Ingesta de documentos

Abre **`/ingest`** en el navegador para subir documentos, ver los que ya están
indexados y buscar dentro de ellos (también hay un enlace en la barra de
navegación: *Documents*).

`POST /ingest` guarda el archivo en `uploads/`, extrae su texto, lo trocea y
guarda todo en `data/app.db` (SQLite). Formatos de texto: `.txt`, `.md`,
`.csv`, `.json`, `.py`, `.rst`, `.log`. Para `.pdf` y `.docx` instala
`pypdf` / `python-docx` (opcionales).

Cada trozo se convierte además en un vector con **FastEmbed** y se guarda en
una tabla **sqlite-vec**. Al buscar se combinan:

- **palabras** (FTS5): coincidencias exactas, con el término resaltado;
- **semántica** (vectores): resultados por significado aunque no compartan
  palabras (p. ej. “coche” encuentra un texto que dice “automóvil”);
- **híbrida** (defecto): fusiona ambas con Reciprocal Rank Fusion.

La **primera ingesta** descarga el modelo (~220 MB) en `data/models`. Si
cambias `EMBED_MODEL`, borra `data/app.db` y vuelve a ingerir: los vectores de
un modelo no sirven para otro.

```bash
# Linux / macOS
curl -F "file=@documento.txt" http://127.0.0.1:8000/ingest

# Windows (PowerShell)
curl.exe -F "file=@documento.txt" http://127.0.0.1:8000/ingest
```

Respuesta de ejemplo:

```json
{"id": 1, "filename": "documento.txt", "chunks": 3, "duplicate": false, "vectors": true}
```

Comprueba la ingesta:

```bash
curl "http://127.0.0.1:8000/documents"
curl "http://127.0.0.1:8000/search?q=python"
curl "http://127.0.0.1:8000/search?q=coche&mode=semantic"
```

> `data/` y `uploads/` están en `.gitignore`. En producción deben vivir en un
> volumen persistente.

## Chat con tus documentos (RAG)

El WebSocket del chat usa los documentos ingeridos como contexto:

1. Con cada mensaje se recuperan los trozos más relevantes (búsqueda híbrida).
2. Se añaden como mensaje de sistema **solo para ese turno**: no se guardan en
   el historial, así el contexto de una pregunta no contamina las siguientes.
3. Las fuentes aparecen en una **tarjeta aparte** dentro del chat, con un badge
   por documento y trozo consultado. Se envían por el WebSocket como un mensaje
   de control (JSON con prefijo `\x1e`), no como texto del modelo.
4. Las citas `[1]`, `[2]`… del texto son **enlaces**: al pulsarlas se resalta
   el badge de su fuente en la tarjeta. El texto del modelo se inserta como
   nodos de texto (nunca como HTML), así que no puede inyectar etiquetas.
5. Saludos como “hola” o “gracias” no disparan búsqueda, y el margen relativo
   descarta los trozos claramente menos relevantes que el mejor.

### Modo “solo documentos”

El conmutador **“Responder solo con mis documentos”** (bajo la caja de texto)
añade una instrucción extra para que el modelo responda únicamente con el
contexto y no invente. Si no encuentra nada, el chat lo dice sin llamar al
modelo. El estado se recuerda entre recargas (`localStorage`).

### Reranker opcional

Con `RERANK_ENABLED=1` se recuperan más candidatos y un cross-encoder los
reordena antes de pasarlos al modelo. Para no pagar su latencia en preguntas
cortas, solo se activa cuando el mensaje tiene al menos `RERANK_MIN_WORDS`
palabras (8 por defecto). Mejora la precisión a cambio de algo más de latencia
y de una descarga adicional (~570 MB con el modelo por defecto). Si el modelo
falla, se usa el orden híbrido sin romper el chat.

Sin documentos, el chat funciona exactamente igual que antes. Se controla con
`RAG_ENABLED`, `RAG_TOP_K`, `RAG_RELATIVE_MARGIN`, `RERANK_ENABLED` y
`RERANK_MIN_WORDS`.

## Estructura

```
.
├── main.py              # Aplicación FastAPI
├── db.py                # SQLite: esquema, conexiones y extensión sqlite-vec
├── ingest.py            # Extracción de texto y troceado (chunking)
├── embeddings.py        # Modelo FastEmbed (vectores locales)
├── vectors.py           # Tabla vec0: inserción, KNN y borrado
├── search.py            # Búsqueda por palabras, semántica e híbrida (RRF)
├── rag.py               # Contexto y fuentes para el chat (RAG)
├── reranking.py         # Reranker opcional (cross-encoder)
├── demo.py              # Script de prueba de generación de imágenes
├── templates/           # Vistas Jinja2
│   ├── layout.html
│   ├── navbar.html
│   ├── home.html
│   ├── image.html
│   └── ingest.html
├── static/images/       # Imágenes generadas (ignoradas por Git)
├── data/                # Base SQLite y modelo descargado (ignorados por Git)
├── uploads/             # Documentos subidos (ignorados por Git)
├── .env.example         # Plantilla de variables de entorno
├── requirements.txt
└── .gitignore
```

## Notas

- Pollinations gratis permite **1 imagen cada 45 segundos** por IP y un máximo de **768×768**.
- Si aparece un error de DNS (`getaddrinfo failed`), ejecuta `ipconfig /flushdns`. Si es recurrente, cambia el DNS del adaptador a `1.1.1.1` y `8.8.8.8`.
- Las imágenes generadas se guardan en `static/images/` y no se versionan.
