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

## Estructura

```
.
├── main.py              # Aplicación FastAPI
├── demo.py              # Script de prueba de generación de imágenes
├── templates/           # Vistas Jinja2
│   ├── layout.html
│   ├── navbar.html
│   ├── home.html
│   └── image.html
├── static/images/       # Imágenes generadas (ignoradas por Git)
├── .env.example         # Plantilla de variables de entorno
├── requirements.txt
└── .gitignore
```

## Notas

- Pollinations gratis permite **1 imagen cada 45 segundos** por IP y un máximo de **768×768**.
- Si aparece un error de DNS (`getaddrinfo failed`), ejecuta `ipconfig /flushdns`. Si es recurrente, cambia el DNS del adaptador a `1.1.1.1` y `8.8.8.8`.
- Las imágenes generadas se guardan en `static/images/` y no se versionan.
