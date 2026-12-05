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
from fastapi import FastAPI, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openai import OpenAI

load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Carpeta donde se guardan las imágenes generadas (configurable por entorno)
IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "static/images"))
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

IMAGE_API_BASE = os.environ["IMAGE_API_BASE"].rstrip("/")
IMAGE_HOST = urllib.parse.urlparse(IMAGE_API_BASE).hostname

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

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ.get("OPENAI_API_BASE", None)  # opcional
)

@app.post("/", response_class=HTMLResponse)
async def chat(request: Request, user_input: Annotated[str, Form()]):

    chat_log.append({'role': 'user', 'content': user_input})
    chat_responses.append(user_input)

    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_API_MODEL"),
        messages=chat_log,
        max_completion_tokens=512,
        temperature=0.6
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