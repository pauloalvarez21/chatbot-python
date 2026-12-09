import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def read_prompt() -> str:
    """Toma el prompt de los argumentos o lo pide por teclado."""
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:]).strip()
    return input("Describe la imagen que quieres generar: ").strip()


prompt = read_prompt()
if not prompt:
    raise SystemExit("El prompt no puede estar vacío (uso: python demo.py \"un gato y un perro\").")

print(f"Generando imagen para: {prompt!r}")
output = Path(os.environ.get("IMAGE_OUTPUT", "duck.jpg"))
width, height = os.environ.get("IMAGE_SIZE", "768x768").lower().split("x")

params = {
    "width": width,
    "height": height,
    "seed": os.environ.get("IMAGE_SEED", "42"),
}
if model := os.environ.get("IMAGE_MODEL"):
    params["model"] = model

url = f"{os.environ['IMAGE_API_BASE'].rstrip('/')}/{urllib.parse.quote(prompt)}"
url += "?" + urllib.parse.urlencode(params)

request = urllib.request.Request(url)
if api_key := os.environ.get("IMAGE_API_KEY"):
    request.add_header("Authorization", f"Bearer {api_key}")

attempts = 3
for attempt in range(1, attempts + 1):
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            output.write_bytes(response.read())
        break
    except urllib.error.HTTPError as error:
        retry_after = error.headers.get("Retry-After", "desconocido")
        raise SystemExit(f"Error {error.code}: reintenta en {retry_after} s") from error
    except (urllib.error.URLError, TimeoutError) as error:
        if attempt == attempts:
            raise SystemExit(
                f"No se pudo conectar: {getattr(error, 'reason', error)}. "
                "Ejecuta 'ipconfig /flushdns' o cambia el DNS a 1.1.1.1."
            ) from error
        print(f"Fallo de red (intento {attempt}/{attempts}), reintentando...")
        time.sleep(3)

print(f"Imagen guardada en: {output.resolve()}")
