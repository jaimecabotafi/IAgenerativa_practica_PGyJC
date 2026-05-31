"""
Configuración central del proyecto.

Aquí se cargan las variables de entorno y se crean los clientes (OpenAI y Qdrant)
una sola vez para reutilizarlos en todo el proyecto. También viven aquí los
parámetros que afectan al RAG (modelo de embeddings, tamaño de chunk, etc.) para
tenerlos en un único sitio y no repartidos por el código.

Variables de entorno (.env):
    OPENAI_API_KEY     -> obligatoria
    OPENAI_CHAT_MODEL  -> opcional, por defecto "gpt-4o-mini"
    QDRANT_URL         -> opcional. Si está vacía, se usa Qdrant LOCAL en disco
                          (data/qdrant_local), lo que permite ejecutar el proyecto
                          sin depender de un clúster en la nube.
    QDRANT_API_KEY     -> obligatoria solo si se usa Qdrant en la nube.
"""

import os
from pathlib import Path
import time

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

load_dotenv()

# --- Rutas del proyecto ---------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "procesar"          # PDFs de entrada
PROCESSED_DIR = DATA_DIR / "processed"   # texto plano extraído de cada PDF
METADATA_CSV = DATA_DIR / "metadata.csv"
QDRANT_LOCAL_PATH = DATA_DIR / "qdrant_local"

# --- OpenAI ---------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "models/gemini-2.5-flash")
OPENAI_CHAT_MODEL_FALLBACK = os.getenv("OPENAI_CHAT_MODEL_FALLBACK", "models/gemini-2.0-flash")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_DIM = 384

openai_client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# --- Qdrant ---------------------------------------------------------------
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "contract-chunks"


def get_qdrant_client() -> QdrantClient:
    """Devuelve un cliente de Qdrant.

    - Si QDRANT_URL está definida -> se conecta al clúster en la nube.
    - Si no -> se usa una base local en disco (data/qdrant_local). Así el
      proyecto es reproducible en otra máquina sin necesidad de credenciales
      de Qdrant Cloud (solo hace falta la API key de OpenAI para los embeddings).
    """
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_LOCAL_PATH))


qdrant_client = get_qdrant_client()

# --- Parámetros del RAG ---------------------------------------------------
CHUNK_SIZE = 1200          # tamaño objetivo de cada fragmento (caracteres)
CHUNK_OVERLAP = 200        # solape entre fragmentos para no cortar cláusulas
DEFAULT_K = 5              # nº de fragmentos recuperados por defecto

# Vocabulario controlado de tipos de contrato. Se usa en la extracción para
# que el LLM no devuelva el tipo en formatos distintos (p. ej. "servicios" vs
# "SERVICE AGREEMENT") y los filtros por tipo funcionen de forma fiable.
CONTRACT_TYPES = [
    "servicios",
    "licencia",
    "distribución",
    "alianza estratégica",
    "colaboración",
    "cooperación",
    "desarrollo",
    "suministro",
    "transporte",
    "consultoría",
    "franquicia",
    "joint venture",
    "patrocinio",
    "no competencia",
    "mantenimiento",
    "hosting",
    "otro",
]

# --- Llamada al chat con modelo de respaldo --------------------------------
def chat_completion(messages, tools=None, tool_choice="auto", temperature=0.0):
    """Llama al chat. Si el modelo principal devuelve rate limit (429), reintenta
    automáticamente con el modelo de respaldo definido en el .env."""
    modelos, vistos = [], set()
    for m in (OPENAI_CHAT_MODEL, OPENAI_CHAT_MODEL_FALLBACK):
        if m and m not in vistos:
            vistos.add(m)
            modelos.append(m)

    ultimo_error = None
    for modelo in modelos:
        try:
            kwargs = {"model": modelo, "messages": messages, "temperature": temperature}
            if tools is not None:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice
            return openai_client.chat.completions.create(**kwargs)
        except Exception as e:
            ultimo_error = e
            s = str(e)
            if "429" in s or "RESOURCE_EXHAUSTED" in s.upper():
                print(f"  [chat] '{modelo}' saturado (429), probando modelo de respaldo...")
                time.sleep(2)
                continue
            raise  # otro tipo de error: no insistir
    raise ultimo_error
