"""
Componentes RAG de carga y troceado de documentos.

Siguiendo el esquema de RAG visto en clase (Document Loaders -> Text Splitters
-> Embedding Models -> Vector Stores -> Retrievers), este módulo cubre las dos
primeras piezas:

- extraer_texto(): el "Document Loader". Convierte un PDF a texto plano. Usa
  PyMuPDF (fitz) por velocidad y, opcionalmente, docling si está instalado y se
  quiere un markdown más limpio.
- split_text(): el "Text Splitter". Trocea el texto en fragmentos solapados,
  intentando cortar por límites naturales (párrafos, frases) para no partir una
  cláusula por la mitad. Se implementa a mano (estilo "from scratch") para no
  depender de un framework y entender bien qué se indexa.
"""

from pathlib import Path
from typing import List

import fitz  # PyMuPDF


# --- Document Loader ------------------------------------------------------

def extraer_texto(pdf_path) -> str:
    """Extrae el texto de un PDF. Devuelve "" si no se puede leer.

    Intenta primero docling (markdown estructurado) si está disponible; si no,
    o si falla, cae a PyMuPDF, que es rápido y suficiente para texto.
    """
    pdf_path = Path(pdf_path)
    if pdf_path.stat().st_size == 0:
        return ""

    # 1) docling (opcional). Da un markdown más limpio pero es lento y descarga
    #    modelos la primera vez, así que es solo un "mejor esfuerzo".
    try:
        from docling.document_converter import DocumentConverter

        md = DocumentConverter().convert(str(pdf_path)).document.export_to_markdown()
        if md and md.strip():
            return md
    except Exception:
        pass

    # 2) PyMuPDF (fallback robusto).
    try:
        doc = fitz.open(str(pdf_path))
        return "\n".join(page.get_text("text") for page in doc)
    except Exception:
        return ""


# --- Text Splitter --------------------------------------------------------

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_recursivo(texto: str, chunk_size: int, separadores: List[str]) -> List[str]:
    """Trocea recursivamente probando separadores de mayor a menor granularidad.

    Es la idea del RecursiveCharacterTextSplitter: si un trozo sigue siendo
    demasiado grande, se vuelve a partir con el siguiente separador más fino.
    """
    if len(texto) <= chunk_size:
        return [texto] if texto.strip() else []

    sep = separadores[0]
    resto = separadores[1:] if len(separadores) > 1 else [""]

    if sep == "":
        # Último recurso: corte duro por longitud.
        return [texto[i:i + chunk_size] for i in range(0, len(texto), chunk_size)]

    partes = texto.split(sep)
    fragmentos: List[str] = []
    actual = ""
    for parte in partes:
        candidato = parte if actual == "" else actual + sep + parte
        if len(candidato) <= chunk_size:
            actual = candidato
        else:
            if actual:
                fragmentos.append(actual)
            # Si una sola parte ya excede el tamaño, se parte con separador más fino.
            if len(parte) > chunk_size:
                fragmentos.extend(_split_recursivo(parte, chunk_size, resto))
                actual = ""
            else:
                actual = parte
    if actual:
        fragmentos.append(actual)
    return [f for f in fragmentos if f.strip()]


def split_text(texto: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Divide el texto en fragmentos de ~chunk_size con un solape de chunk_overlap.

    El solape evita que una cláusula que cae en el borde de dos fragmentos se
    pierda en la búsqueda.
    """
    base = _split_recursivo(texto, chunk_size, _SEPARATORS)
    if chunk_overlap <= 0 or len(base) <= 1:
        return base

    # Añadir solape: a cada fragmento se le antepone la cola del anterior.
    con_solape: List[str] = [base[0]]
    for i in range(1, len(base)):
        cola = base[i - 1][-chunk_overlap:]
        con_solape.append((cola + " " + base[i]).strip())
    return con_solape
