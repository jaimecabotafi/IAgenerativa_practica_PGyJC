"""
Herramientas (Tools) del sistema.

Separamos dos familias de herramientas:

1) Herramientas de CONTENIDO (RAG real sobre el texto de los contratos).
   Trabajan contra Qdrant, donde están indexados los FRAGMENTOS de texto:
   - search_contract_clauses: recupera los fragmentos más relevantes para una
     consulta, con filtros opcionales. Cada fragmento se devuelve etiquetado
     con un identificador de cita [n] y se registra como "fuente" para poder
     verificar después las citas.
   - get_contract_summary: resume un contrato concreto a partir de sus propios
     fragmentos (búsqueda exacta por nombre de fichero).

2) Herramientas de METADATOS (estructura del corpus).
   Trabajan sobre data/metadata.csv (no necesitan embeddings ni el vector store),
   lo que las hace deterministas y baratas:
   - get_collection_stats, list_contracts, get_expiring_contracts.

Además este módulo contiene la lógica de CITAS VERIFICABLES (build_context,
verify_citations), que es lo que permite que el analista cite [n] y que después
comprobemos que esas citas existen y que las frases entrecomilladas aparecen
literalmente en el fragmento citado.

Nota sobre embeddings: se calculan en LOCAL con sentence-transformers
(all-MiniLM-L6-v2, 384 dimensiones). Así no se depende de la cuota de ninguna
API para indexar/buscar; el LLM de chat (Gemini) se usa solo para razonar.
"""

import json
import re
import time
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from functools import lru_cache

import pandas as pd
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
from src.config import OPENAI_CHAT_MODEL, OPENAI_CHAT_MODEL_FALLBACK

from src.config import (
    openai_client,
    qdrant_client,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    METADATA_CSV,
    DEFAULT_K,
)


# =========================================================================
#  Embeddings (modelo LOCAL, sin API)
# =========================================================================

@lru_cache(maxsize=1)
def _embed_model():
    """Carga el modelo de embeddings una sola vez (se descarga ~90 MB la
    primera vez y queda cacheado)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def get_embedding(text: str) -> List[float]:
    """Embedding de un único texto, calculado en local."""
    return _embed_model().encode(text, normalize_embeddings=True).tolist()


def get_embeddings(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """Embeddings de una lista de textos, en local y por lotes."""
    vs = _embed_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return [v.tolist() for v in vs]

def chat_completion(messages, tools=None, tool_choice="auto", temperature=0.0):
    """Llama al chat de Gemini con el modelo principal y, si hay rate limit (429),
    reintenta con el modelo de respaldo definido en el .env."""
    modelos = [OPENAI_CHAT_MODEL, OPENAI_CHAT_MODEL_FALLBACK]
    ultimo_error = None
    for modelo in modelos:
        for intento in range(3):
            try:
                kwargs = {"model": modelo, "messages": messages, "temperature": temperature}
                if tools is not None:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = tool_choice
                return openai_client.chat.completions.create(**kwargs)
            except Exception as e:
                ultimo_error = e
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e).upper():
                    time.sleep(2)          # pequeña espera y reintento
                    continue
                raise                       # otro error -> no insistir
        # agotados los reintentos de este modelo -> probar el siguiente
        print(f"  [chat] '{modelo}' saturado, probando modelo de respaldo...")
    raise ultimo_error

# =========================================================================
#  Utilidades de fechas y filtros
# =========================================================================

def _date_to_int(fecha: Optional[str]) -> Optional[int]:
    """'2021-05-11' -> 20210511. Permite filtrar por rango en Qdrant con Range."""
    if not fecha:
        return None
    try:
        return int(datetime.strptime(str(fecha)[:10], "%Y-%m-%d").strftime("%Y%m%d"))
    except (ValueError, TypeError):
        return None


def _build_filter(contract_type, jurisdiction, file_name,
                  start_after, end_before) -> Optional[Filter]:
    """Construye el filtro de Qdrant. A diferencia de la versión antigua, el
    filtrado por fecha se hace EN EL SERVIDOR con Range sobre campos enteros
    (start_date_int / end_date_int), no a posteriori en Python sobre un puñado
    de resultados."""
    must = []
    if contract_type:
        must.append(FieldCondition(key="contract_type", match=MatchValue(value=contract_type)))
    if jurisdiction:
        must.append(FieldCondition(key="jurisdiction", match=MatchValue(value=jurisdiction)))
    if file_name:
        must.append(FieldCondition(key="file_name", match=MatchValue(value=file_name)))
    if start_after:
        must.append(FieldCondition(key="start_date_int",
                                    range=Range(gte=_date_to_int(start_after))))
    if end_before:
        must.append(FieldCondition(key="end_date_int",
                                    range=Range(lte=_date_to_int(end_before))))
    return Filter(must=must) if must else None


# =========================================================================
#  Citas verificables
# =========================================================================

def build_context(sources: List[Dict]) -> str:
    """Convierte una lista de fragmentos recuperados en el bloque de contexto
    que recibe el analista, etiquetando cada fragmento con su identificador de
    cita [n] y su procedencia exacta (fichero + fragmento + rango de caracteres).
    """
    bloques = []
    for s in sources:
        cabecera = (f"[{s['id']}] Fuente: {s['file_name']} — "
                    f"fragmento {s['chunk_index'] + 1}/{s['n_chunks']} "
                    f"(caracteres {s['char_start']}–{s['char_end']})")
        bloques.append(f"{cabecera}\n«{s['text'].strip()}»")
    return "\n\n".join(bloques)


def verify_citations(answer: str, sources: List[Dict]) -> Tuple[str, List[Dict], List[str]]:
    """Comprueba las citas de una respuesta del analista.

    Devuelve:
      - answer (sin cambios),
      - citadas: lista de fuentes realmente citadas (id presente en el texto),
      - avisos: lista de problemas detectados (citas a fuentes inexistentes,
                o frases entrecomilladas que no aparecen literalmente en el
                fragmento citado).

    Esto es lo que hace que las citas sean *verificables*: cada [n] queda ligado
    a un fichero y un rango de caracteres comprobable, y validamos que lo
    entrecomillado exista de verdad en el fragmento.
    """
    by_id = {s["id"]: s for s in sources}
    ids_citados = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    avisos: List[str] = []

    # 1) Citas a fuentes que no existen entre las recuperadas.
    for n in sorted(set(ids_citados)):
        if n not in by_id:
            avisos.append(f"La respuesta cita [{n}] pero no existe esa fuente recuperada.")

    citadas = [by_id[n] for n in sorted(set(ids_citados)) if n in by_id]

    # 2) Verificación de frases entrecomilladas: cada «...» debe aparecer
    #    (normalizando espacios) en el texto de alguna fuente citada.
    def _norm(t: str) -> str:
        return re.sub(r"\s+", " ", t).strip().lower()

    textos_citados = " ".join(_norm(s["text"]) for s in citadas)
    for cita in re.findall(r"«(.+?)»", answer):
        if _norm(cita) and _norm(cita) not in textos_citados:
            corta = cita if len(cita) < 60 else cita[:57] + "..."
            avisos.append(f'La cita literal «{corta}» no se encontró en los fragmentos citados.')

    return answer, citadas, avisos


def format_sources_appendix(citadas: List[Dict], avisos: List[str]) -> str:
    """Construye el apéndice de fuentes que se añade a la respuesta final."""
    if not citadas and not avisos:
        return ""
    partes = ["\n\n---\n**Fuentes**"]
    for s in citadas:
        partes.append(f"- [{s['id']}] {s['file_name']} · fragmento "
                      f"{s['chunk_index'] + 1}/{s['n_chunks']} "
                      f"(caracteres {s['char_start']}–{s['char_end']})")
    if avisos:
        partes.append("\n**Avisos de verificación**")
        for a in avisos:
            partes.append(f"- ⚠️ {a}")
    return "\n".join(partes)


# =========================================================================
#  Herramientas de CONTENIDO (RAG sobre Qdrant)
# =========================================================================

def search_contract_clauses(query: str, k: int = DEFAULT_K, contract_type: str = None,
                             jurisdiction: str = None, start_after: str = None,
                             end_before: str = None, file_name: str = None,
                             _id_start: int = 1) -> Dict:
    """Recupera los fragmentos de contrato más relevantes para 'query'.

    Devuelve un dict con:
      - 'context': bloque de texto con los fragmentos etiquetados [n] (para el LLM)
      - 'sources': lista estructurada de fragmentos (para verificar citas)

    El parámetro _id_start permite numerar las citas de forma continua cuando se
    hacen varias búsquedas en un mismo turno.
    """
    query_filter = _build_filter(contract_type, jurisdiction, file_name, start_after, end_before)
    hits = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=get_embedding(query),
        query_filter=query_filter,
        limit=k,
        with_payload=True,
    ).points

    sources: List[Dict] = []
    for i, hit in enumerate(hits):
        p = hit.payload
        sources.append({
            "id": _id_start + i,
            "file_name": p.get("file_name", ""),
            "chunk_index": p.get("chunk_index", 0),
            "n_chunks": p.get("n_chunks", 0),
            "char_start": p.get("char_start", 0),
            "char_end": p.get("char_end", 0),
            "text": p.get("text", ""),
            "score": round(hit.score, 3),
        })

    if not sources:
        return {"context": "No se encontraron fragmentos con esos criterios.", "sources": []}
    return {"context": build_context(sources), "sources": sources}


def get_contract_summary(file_name: str, _id_start: int = 1) -> Dict:
    """Recupera los fragmentos de UN contrato concreto (filtro exacto por nombre)
    y construye un contexto para resumirlo. No usa similitud semántica para
    localizarlo (eso daba errores con nombres exactos): filtra por file_name.
    """
    pts = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]),
        with_payload=True,
        limit=10000,
    )[0]
    if not pts:
        return {"context": f"No se encontró el contrato '{file_name}'.", "sources": []}

    pts.sort(key=lambda x: x.payload.get("chunk_index", 0))
    # Para un resumen no hace falta todo: tomamos inicio, y algunos del medio/fin.
    seleccion = pts[:6] + pts[len(pts) // 2: len(pts) // 2 + 2] + pts[-2:]
    vistos, elegidos = set(), []
    for pt in seleccion:
        ci = pt.payload.get("chunk_index", 0)
        if ci not in vistos:
            vistos.add(ci)
            elegidos.append(pt)

    sources = [{
        "id": _id_start + i,
        "file_name": pt.payload.get("file_name", ""),
        "chunk_index": pt.payload.get("chunk_index", 0),
        "n_chunks": pt.payload.get("n_chunks", 0),
        "char_start": pt.payload.get("char_start", 0),
        "char_end": pt.payload.get("char_end", 0),
        "text": pt.payload.get("text", ""),
    } for i, pt in enumerate(elegidos)]
    return {"context": build_context(sources), "sources": sources}


# =========================================================================
#  Herramientas de METADATOS (CSV) — deterministas, sin embeddings
# =========================================================================

_df_cache = None


def _metadata_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(METADATA_CSV)
    return _df_cache


def get_collection_stats() -> str:
    """Estadísticas del corpus: total, distribución por tipo y por jurisdicción."""
    df = _metadata_df()
    tipos = df["contract_type"].fillna("desconocido").value_counts().to_dict()
    juris = df["jurisdiction"].fillna("desconocida").value_counts().to_dict()
    return (f"Estadísticas del corpus:\n"
            f"- Total de contratos: {len(df)}\n"
            f"- Por tipo: {json.dumps(tipos, ensure_ascii=False)}\n"
            f"- Por jurisdicción: {json.dumps(juris, ensure_ascii=False)}")


def list_contracts(contract_type: str = None) -> str:
    """Lista los contratos (opcionalmente filtrando por tipo)."""
    df = _metadata_df()
    if contract_type:
        df = df[df["contract_type"].fillna("").str.lower() == contract_type.lower()]
    if df.empty:
        return "No hay contratos que cumplan ese criterio."
    filas = [f"- {r['filename']} ({r.get('contract_type', '')})" for _, r in df.iterrows()]
    return f"{len(filas)} contrato(s):\n" + "\n".join(filas)


def get_expiring_contracts(contract_type: str = None) -> str:
    """Contratos con fecha de vencimiento, ordenados de más próximo a vencer a más lejano."""
    df = _metadata_df().copy()
    if contract_type:
        df = df[df["contract_type"].fillna("").str.lower() == contract_type.lower()]
    df = df[df["end_date"].notna()]
    if df.empty:
        return "No hay contratos con fecha de vencimiento registrada para ese criterio."
    df["_end"] = pd.to_datetime(df["end_date"], errors="coerce")
    df = df[df["_end"].notna()].sort_values("_end")
    filas = [f"{i}. {r['filename']} → vence: {r['end_date']}"
             for i, (_, r) in enumerate(df.iterrows(), 1)]
    return "\n".join(filas)


# =========================================================================
#  Dispatcher
# =========================================================================
#
# Conecta el nombre de herramienta (que decide el LLM) con la función real.
# Las herramientas de contenido devuelven dict {context, sources}; las de
# metadatos devuelven str. El agente RAG se encarga de tratar ambos casos.

CONTENT_TOOLS = {"search_contract_clauses", "get_contract_summary"}


def dispatch_tool(tool_name: str, tool_args: dict, id_start: int = 1):
    if tool_name == "search_contract_clauses":
        return search_contract_clauses(_id_start=id_start, **tool_args)
    elif tool_name == "get_contract_summary":
        return get_contract_summary(_id_start=id_start, **tool_args)
    elif tool_name == "get_collection_stats":
        return get_collection_stats()
    elif tool_name == "list_contracts":
        return list_contracts(**tool_args)
    elif tool_name == "get_expiring_contracts":
        return get_expiring_contracts(**tool_args)
    return f"Herramienta desconocida: {tool_name}"