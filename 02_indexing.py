"""
02 · Indexación (Text Splitter + Embeddings + Vector Store)

Construye el índice RAG sobre el CONTENIDO de los contratos:
  1. Lee el texto completo de cada contrato (data/processed/<stem>.txt; si no
     existe, lo extrae del PDF al vuelo).
  2. Lo trocea en fragmentos solapados (Text Splitter).
  3. Calcula los embeddings de los fragmentos por lotes.
  4. Sube cada fragmento a Qdrant como un punto, con su texto y la metadata del
     contrato (para filtrar) y los offsets de caracteres (para citas verificables).

Uso:
    python 02_indexing.py
"""

import uuid
import math

import pandas as pd
from qdrant_client.models import Distance, VectorParams, PointStruct, PayloadSchemaType

from src.config import (
    qdrant_client, COLLECTION_NAME, VECTOR_DIM, PDF_DIR, PROCESSED_DIR,
    METADATA_CSV, CHUNK_SIZE, CHUNK_OVERLAP,
)
from src.extract import extraer_texto, split_text
from src.tools import get_embeddings, _date_to_int


def _clean(v) -> str:
    if v is None:
        return ""
    try:
        if isinstance(v, float) and math.isnan(v):
            return ""
    except (ValueError, TypeError):
        pass
    return str(v)


def crear_coleccion():
    existentes = [c.name for c in qdrant_client.get_collections().collections]
    if COLLECTION_NAME in existentes:
        qdrant_client.delete_collection(COLLECTION_NAME)
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )
    # Índices de payload para que los filtros sean rápidos.
    for field, schema in [
        ("file_name", PayloadSchemaType.KEYWORD),
        ("contract_type", PayloadSchemaType.KEYWORD),
        ("jurisdiction", PayloadSchemaType.KEYWORD),
        ("start_date_int", PayloadSchemaType.INTEGER),
        ("end_date_int", PayloadSchemaType.INTEGER),
    ]:
        qdrant_client.create_payload_index(COLLECTION_NAME, field_name=field, field_schema=schema)
    print(f"✓ Colección '{COLLECTION_NAME}' creada.")


def _texto_contrato(filename: str) -> str:
    """Texto completo del contrato: preferimos el .txt ya extraído; si no, el PDF."""
    txt = PROCESSED_DIR / f"{filename.rsplit('.', 1)[0]}.txt"
    if txt.exists():
        return txt.read_text(encoding="utf-8")
    pdf = PDF_DIR / filename
    return extraer_texto(pdf) if pdf.exists() else ""


def main():
    df = pd.read_csv(METADATA_CSV)
    print(f"✓ {len(df)} contratos en {METADATA_CSV}")
    crear_coleccion()

    # 1) Trocear todos los contratos, guardando metadata + offsets por fragmento.
    chunks_text, chunks_payload = [], []
    for _, row in df.iterrows():
        filename = _clean(row.get("filename"))
        texto = _texto_contrato(filename)
        if not texto.strip():
            print(f"  ⚠️  Sin texto para {filename}, se omite.")
            continue

        fragmentos = split_text(texto, CHUNK_SIZE, CHUNK_OVERLAP)
        offset = 0
        for idx, frag in enumerate(fragmentos):
            start = texto.find(frag[:60], offset)  # offset aproximado del fragmento
            start = start if start >= 0 else offset
            end = start + len(frag)
            offset = max(offset, start + 1)
            chunks_text.append(frag)
            chunks_payload.append({
                "file_name": filename,
                "chunk_index": idx,
                "n_chunks": len(fragmentos),
                "char_start": start,
                "char_end": end,
                "text": frag,
                "contract_type": _clean(row.get("contract_type")),
                "jurisdiction": _clean(row.get("jurisdiction")),
                "start_date": _clean(row.get("start_date")),
                "end_date": _clean(row.get("end_date")),
                "start_date_int": _date_to_int(_clean(row.get("start_date"))) or 0,
                "end_date_int": _date_to_int(_clean(row.get("end_date"))) or 99999999,
                "parties": _clean(row.get("parties")),
            })
        print(f"  ✓ {filename}: {len(fragmentos)} fragmentos")

    # 2) Embeddings por lotes.
    print(f"\nGenerando embeddings de {len(chunks_text)} fragmentos...")
    vectores = get_embeddings(chunks_text)

    # 3) Subir a Qdrant en lotes.
    points = [PointStruct(id=str(uuid.uuid4()), vector=v, payload=p)
              for v, p in zip(vectores, chunks_payload)]
    for i in range(0, len(points), 256):
        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points[i:i + 256])

    print(f"\n✓ {len(points)} fragmentos indexados en Qdrant.")


if __name__ == "__main__":
    main()
