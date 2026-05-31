"""
01 · Extracción (Document Loader + metadatos)

Para cada PDF de data/procesar:
  1. Extrae el texto completo y lo guarda en data/processed/<stem>.txt
     (lo usará la indexación para trocear e indexar el CONTENIDO real).
  2. Pide al LLM los metadatos del contrato en JSON (tipo, partes, fechas,
     jurisdicción, etc.). El tipo se restringe a un vocabulario controlado para
     que los filtros por tipo sean fiables. El resultado se guarda en
     data/metadata.csv.

Uso:
    python 01_extraction.py
"""

import json
import logging
import time
import random

import pandas as pd

from src.config import (
    openai_client, OPENAI_CHAT_MODEL, PDF_DIR, PROCESSED_DIR, METADATA_CSV, CONTRACT_TYPES,
)
from src.extract import extraer_texto

logging.basicConfig(level=logging.INFO, format="%(message)s")

EXPECTED_FIELDS = [
    "contract_type", "parties", "start_date", "end_date",
    "jurisdiction", "penalties", "termination_clause", "key_obligations",
]


def extraer_metadatos(texto: str, filename: str) -> dict:
    """Pide al LLM los metadatos del contrato en JSON (con reintentos)."""
    truncado = " ".join(texto.split()[:6000])
    tipos = ", ".join(CONTRACT_TYPES)
    prompt = f"""Analiza el siguiente contrato y extrae estos campos en JSON. Si un campo no aparece, pon null.

Campos:
- contract_type: UNO de esta lista exacta (en minúscula): {tipos}. Si no encaja, usa "otro".
- parties: lista de partes involucradas.
- start_date: fecha de inicio (YYYY-MM-DD).
- end_date: fecha de fin (YYYY-MM-DD).
- jurisdiction: jurisdicción aplicable (país, estado...).
- penalties: descripción de penalizaciones por incumplimiento.
- termination_clause: resumen breve de la cláusula de terminación.
- key_obligations: obligaciones clave por parte (máximo 3 por parte).

Responde ÚNICAMENTE con el JSON.

Contrato:
{truncado}"""

    response = None
    for intento in range(1, 5):
        try:
            response = openai_client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},  # garantiza JSON válido
            )
            break
        except Exception as exc:
            logging.warning("Fallo OpenAI (%d/4) en %s: %s", intento, filename, exc)
            if intento < 4:
                time.sleep(2 ** (intento - 1) + random.uniform(0, 0.5))

    fields = {}
    if response is not None:
        try:
            fields = json.loads(response.choices[0].message.content)
        except (json.JSONDecodeError, TypeError, AttributeError):
            logging.warning("JSON no parseable para %s", filename)

    # Normalizar tipo al vocabulario controlado.
    tipo = str(fields.get("contract_type") or "").strip().lower()
    fields["contract_type"] = tipo if tipo in CONTRACT_TYPES else "otro"

    for k in EXPECTED_FIELDS:
        fields.setdefault(k, None)
    fields["filename"] = filename
    return fields


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted([p for p in PDF_DIR.iterdir()
                   if p.suffix.lower() == ".pdf" and p.is_file()])

    registros = []
    for i, pdf in enumerate(pdfs, 1):
        print(f"[{i}/{len(pdfs)}] {pdf.name}")
        texto = extraer_texto(pdf)
        if not texto or not texto.strip():
            print(f"  ⚠️  Sin texto legible, se omite: {pdf.name}")
            continue
        # Guardar texto completo para la indexación.
        (PROCESSED_DIR / f"{pdf.stem}.txt").write_text(texto, encoding="utf-8")
        registros.append(extraer_metadatos(texto, pdf.name))

    df = pd.DataFrame(registros)
    df.to_csv(METADATA_CSV, index=False)
    print(f"\n✓ {len(df)} contratos. Metadatos en {METADATA_CSV}")
    print(f"✓ Textos completos en {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
