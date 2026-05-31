"""
Utilidad opcional: selecciona una muestra variada de PDFs de data/raw/ y los
copia a data/procesar/. Solo es necesaria si quieres reconstruir el corpus
desde el dataset CUAD completo; la entrega ya incluye data/procesar/ listo.

Uso:
    python scripts/select_pdfs.py
"""

import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TARGET_DIR = ROOT / "data" / "procesar"
N = 35

TARGET_DIR.mkdir(parents=True, exist_ok=True)
pdfs = [p for p in RAW_DIR.rglob("*") if p.suffix.lower() == ".pdf"]
if not pdfs:
    raise SystemExit(f"No se encontraron PDFs en {RAW_DIR}")

# Agrupar por carpeta de primer nivel para asegurar variedad y elegir en round-robin.
grupos = {}
for p in pdfs:
    clave = p.relative_to(RAW_DIR).parts[0] if p.relative_to(RAW_DIR).parts else "."
    grupos.setdefault(clave, []).append(p)
for k in grupos:
    random.shuffle(grupos[k])

seleccion, claves = [], list(grupos.keys())
random.shuffle(claves)
while len(seleccion) < N and any(grupos[k] for k in claves):
    for k in claves:
        if grupos[k] and len(seleccion) < N:
            seleccion.append(grupos[k].pop())

copiados = 0
for src in seleccion[:N]:
    dest = TARGET_DIR / src.name
    s = 1
    while dest.exists():
        dest = TARGET_DIR / f"{src.stem}_{s}{src.suffix}"
        s += 1
    shutil.copy2(src, dest)
    copiados += 1

print(f"Copiados {copiados} archivos a {TARGET_DIR}")
