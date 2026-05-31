# Analizador de Contratos con RAG y multiagente

Sistema que automatiza el análisis de contratos comerciales (dataset CUAD) mediante:

- **RAG real sobre el contenido** de los contratos: el texto se trocea en fragmentos,
  se indexa en un vector store (Qdrant) y se recuperan los pasajes relevantes para cada pregunta.
- **Patrón multiagente** (Orquestador → Agente RAG → Agente Analista) con *tool-calling*.
- **Citas verificables**: cada afirmación del analista se ancla a un fragmento concreto
  (fichero + nº de fragmento + rango de caracteres) y el sistema comprueba que las citas
  existen y que las frases entrecomilladas aparecen literalmente en la fuente.

## Arranque rápido

```bash
python -m venv .venv && source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # y rellena OPENAI_API_KEY
python 01_extraction.py     # PDFs -> texto + metadata.csv
python 02_indexing.py       # trocea, embebe e indexa en Qdrant
streamlit run 03_app.py     # interfaz de chat
```

Por defecto, si dejas `QDRANT_URL` vacío en `.env`, se usa **Qdrant en local** (en disco),
así que solo necesitas una API key de OpenAI para ejecutarlo de principio a fin.

Documentación detallada en [`README/GUIA_EJECUCION.md`](README/GUIA_EJECUCION.md) y
[`README/ARQUITECTURA.md`](README/ARQUITECTURA.md).

## Datos

La entrega ya incluye 35 contratos en `data/procesar/` y `data/metadata.csv`.
El dataset completo CUAD está en https://zenodo.org/record/4595826 (solo necesario si quieres
ampliar el corpus con `scripts/select_pdfs.py`).
