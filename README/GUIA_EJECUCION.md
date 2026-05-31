# Guía de ejecución

## Requisitos previos

- Python 3.10+ y un entorno virtual.
- Una API key de OpenAI.
- (Opcional) Credenciales de Qdrant Cloud. Si no las tienes, el proyecto usa
  Qdrant en local automáticamente.

## Pasos

1. **Entorno y dependencias**

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Variables de entorno**

   ```bash
   cp .env.example .env
   ```

   Edita `.env`:
   - `OPENAI_API_KEY` → obligatoria.
   - `OPENAI_CHAT_MODEL` → opcional (por defecto `gpt-4o-mini`).
   - `QDRANT_URL` / `QDRANT_API_KEY` → **déjalas vacías** para usar Qdrant local
     (recomendado para reproducir). Rellénalas solo si quieres usar Qdrant Cloud.

3. **Extracción** (PDFs → texto + metadatos)

   ```bash
   python 01_extraction.py
   ```

   Genera `data/processed/*.txt` (texto completo de cada contrato) y
   `data/metadata.csv` (tipo, partes, fechas, jurisdicción, etc.).

   > La entrega ya incluye `data/metadata.csv`. Este paso solo es imprescindible
   > si quieres regenerarlo o cambiar el corpus.

4. **Indexación** (trocea + embeddings + Qdrant)

   ```bash
   python 02_indexing.py
   ```

   Crea la colección `contract-chunks` y sube un punto por fragmento de contrato.

5. **Aplicación**

   ```bash
   streamlit run 03_app.py
   ```

   Abre http://localhost:8501 y pregunta sobre los contratos (o usa los ejemplos).

## Orden correcto

`01_extraction.py` → `02_indexing.py` → `03_app.py`

(`scripts/select_pdfs.py` es opcional y solo sirve para muestrear PDFs desde
`data/raw/` si reconstruyes el corpus desde CUAD.)

## Si algo falla

- **`01` no encuentra PDFs**: comprueba que `data/procesar/` contiene los `.pdf`.
- **`02` falla al conectar**: si usas Qdrant Cloud, revisa `QDRANT_URL`/`QDRANT_API_KEY`;
  para la opción local, basta con dejarlas vacías.
- **La app no recupera nada**: asegúrate de haber ejecutado `02_indexing.py` con la
  **misma** configuración de Qdrant (local o cloud) que usa la app.

## Nota sobre Qdrant local vs. Cloud

En modo **local** los filtros (tipo, jurisdicción, fechas) funcionan igual, pero
los *índices de payload* no aceleran las búsquedas (Qdrant avisa de ello; es
inofensivo). En **Cloud**, esos índices sí aceleran el filtrado. Para el tamaño
de este corpus (≈35 contratos) la diferencia es irrelevante.
