# Arquitectura

## Visión general

```
Usuario
  │  pregunta
  ▼
Orquestador ───► Agente RAG ───► Tools (Qdrant + CSV)
  │  (decide)       │ recupera        │
  │                 │ fragmentos      ├─ search_contract_clauses  (RAG sobre contenido)
  │                 │ [1][2][3]...    ├─ get_contract_summary     (un contrato concreto)
  │                 ▼                 ├─ get_collection_stats     (metadatos / CSV)
  │            {context, sources}     ├─ list_contracts           (metadatos / CSV)
  │                                   └─ get_expiring_contracts   (metadatos / CSV)
  ▼
Agente Analista ──► respuesta con citas [n]
  ▼
Verificación de citas ──► respuesta final + apéndice "Fuentes"
```

## Componentes RAG

Siguiendo el esquema de clase (Document Loaders → Text Splitters → Embedding
Models → Vector Stores → Retrievers):

| Componente        | Dónde                        | Detalle |
|-------------------|------------------------------|---------|
| Document Loader   | `src/extract.py`             | `extraer_texto()` (docling opcional + PyMuPDF) |
| Text Splitter     | `src/extract.py`             | `split_text()` recursivo, chunks de 1200 con 200 de solape |
| Embedding Model   | `src/tools.py`               | OpenAI `text-embedding-3-small` (1536 dim), por lotes |
| Vector Store      | Qdrant (`02_indexing.py`)    | colección `contract-chunks`, 1 punto por fragmento |
| Retriever         | `src/tools.py`               | `search_contract_clauses()` con filtros (tipo, jurisdicción, fechas, fichero) |

**Por qué es "RAG de verdad"**: se indexa y se recupera el **texto real** de los
contratos troceado en fragmentos, no una ficha de metadatos. El embedding de cada
punto se calcula sobre el contenido del fragmento, por lo que se pueden encontrar
y citar cláusulas concretas.

## Patrón multiagente (tool-calling estilo ReAct)

- **Orquestador** (`src/orchestrator.py`): decide el flujo. Para preguntas
  analíticas: RAG → Analista. Mantiene como estado de Python las *fuentes*
  recuperadas (no en los mensajes del LLM) para poder verificar las citas.
- **Agente RAG** (`src/rag_agent.py`): bucle de *tool-calling* (piensa → llama
  herramienta → observa) que recupera evidencia y devuelve `{context, sources}`.
  El `context` lleva cada fragmento etiquetado con `[n]`.
- **Agente Analista** (`src/analyst_agent.py`): razona solo sobre el contexto
  recibido y responde citando `[n]`. No accede al vector store.

## Citas verificables

1. Cada fragmento recuperado recibe un id `[n]` y registra su procedencia:
   fichero, nº de fragmento (`chunk_index/n_chunks`) y rango de caracteres.
2. El analista cita `[n]` y, al transcribir, usa comillas angulares «...» con el
   texto literal del fragmento.
3. `verify_citations()` (`src/tools.py`):
   - marca como aviso cualquier `[n]` citado que no exista entre las fuentes,
   - comprueba que cada frase «...» aparezca literalmente (normalizando espacios)
     en el fragmento citado,
   - construye el apéndice **Fuentes** que se adjunta a la respuesta.

Así, el usuario puede abrir el contrato citado en el rango de caracteres indicado
y verificar la afirmación; y el propio sistema detecta alucinaciones de cita.

## Limitaciones y mejoras futuras

- La metadata por contrato la extrae un LLM y puede contener errores; el tipo se
  restringe a un vocabulario controlado para mitigarlo.
- El troceado es por caracteres; un *splitter* por cláusulas jurídicas mejoraría
  los límites de los fragmentos.
- Posibles extensiones: reranking de los fragmentos recuperados, evaluación
  cuantitativa de la recuperación (precisión/recall@k) y patrón *reflection* para
  que el analista revise su propia respuesta.
