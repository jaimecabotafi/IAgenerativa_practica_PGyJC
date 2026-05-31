"""
Agente RAG (recuperador).

Recibe una tarea en lenguaje natural y, mediante tool-calling (patrón ReAct
"from scratch": el LLM piensa qué herramienta usar, la ejecuta y observa el
resultado), recupera evidencia relevante de los contratos. NO interpreta ni
analiza: solo devuelve los fragmentos recuperados, ya etiquetados con sus
identificadores de cita [n].

Devuelve un dict {context, sources}:
  - context: bloque de texto con los fragmentos etiquetados [n] (lo lee el analista)
  - sources: lista estructurada de fragmentos (la usa el orquestador para verificar citas)
"""

import json
from datetime import datetime
from typing import Dict, List

from src.config import openai_client, OPENAI_CHAT_MODEL
from src.tools import dispatch_tool, CONTENT_TOOLS

RAG_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_contract_clauses",
            "description": (
                "Busca los FRAGMENTOS de texto de contratos más relevantes para una consulta "
                "(RAG sobre el contenido real, no sobre metadatos). Usa filtros opcionales si la "
                "pregunta menciona tipo de contrato, jurisdicción o fechas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Tema o pregunta a buscar en el texto"},
                    "k": {"type": "integer", "description": "Nº de fragmentos a recuperar (3 por defecto, hasta 10 para preguntas amplias)"},
                    "contract_type": {"type": "string", "description": "Filtra por tipo (ej: servicios, licencia, distribución)"},
                    "jurisdiction": {"type": "string", "description": "Filtra por jurisdicción (ej: California, New York)"},
                    "start_after": {"type": "string", "description": "Fecha de inicio mínima (YYYY-MM-DD)"},
                    "end_before": {"type": "string", "description": "Fecha de vencimiento máxima (YYYY-MM-DD)"},
                    "file_name": {"type": "string", "description": "Limita la búsqueda a un contrato concreto"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_contract_summary",
            "description": (
                "Recupera fragmentos representativos de UN contrato concreto (por su nombre de "
                "fichero exacto) para poder resumirlo o analizarlo en detalle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_name": {"type": "string", "description": "Nombre exacto del fichero del contrato"},
                },
                "required": ["file_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_collection_stats",
            "description": "Estadísticas del corpus: total de contratos, tipos y jurisdicciones.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_contracts",
            "description": "Lista los contratos del corpus, opcionalmente filtrando por tipo.",
            "parameters": {
                "type": "object",
                "properties": {"contract_type": {"type": "string", "description": "Tipo de contrato (opcional)"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_expiring_contracts",
            "description": "Contratos ordenados por fecha de vencimiento (de más próximo a más lejano).",
            "parameters": {
                "type": "object",
                "properties": {"contract_type": {"type": "string", "description": "Tipo de contrato (opcional)"}},
                "required": [],
            },
        },
    },
]


def run_rag_agent(task: str) -> Dict:
    """Ejecuta el agente recuperador y devuelve {context, sources}."""
    hoy = datetime.today().strftime("%d/%m/%Y")
    messages = [
        {
            "role": "system",
            "content": (
                f"Hoy es {hoy}. "
                "Eres un especialista en RECUPERACIÓN de información contractual. "
                "Tu único trabajo es localizar y devolver la evidencia relevante usando las herramientas; "
                "no interpretes ni opines. "
                "Para preguntas sobre el CONTENIDO o las cláusulas de los contratos usa "
                "search_contract_clauses (el parámetro 'query' es siempre obligatorio). "
                "Para preguntas sobre cuántos contratos hay o qué tipos existen usa get_collection_stats o list_contracts. "
                "Para vencimientos usa get_expiring_contracts. "
                "Si la pregunta menciona fechas o jurisdicción, pásalas como filtros. "
                "Cuando termines, devuelve un breve resumen de qué has recuperado."
            ),
        },
        {"role": "user", "content": task},
    ]

    sources: List[Dict] = []      # fragmentos acumulados (para citas)
    contexto_chunks: List[str] = []  # bloques de contexto con etiquetas [n]
    next_id = 1

    for _ in range(4):  # límite de iteraciones para evitar bucles
        response = openai_client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=messages,
            tools=RAG_TOOLS,
            tool_choice="auto",
            temperature=0.0,
        )
        message = response.choices[0].message

        if not message.tool_calls:
            # El agente ha terminado. Devolvemos el contexto recuperado (con [n]).
            # Si no se recuperó nada vía herramientas de contenido, devolvemos el
            # texto del propio agente (p. ej. estadísticas) como contexto.
            context = "\n\n".join(contexto_chunks) if contexto_chunks else (message.content or "")
            return {"context": context, "sources": sources}

        messages.append(message)
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            print(f"  [RAG] {name}({args})")
            result = dispatch_tool(name, args, id_start=next_id)

            if name in CONTENT_TOOLS:  # devuelve dict {context, sources}
                sources.extend(result["sources"])
                next_id += len(result["sources"])
                contexto_chunks.append(result["context"])
                tool_content = result["context"]
            else:  # herramienta de metadatos -> str
                tool_content = result

            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_content})

    context = "\n\n".join(contexto_chunks) if contexto_chunks else ""
    return {"context": context, "sources": sources}
