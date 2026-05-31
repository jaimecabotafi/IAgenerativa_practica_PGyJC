"""
Agente orquestador (punto de entrada del sistema).

Coordina el patrón multiagente:
  1. Decide, según la pregunta, qué agentes usar.
  2. Llama al agente RAG para recuperar evidencia (fragmentos + fuentes).
  3. Si la pregunta requiere análisis, llama al agente Analista pasándole esa
     evidencia, y el analista responde citando [n].
  4. Verifica las citas de la respuesta contra las fuentes recuperadas y añade
     un apéndice de "Fuentes" verificable.

Detalles de implementación importantes frente a la versión anterior:
  - El historial se añade UNA sola vez (antes la pregunta actual entraba por
    triplicado en el contexto).
  - Las fuentes recuperadas viajan como estado de Python (rag_sources), no por
    los mensajes del LLM, para poder verificar las citas al final.
"""

import json
from datetime import datetime

from src.config import openai_client, OPENAI_CHAT_MODEL
from src.rag_agent import run_rag_agent
from src.analyst_agent import run_analyst_agent
from src.tools import verify_citations, format_sources_appendix

ORCHESTRATOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "call_rag_agent",
            "description": (
                "Llama al agente RAG para recuperar evidencia (fragmentos) de los contratos. "
                "Úsalo SIEMPRE como primer paso antes de analizar nada."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Qué recuperar y con qué filtros"}
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_analyst_agent",
            "description": (
                "Llama al agente Analista para razonar sobre la evidencia ya recuperada. "
                "Úsalo SIEMPRE después del agente RAG, nunca antes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Qué análisis hacer"}
                },
                "required": ["task"],
            },
        },
    },
]


def run_orchestrator(user_question: str, history: list = None) -> str:
    """Responde a la pregunta del usuario coordinando RAG y Analista."""
    history = history or []
    hoy = datetime.today().strftime("%d/%m/%Y")

    messages = [
        {
            "role": "system",
            "content": (
                f"Hoy es {hoy}. "
                "Eres el orquestador de un sistema de análisis de contratos. "
                "Decide qué agentes usar según la pregunta:\n"
                "- Para buscar/recuperar o para preguntas sobre cantidad, tipos o vencimientos: call_rag_agent.\n"
                "- Para analizar, comparar, resumir o identificar riesgos: call_rag_agent primero y "
                "luego call_analyst_agent.\n"
                "- Para un saludo o una pregunta trivial, responde directamente sin llamar a agentes.\n"
                "Adapta el flujo a lo que realmente necesita la pregunta."
            ),
        }
    ]
    # Historial previo SIN duplicar la pregunta actual. La app añade la pregunta
    # al historial antes de llamar, así que si el último mensaje es ya esta
    # pregunta, lo excluimos para no meterla dos veces.
    historial = history
    if history and history[-1].get("role") == "user" and history[-1].get("content") == user_question:
        historial = history[:-1]
    for msg in historial:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_question})

    rag_context = None
    rag_sources = []

    for _ in range(5):
        response = openai_client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=messages,
            tools=ORCHESTRATOR_TOOLS,
            tool_choice="auto",
        )
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content

        messages.append(message)
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            print(f"[Orquestador] -> {name}")

            if name == "call_rag_agent":
                rag = run_rag_agent(args["task"])
                rag_context = rag["context"]
                rag_sources = rag["sources"]
                result = rag_context or "No se recuperó evidencia."

            elif name == "call_analyst_agent":
                # El analista produce la respuesta final con citas [n]. Corto-
                # circuitamos aquí para devolverla verificada y con sus fuentes,
                # evitando que una síntesis posterior del orquestador rompa las citas.
                answer = run_analyst_agent(task=args["task"], contracts_context=rag_context or "")
                answer, citadas, avisos = verify_citations(answer, rag_sources)
                return answer + format_sources_appendix(citadas, avisos)

            else:
                result = f"Herramienta desconocida: {name}"

            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})

    # Si terminó el bucle con evidencia pero sin análisis (p. ej. listados),
    # devolvemos el contexto recuperado con su apéndice de fuentes.
    if rag_sources:
        _, citadas, avisos = verify_citations("", rag_sources)
        return (rag_context or "") + format_sources_appendix(rag_sources, avisos)
    return rag_context or "No se pudo obtener una respuesta."
