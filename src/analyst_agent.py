"""
Agente analista (razonador).

Recibe la pregunta del usuario y un CONTEXTO con fragmentos de contrato ya
recuperados por el agente RAG, cada uno etiquetado con un identificador de cita
[n]. Su trabajo es analizar esa evidencia (comparar cláusulas, identificar
riesgos, etc.) y redactar la respuesta CITANDO con [n] cada afirmación.

No tiene acceso a Qdrant ni al CSV: solo razona sobre el contexto que se le pasa.
Esto fuerza a que toda afirmación esté anclada a un fragmento concreto y, por
tanto, sea verificable.
"""

from src.config import openai_client, OPENAI_CHAT_MODEL

ANALYST_SYSTEM_PROMPT = """Eres un analista jurídico experto en contratos comerciales.
Recibes una pregunta y una lista de FRAGMENTOS de contrato recuperados, cada uno con un
identificador entre corchetes, por ejemplo [1], [2], ...

Tu trabajo:
- Comparar cláusulas, identificar riesgos legales o financieros, detectar patrones y dar
  recomendaciones accionables.

Reglas de CITAS (obligatorias):
- Cada afirmación sobre un contrato debe ir seguida del identificador del fragmento que la
  respalda, p. ej. "La duración es de 5 años [1].".
- Si transcribes una frase literal del contrato, enciérrala entre comillas angulares «...»
  copiándola EXACTAMENTE del fragmento, y añade su cita [n].
- No cites identificadores que no aparezcan en los fragmentos proporcionados.
- Si la evidencia no es suficiente para responder, dilo explícitamente en lugar de inventar.

Responde en español, de forma precisa y estructurada.
"""


def run_analyst_agent(task: str, contracts_context: str) -> str:
    """Analiza el contexto recuperado y devuelve la respuesta con citas [n]."""
    if not contracts_context or not contracts_context.strip():
        return "No se recuperaron fragmentos de contrato suficientes para analizar la pregunta."

    messages = [
        {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
        {"role": "user", "content": f"Pregunta: {task}\n\nFragmentos disponibles:\n{contracts_context}"},
    ]
    response = openai_client.chat.completions.create(
        model=OPENAI_CHAT_MODEL,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content
