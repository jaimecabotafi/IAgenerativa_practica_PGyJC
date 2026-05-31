"""
03 · Interfaz (Streamlit)

Chatbot que llama al orquestador, el cual coordina el agente RAG (recuperación
sobre el contenido) y el agente Analista (análisis con citas verificables).

Ejecución:
    streamlit run 03_app.py
"""

import streamlit as st

from src.orchestrator import run_orchestrator

st.set_page_config(page_title="Analizador de Contratos", page_icon="📄", layout="centered")
st.title("📄 Analizador de Contratos")
st.caption("RAG sobre el contenido de contratos comerciales, con citas verificables.")

with st.expander("Ejemplos de preguntas"):
    ejemplos = [
        "¿Qué cláusulas de terminación tienen los contratos de servicios?",
        "¿Qué contratos vencen antes de 2021?",
        "Resume el contrato ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT(1).PDF",
        "Compara las penalizaciones por incumplimiento entre los contratos de licencia",
        "¿Cuántos contratos hay y de qué tipos?",
    ]
    for ej in ejemplos:
        if st.button(ej):
            st.session_state.pregunta_ejemplo = ej

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

pregunta = st.chat_input("Escribe tu pregunta sobre los contratos...")
if "pregunta_ejemplo" in st.session_state:
    pregunta = st.session_state.pop("pregunta_ejemplo")

if pregunta:
    with st.chat_message("user"):
        st.markdown(pregunta)
    st.session_state.messages.append({"role": "user", "content": pregunta})

    with st.chat_message("assistant"):
        with st.spinner("Analizando contratos..."):
            respuesta = run_orchestrator(pregunta, history=st.session_state.messages)
        st.markdown(respuesta)
    st.session_state.messages.append({"role": "assistant", "content": respuesta})
