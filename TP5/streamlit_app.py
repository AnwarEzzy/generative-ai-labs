"""Interface pour le chatbot Agentic RAG LangGraph."""

from uuid import uuid4

import streamlit as st

from models import demo_mode
from rag_graph import build_graph

st.set_page_config(page_title="Assistant des manuels", page_icon="📘")
st.title("Assistant des manuels")
st.caption("Chatbot pour les manuels fictifs PX-200 et TV-310 · " + ("Mode démo" if demo_mode() else "Ollama"))

if "rag" not in st.session_state:
    st.session_state.rag = build_graph(memory=True)
    st.session_state.thread_id = uuid4().hex
    st.session_state.dialogue = []

if st.sidebar.button("Nouvelle conversation"):
    st.session_state.rag = build_graph(memory=True)
    st.session_state.thread_id = uuid4().hex
    st.session_state.dialogue = []

for role, content in st.session_state.dialogue:
    with st.chat_message(role):
        st.markdown(content)

if question := st.chat_input("Par exemple : que signifie le voyant du PX-200 ?"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans les manuels…"):
                result = st.session_state.rag.invoke(
                    {"messages": [{"role": "user", "content": question}]},
                    config={"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 12},
                )
            answer = result["messages"][-1].text
            st.markdown(answer)
            st.session_state.dialogue.extend([("user", question), ("assistant", answer)])
        except Exception:
            st.error("Le chatbot n’a pas pu répondre. Vérifiez la disponibilité du modèle Ollama ou utilisez le mode démo.")
