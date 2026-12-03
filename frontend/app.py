"""Strona wejściowa demo (Slajd 64) — wybór między prostym chatem a widokiem krok po kroku."""

import streamlit as st

st.set_page_config(page_title="RAG Demo – Regulamin PŚ", layout="centered")
st.title("Od tokenu do RAG — Regulamin studiów PŚ")
# Slajd 49: każdy klocek systemu działa jako osobny kontener w Docker Compose.
st.caption("`frontend` (Streamlit) → `backend` (FastAPI) → `embeddings` (TEI) + `db` (pgvector) + Mistral API")

c1, c2 = st.columns(2)
with c1:
    st.page_link("pages/1_Chat.py", label="💬 Mini chat", use_container_width=True)
with c2:
    st.page_link("pages/2_Jak_to_dziala.py", label="🔍 Jak to działa", use_container_width=True)
