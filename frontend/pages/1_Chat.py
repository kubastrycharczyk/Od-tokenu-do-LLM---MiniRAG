"""Mini chat RAG — maksymalnie uproszczony kod UI (cała logika RAG jest w backend/main.py)."""

import os, requests, streamlit as st

BACKEND = os.environ.get("BACKEND_URL", "http://backend:8000")
st.title("Chat z Regulaminem PŚ")

# Historia rozmowy w pamięci sesji przeglądarki
msgs = st.session_state.setdefault("msgs", [])
for m in msgs:
    st.chat_message(m["role"]).write(m["content"])

# Po wysłaniu pytania: dopisujemy je do historii, pytamy backend (/ask) i wyświetlamy odpowiedź
if q := st.chat_input("Zadaj pytanie..."):
    msgs.append({"role": "user", "content": q})
    st.chat_message("user").write(q)
    # Backend robi tu: TEI (query:) -> pgvector (Top 5) -> Mistral (Slajd 56 i 59)
    ans = requests.post(f"{BACKEND}/ask", json={"question": q}, timeout=45).json()["answer"]
    msgs.append({"role": "assistant", "content": ans})
    st.chat_message("assistant").write(ans)
