"""Widok edukacyjny: pokazuje na żywo pojęcia z wykładu (Tokeny -> Embeddingi -> RAG)."""

import html
import os

import numpy as np
import plotly.express as px
import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://backend:8000").rstrip("/")
CHIP_COLORS = ["#DBEAFE", "#DCFCE7", "#FEF3C7", "#FCE7F3", "#E0E7FF", "#F3E8FF"]

st.set_page_config(page_title="Jak to działa – RAG Demo", layout="wide")
st.page_link("app.py", label="← Strona startowa")
st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-size: 1.05rem; }
      .tok-chip {
        display: inline-block; border-radius: 8px; padding: 6px 10px;
        margin: 4px; text-align: center; color: #111827; border: 1px solid #CBD5E1;
      }
      .tok-txt { font-weight: 700; font-size: 1.15rem; font-family: monospace; }
      .tok-id  { font-size: 0.85rem; color: #475569; font-family: monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)


def post_backend(path: str, payload: dict) -> dict:
    """Wysyła żądanie do FastAPI i wyciąga czytelny komunikat błędu w razie problemu."""
    resp = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=45)
    if not resp.ok:
        detail = resp.json().get("detail", resp.text) if "application/json" in resp.headers.get("content-type", "") else resp.text
        raise RuntimeError(detail)
    return resp.json()


def preset_buttons(items: list[str], state_key: str, cols_count: int, values: list[str] | None = None) -> None:
    """Rysuje rząd/siatkę przycisków ustawiających gotowy przykład w session_state."""
    cols = st.columns(cols_count)
    for idx, label in enumerate(items):
        if cols[idx % cols_count].button(label, key=f"{state_key}_{idx}", use_container_width=True):
            st.session_state[state_key] = values[idx] if values else label


st.title("Od tokenu do RAG — Jak to działa?")
st.caption("Slajdy 6–13 (tokeny i wektory) · Slajdy 28, 34, 47 (enkoder TEI) · Slajdy 52–59 (RAG)")

tab1, tab2, tab3 = st.tabs(["1. Tokeny", "2. Embeddingi", "3. RAG"])

# ---------------------------------------------------------------------------
# ZAKŁADKA 1: TOKENY (Slajd 7 — Jak komputer ma zrozumieć „krzesło”?)
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Jak tokenizer dzieli słowa na pod-słowa i ID (Slajd 7)")
    st.session_state.setdefault("tok_input", "krzesełko")
    preset_buttons(["krzesełko", "krzesło", "elektryczne", "Politechnika Śląska"], "tok_input", 4)

    text = st.text_input("Wpisz słowo lub zdanie:", key="tok_input")
    if text.strip():
        try:
            tokens = post_backend("/tokenize", {"text": text})["tokens"]
            non_special = [t for t in tokens if not t.get("special")]
            st.write(f"**Tokeny tekstu:** `{len(non_special)}` (razem z `[CLS]`/`[SEP]`: `{len(tokens)}`)")

            # Każdemu tokenowi nadajemy inny pastelowy kolor, żeby było widać podział słowa.
            chips = [
                f'<span class="tok-chip" style="background:{"#F1F5F9" if t.get("special") else CHIP_COLORS[i % len(CHIP_COLORS)]};">'
                f'<div class="tok-txt">{html.escape(t["text"])}</div>'
                f'<div class="tok-id">id: {t["id"]}</div></span>'
                for i, t in enumerate(tokens)
            ]
            st.markdown("".join(chips), unsafe_allow_html=True)

            with st.expander("Tabela tokenów"):
                st.dataframe(
                    [{"Token": t["text"], "ID": t["id"], "Specjalny": t.get("special", False)} for t in tokens],
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as exc:
            st.error(f"Błąd backendu ({BACKEND_URL}): {exc}")

# ---------------------------------------------------------------------------
# ZAKŁADKA 2: EMBEDDINGI (Slajdy 6, 11, 13 — wektory i podobieństwo cosinusowe)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Słowa jako punkty w 384 wymiarach (Slajdy 6, 11, 13)")
    slide_words = "krzesło\nfotel\ntaboret\nstół\nkuchnia\nbiuro\nzarząd\nwyrok"
    st.session_state.setdefault("emb_words", slide_words)

    preset_buttons(
        ["Słowa ze slajdu 6 / 11", "Zwierzęta ze slajdu 12 / 13", "Słownik studencki"],
        "emb_words",
        3,
        values=[
            slide_words,
            "kot\npies\nkoń\nsłoń",
            "egzamin\nzaliczenie\npoprawka\ndziekan\nurlop\nskreślenie\ndyplom",
        ],
    )

    raw_words = st.text_area("Lista słów (jedno w linii):", key="emb_words", height=140)
    words = [w.strip() for w in raw_words.splitlines() if w.strip()]

    if len(words) < 2:
        st.info("Wpisz co najmniej 2 słowa.")
    else:
        try:
            # Wektory są już znormalizowane (długość = 1), więc cos(a, b) to zwykły iloczyn skalarny (Slajd 13).
            vecs = np.array(post_backend("/embed", {"texts": words})["vectors"], dtype=float)
            sim_matrix = np.round(vecs @ vecs.T, 3)

            c_left, c_right = st.columns(2)
            with c_left:
                fig_heat = px.imshow(
                    sim_matrix,
                    x=words,
                    y=words,
                    text_auto=".2f",
                    color_continuous_scale="YlGn",
                    title="Podobieństwo cosinusowe (Slajd 11 i 13)",
                )
                fig_heat.update_layout(height=460, font=dict(size=14))
                st.plotly_chart(fig_heat, use_container_width=True)

            with c_right:
                # Rzutujemy 384 wymiary na 2D metodą PCA (rozkład SVD wycentrowanej macierzy).
                centered = vecs - vecs.mean(axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                coords = centered @ vt[:2].T
                fig_pca = px.scatter(x=coords[:, 0], y=coords[:, 1], text=words, title="Rzut 384D → 2D (PCA)")
                fig_pca.update_traces(
                    textposition="top center",
                    cliponaxis=False,
                    marker=dict(size=14, color="#2563EB"),
                    textfont=dict(size=16),
                )
                fig_pca.update_layout(height=460, xaxis_title="PC1", yaxis_title="PC2", font=dict(size=14))
                st.plotly_chart(fig_pca, use_container_width=True)

            with st.expander(f"Podgląd surowego wektora dla „{words[0]}” (pierwsze 16 z 384 wymiarów)"):
                st.code([round(float(x), 4) for x in vecs[0][:16]])
        except Exception as exc:
            st.error(f"Błąd backendu ({BACKEND_URL}): {exc}")

# ---------------------------------------------------------------------------
# ZAKŁADKA 3: RAG (Slajdy 28, 34, 56, 59 — enkoder szuka, dekoder pisze)
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Enkoder szuka wiedzy, dekoder pisze odpowiedź (Slajdy 28, 34, 56)")
    use_rag = st.toggle("Użyj RAG (szukaj w bazie pgvector)", value=True)
    if use_rag:
        st.success("Tryb **z RAG**: pytanie → TEI (`query:`) → pgvector (Top 5) → Mistral")
    else:
        st.warning("Tryb **bez RAG**: pytanie trafia wprost do Mistrala (bez Regulaminu PŚ)")

    presets = [
        "Ile % ECTS trzeba mieć, żeby zaliczyć semestr?",
        "Ile dni ma prowadzący na ogłoszenie wyników egzaminu?",
        "Ile razy można powtarzać semestr z powodu braku ECTS?",
        "Ile kosztuje powtarzanie przedmiotu?",
    ]
    st.session_state.setdefault("rag_q", presets[0])
    preset_buttons(presets, "rag_q", 2)

    question = st.text_input("Pytanie do Regulaminu studiów PŚ:", key="rag_q")
    if st.button("Zapytaj", type="primary"):
        if not question.strip():
            st.warning("Wpisz pytanie.")
        else:
            try:
                with st.spinner("Przetwarzam zapytanie w backendzie..."):
                    data = post_backend("/ask", {"question": question, "use_rag": use_rag})

                if not use_rag:
                    st.markdown("### Odpowiedź (bez RAG)")
                    st.write(data["answer"])
                    with st.expander("Prompt wysłany do Mistrala (Slajd 59)"):
                        st.json(data["messages"])
                else:
                    st.markdown("### Odpowiedź (z RAG)")
                    st.write(data["answer"])

                    with st.expander("1. Wektor pytania (384 wymiary, przedrostek `query:` — Slajd 55)"):
                        st.write(f"Tekst wysłany do enkodera: `query: {question}`")
                        st.code([round(float(x), 4) for x in data["query_vector"][:16]] + ["..."])

                    with st.expander("2. Zapytanie SQL (pgvector `<=>` = dystans cosinusowy 1 − cos — Slajd 13)"):
                        st.code(data["sql"], language="sql")

                    with st.expander("3. Pięć znalezionych fragmentów (Top 5 — Slajd 56)"):
                        for i, c in enumerate(data["chunks"], start=1):
                            sim = c["similarity"]
                            st.markdown(
                                f"**#{i} · {c['section']}** — podobieństwo `cos = {sim:.3f}` "
                                f"(dystans `{1 - sim:.3f}`, id={c['id']})"
                            )
                            st.caption(c["content"])

                    with st.expander("4. Pełny prompt wysłany do Mistrala (POST /v1/chat/completions — Slajd 59)"):
                        st.json(data["messages"])
            except Exception as exc:
                st.error(f"Błąd: {exc}")
