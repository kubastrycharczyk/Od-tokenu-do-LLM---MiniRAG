"""Logika RAG (Slajd 56): łączy wyszukiwanie wektorowe z generowaniem odpowiedzi przez LLM."""

from clients import ask_mistral, embed_texts
from db import SQL_SEARCH, search_chunks


def answer_question(question: str, use_rag: bool = True) -> dict:
    # Wariant BEZ RAG — sam dekoder odpowiada z pamięci (często zgaduje konkretne liczby).
    if not use_rag:
        messages = [
            {"role": "system", "content": "Odpowiadaj krótko po polsku na pytanie studenta Politechniki Śląskiej."},
            {"role": "user", "content": question},
        ]
        return {"answer": ask_mistral(messages), "messages": messages}

    # Wariant Z RAG:
    # 1. Enkoder zamienia pytanie na wektor 384D (z przedrostkiem 'query:').
    q_vec = embed_texts([question], prefix="query: ")[0]

    # 2. Baza pgvector wyszukuje 5 najbliższych fragmentów regulaminu (operator <=>).
    chunks = search_chunks(q_vec)

    # 3. Doklejamy znalezione fragmenty do promptu (Slajd 56: model ma przeczytać, nie zgadywać).
    context = "\n\n---\n\n".join(
        f"[Fragment {i} | {c['section']} | podobieństwo={c['similarity']:.3f}]\n{c['content']}"
        for i, c in enumerate(chunks, start=1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Jesteś asystentem studenta Politechniki Śląskiej. "
                "Odpowiadaj zwięźle po polsku WYŁĄCZNIE na podstawie podanych fragmentów regulaminu "
                "i zawsze podaj numer paragrafu (§). Jeśli w fragmentach brak odpowiedzi, napisz wprost, że nie ma jej w regulaminie."
            ),
        },
        {"role": "user", "content": f"Fragmenty regulaminu:\n{context}\n\nPytanie: {question}"},
    ]

    # 4. Dekoder pisze odpowiedź ze źródłami; zwracamy też ślad kroków dla zakładki "Jak to działa".
    return {
        "answer": ask_mistral(messages),
        "query_vector": q_vec,
        "sql": SQL_SEARCH,
        "chunks": chunks,
        "messages": messages,
    }
