"""Warstwa bazy danych (PostgreSQL + pgvector) — zapis i wyszukiwanie wektorów (Slajd 13, 28, 52)."""

import psycopg

from config import DATABASE_URL

# Slajd 13 i 28: operator `<=>` liczy dystans cosinusowy (1 - cos).
# Im mniejszy dystans (bliżej 0), tym bardziej zbliżone znaczenie (cos bliżej 1).
SQL_SEARCH = """SELECT id, section, content,
       1 - (embedding <=> %s::vector) AS similarity
FROM chunks
ORDER BY embedding <=> %s::vector
LIMIT 5;"""


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def save_chunks(chunks: list[tuple[str, str]], embeddings: list[list[float]]) -> None:
    """Slajd 52: tworzy tabelę chunks z kolumną vector(384) i zapisuje fragmenty regulaminu."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("DROP TABLE IF EXISTS chunks;")
            cur.execute(
                """
                CREATE TABLE chunks (
                    id SERIAL PRIMARY KEY,
                    section TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(384) NOT NULL
                );
                """
            )
            for (section, content), vec in zip(chunks, embeddings):
                cur.execute(
                    "INSERT INTO chunks (section, content, embedding) VALUES (%s, %s, %s::vector);",
                    (section, content, _vec_literal(vec)),
                )
        conn.commit()


def search_chunks(query_vec: list[float]) -> list[dict]:
    """Zwraca 5 najbardziej podobnych fragmentów regulaminu dla wektora pytania."""
    vec_str = _vec_literal(query_vec)
    try:
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(SQL_SEARCH, (vec_str, vec_str))
                rows = cur.fetchall()
    except psycopg.errors.UndefinedTable as exc:
        raise LookupError("Baza jest pusta. Uruchom: docker compose run --rm backend python ingest.py") from exc

    return [
        {"id": cid, "section": sec, "content": txt, "similarity": float(sim)}
        for cid, sec, txt, sim in rows
    ]
