"""Krok indeksowania offline (Slajd 52): Regulamin (.md) -> fragmenty (§) -> wektory 384D -> pgvector."""

import re

from clients import embed_texts, wait_for_tei
from config import REGULAMIN_PATH
from db import save_chunks

# Slajd 53 i 55: rozmiar kawałka (chunku) dopasowany do modelu multilingual-e5-small (limit 512 tokenów).
# Zbyt małe kawałki gubią sens, zbyt duże rozmywają wyszukiwanie i przekraczają okno enkodera.
MAX_CHUNK_CHARS = 1200


def parse_chunks(markdown_text: str) -> list[tuple[str, str]]:
    """Slajd 53 i 54: dzieli dokument Markdown po rozdziałach (##) i paragrafach (### §).
    Każdy fragment dostaje nagłówek (metadane), żeby LLM wiedział, z którego § pochodzi tekst.
    """
    chunks: list[tuple[str, str]] = []
    chapter = "Regulamin studiów"
    section = ""
    lines: list[str] = []

    def save_section() -> None:
        if not section or not lines:
            return
        label = f"{chapter} | {section}" if section != chapter else chapter
        body = "\n".join(lines).strip()

        # Rozbijamy po akapitach (\n\n), a bardzo długie listy po pojedynczych liniach (\n).
        units: list[str] = []
        for para in re.split(r"\n\s*\n", body):
            para = para.strip()
            if para:
                units.extend([para] if len(para) <= MAX_CHUNK_CHARS else para.splitlines())

        # Sklejamy jednostki w kawałki <= MAX_CHUNK_CHARS, dokładając nagłówek § do każdego.
        part = ""
        for unit in [u.strip() for u in units if u.strip()]:
            candidate = f"{part}\n\n{unit}" if part else unit
            if len(candidate) <= MAX_CHUNK_CHARS:
                part = candidate
            else:
                if part:
                    chunks.append((label, f"{label}\n\n{part}"))
                part = unit
        if part:
            chunks.append((label, f"{label}\n\n{part}"))

    for line in markdown_text.splitlines():
        if line.startswith("## Spis treści"):
            continue
        if line.startswith("## "):
            save_section()
            lines.clear()
            chapter = line[3:].strip()
            section = chapter if chapter.startswith("ZAŁĄCZNIK") else ""
        elif line.startswith("### § "):
            save_section()
            lines.clear()
            section = line[4:].strip()
        elif section and line.strip() != "---":
            lines.append(line)

    save_section()
    return chunks


def main() -> None:
    # 1. Wczytanie i podział regulaminu na spójne fragmenty (Slajd 53–54)
    chunks = parse_chunks(REGULAMIN_PATH.read_text(encoding="utf-8"))
    print(f"Przygotowano {len(chunks)} fragmentów z {REGULAMIN_PATH.name}.")

    # 2. Zamiana tekstu na wektory 384D przez lokalny enkoder TEI z przedrostkiem 'passage:' (Slajd 47, 55)
    wait_for_tei()
    embeddings = embed_texts([content for _, content in chunks], prefix="passage: ")

    # 3. Zapis fragmentów i wektorów do bazy PostgreSQL + pgvector (Slajd 52)
    save_chunks(chunks, embeddings)
    print(f"Gotowe! Zapisano {len(chunks)} wektorów (384D) w tabeli chunks.")


if __name__ == "__main__":
    main()
