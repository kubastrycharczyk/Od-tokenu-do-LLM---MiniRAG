# Od tokenu do RAG — Regulamin studiów PŚ (praktyczny przykład z wykładu)

Mini-aplikacja do prezentacji **„Od tokenu do LLM-a”** (Slajd 64). Pozwala zadawać pytania do **Regulaminu studiów Politechniki Śląskiej** i podejrzeć krok po kroku, jak działają tokeny, embeddingi oraz architektura RAG.

---

## 1. Jak to działa (mapa po wykładzie)

Całość uruchamia się w 4 lekkich kontenerach (Slajd 49), które rozmawiają ze sobą w sieci Dockera:

```
Przeglądarka (:8501)
   │
   ▼
frontend (Streamlit) ──► backend (FastAPI :8000) ──► embeddings (TEI: multilingual-e5-small)
                                │                             [lokalny enkoder · Slajd 47]
                                ├──► db (PostgreSQL + pgvector)
                                │       [pamięć wektorowa · Slajd 52]
                                └──► Mistral API (mistral-small-latest)
                                        [zewnętrzny dekoder · Slajd 34, 59]
```

1. **Raz, przed uruchomieniem czatu** skrypt [backend/ingest.py](backend/ingest.py) tnie plik z regulaminem na paragrafy (`§`), zamienia każdy fragment na wektor 384D w lokalnym kontenerze `embeddings` i zapisuje go w Postgresie (`db`) — dokładnie tak jak na **Slajdach 52–55**.
2. **Gdy zadajesz pytanie**, `backend` koduje pytanie tym samym enkoderem (z przedrostkiem `query:`), znajduje w Postgresie 5 najbliższych fragmentów (`ORDER BY embedding <=> ... LIMIT 5` — **Slajd 13 i 28**), dokleja je do promptu i wysyła do Mistrala (**Slajd 56 i 59**).

---

## 2. Czego potrzebujesz przed startem?

1. **Docker Desktop** (na Windows/Mac) albo Docker + Docker Compose (na Linuxie).
2. **Klucz API Mistral** — darmowy klucz testowy założysz na [console.mistral.ai](https://console.mistral.ai/) (zmienna `MISTRAL_API_KEY`).

---

## 3. Jak to odpalić krok po kroku

### Krok 1: Utwórz plik `.env`

```bash
cp .env.example .env
```

Otwórz `.env` w edytorze i wklej swój klucz:

```env
MISTRAL_API_KEY=twoj_klucz_z_mistral
```

> **Ważne (Windows / Linux / Intel Mac):**
> Domyślna konfiguracja używa obrazu TEI pod Apple Silicon (`arm64`). Jeśli masz komputer z procesorem **x86_64** (Intel/AMD), odkomentuj w `.env` drugą linijkę:
> ```env
> TEI_IMAGE=ghcr.io/huggingface/text-embeddings-inference:cpu-latest
> ```

### Krok 2: Zbuduj i uruchom kontenery

```bash
docker compose up -d --build
```

Przy pierwszym uruchomieniu Docker pobierze obrazy bazy i TEI oraz ściągnie model `intfloat/multilingual-e5-small` do wolumenu `hf` (może to zająć 1–2 minuty). Możesz podejrzeć postęp poleceniem:

```bash
docker compose ps
docker compose logs -f embeddings
```

### Krok 3: Załaduj regulamin do bazy wektorowej (jednorazowo)

```bash
docker compose run --rm backend python ingest.py
```

Skrypt podzieli [Regulamin_studiow_Tekst_ujednolicony_obowiazujacy_od_1.10.2021_r.md](Regulamin_studiow_Tekst_ujednolicony_obowiazujacy_od_1.10.2021_r.md) na **103 fragmenty**, policzy im wektory i zapisze je w tabeli `chunks` w Postgresie.

### Krok 4: Otwórz aplikację

- **Aplikacja (Streamlit):** [http://localhost:8501](http://localhost:8501)
  - **Mini chat** — prosty czat z regulaminem (okrojony do 15 linijek kodu UI).
  - **Jak to działa** — 3 zakładki z wykładu:
    1. **Tokeny** (Slajd 7) — wpisz np. `krzesełko` i zobacz podział na pod-słowa i ID.
    2. **Embeddingi** (Slajdy 6, 11, 13) — macierz podobieństwa cosinusowego i rzut 384D → 2D (PCA).
    3. **RAG** (Slajdy 28, 56, 59) — przełącznik **z RAG / bez RAG** oraz podgląd wektora, zapytania SQL, Top 5 fragmentów i pełnego promptu.
- **Swagger API backendu:** [http://localhost:8000/docs](http://localhost:8000/docs) — możesz wywołać endpointy `/tokenize`, `/embed`, `/ask` bezpośrednio z przeglądarki.

---

## 4. Przykładowe pytania do przetestowania

W zakładce **RAG** wyłącz na chwilę przełącznik **Użyj RAG**, zadaj poniższe pytania i porównaj z odpowiedzią **z RAG**:

1. *„Ile % ECTS trzeba mieć, żeby zaliczyć semestr?”* — bez RAG model często zgaduje polskie limity z innych uczelni; z RAG wskazuje **70% punktów ECTS (§ 49)**.
2. *„Ile dni ma prowadzący na ogłoszenie wyników egzaminu?”* — z RAG podaje **3 dni robocze (§ 44)**.
3. *„Ile razy można powtarzać semestr z powodu braku ECTS?”* — z RAG wskazuje **jednorazowe skierowanie (§ 50 ust. 3)**.
4. *„Ile kosztuje powtarzanie przedmiotu?”* — przykład granicy RAG: w regulaminie nie ma cennika w złotówkach, jest tylko odesłanie do zarządzenia rektora (**§ 5**).

---

## 5. Gdzie zaglądać w kodzie (mapa plików)

Wszystkie pliki mają komentarze z odniesieniami do slajdów. Prosty schemat powiązań między plikami backendu znajduje się też w osobnym pliku: [SCHEMAT_BACKENDU.md](SCHEMAT_BACKENDU.md).

| Plik | Co robi | Slajdy |
|---|---|---|
| [compose.yaml](compose.yaml) | Definicja 4 kontenerów i sieci | 47, 49, 52 |
| [backend/config.py](backend/config.py) | Zmienne środowiskowe (`.env`) | — |
| [backend/schemas.py](backend/schemas.py) | Modele Pydantic (walidacja żądań API) | 60 |
| [backend/db.py](backend/db.py) | Zapis i wyszukiwanie wektorów w `pgvector` (`<=>`) | 13, 28, 52 |
| [backend/clients.py](backend/clients.py) | Klienci HTTP do TEI (`/tokenize`, `/embed`) i Mistrala | 34, 47, 55, 59 |
| [backend/rag.py](backend/rag.py) | Przepływ RAG: embedding pytania → SQL → prompt → LLM | 56 |
| [backend/main.py](backend/main.py) | Endpointy FastAPI (`/health`, `/tokenize`, `/embed`, `/ask`) | 59, 60 |
| [backend/ingest.py](backend/ingest.py) | Cięcie Markdowna po `§` i ładowanie bazy offline | 52–55 |
| [frontend/app.py](frontend/app.py) | Strona startowa z wyborem widoku | 64 |
| [frontend/pages/1_Chat.py](frontend/pages/1_Chat.py) | Minimalny chat w kilkunastu linijkach kodu | 56, 59 |
| [frontend/pages/2_Jak_to_dziala.py](frontend/pages/2_Jak_to_dziala.py) | Wizualizacja tokenów, embeddingów (PCA) i kroków RAG | 6–13, 28, 56, 59 |

---

## 6. Przydatne komendy

- Zatrzymanie kontenerów: `docker compose down`
- Przebudowanie po zmianach w kodzie: `docker compose up -d --build`
- Pełne wyczyszczenie bazy i pobranego modelu: `docker compose down -v`
