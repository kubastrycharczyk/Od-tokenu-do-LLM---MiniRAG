"""Klienci HTTP do zewnętrznych usług: lokalnego serwera TEI (Slajd 47) i Mistral API (Slajd 59)."""

import time

import requests

from config import MISTRAL_API_KEY, MISTRAL_MODEL, TEI_URL


def wait_for_tei(timeout_s: int = 120) -> None:
    """Czeka, aż kontener TEI pobierze i załaduje model embeddingów."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(f"{TEI_URL}/health", timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        print("Czekam na start serwera embeddingów (TEI)...")
        time.sleep(3)
    raise RuntimeError(f"TEI pod {TEI_URL} nie odpowiedział w ciągu {timeout_s} s.")


def tokenize_text(text: str) -> list[dict]:
    """Slajd 7: dzieli tekst na pod-słowa i zwraca listę tokenów z ID."""
    resp = requests.post(
        f"{TEI_URL}/tokenize",
        json={"inputs": text, "add_special_tokens": True},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()[0]


def embed_texts(texts: list[str], prefix: str = "query: ") -> list[list[float]]:
    """Slajd 47 i 55: zamienia teksty na znormalizowane wektory 384D przez TEI (/embed).
    Model e5 wymaga przedrostka 'query: ' dla pytań i 'passage: ' dla dokumentów.
    """
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 16):
        batch = [f"{prefix}{t}" for t in texts[i : i + 16]]
        resp = requests.post(
            f"{TEI_URL}/embed",
            json={"inputs": batch, "normalize": True, "truncate": True},
            timeout=60,
        )
        resp.raise_for_status()
        vectors.extend(resp.json())
    return vectors


def ask_mistral(messages: list[dict]) -> str:
    """Slajd 34 i 59: wysyła listę wiadomości (system + user) do dekodera przez POST /v1/chat/completions."""
    if not MISTRAL_API_KEY or MISTRAL_API_KEY.startswith("wklej_"):
        raise ValueError("Ustaw poprawny MISTRAL_API_KEY w pliku .env.")
    resp = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {MISTRAL_API_KEY}"},
        json={"model": MISTRAL_MODEL, "messages": messages, "temperature": 0.1},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
