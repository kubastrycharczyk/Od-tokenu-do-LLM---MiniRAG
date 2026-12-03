"""Punkt wejścia FastAPI: definiuje endpointy i mapuje błędy na kody HTTP."""

import requests
from fastapi import FastAPI, HTTPException

from clients import embed_texts, tokenize_text
from rag import answer_question
from schemas import AskReq, EmbedReq, TokenizeReq

app = FastAPI(title="RAG Demo Backend")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/tokenize")
def tokenize(req: TokenizeReq) -> dict:
    """Slajd 7: podział słowa/zdania na tokeny i ich ID."""
    try:
        return {"tokens": tokenize_text(req.text)}
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Błąd TEI: {exc}") from exc


@app.post("/embed")
def embed(req: EmbedReq) -> dict:
    """Slajd 6, 11, 13: wektory 384D dla listy słów."""
    try:
        return {"vectors": embed_texts(req.texts, prefix="query: ")}
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Błąd TEI: {exc}") from exc


@app.post("/ask")
def ask(req: AskReq) -> dict:
    """Slajd 56 i 59: zapytanie do chatu (z RAG lub bez RAG)."""
    try:
        return answer_question(req.question, use_rag=req.use_rag)
    except (ValueError, LookupError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Błąd połączenia z modelem: {exc}") from exc
