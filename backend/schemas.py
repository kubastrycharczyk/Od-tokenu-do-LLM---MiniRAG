"""Slajd 60: modele Pydantic — walidacja danych przychodzących do endpointów API."""

from pydantic import BaseModel


class TokenizeReq(BaseModel):
    text: str


class EmbedReq(BaseModel):
    texts: list[str]


class AskReq(BaseModel):
    question: str
    use_rag: bool = True
