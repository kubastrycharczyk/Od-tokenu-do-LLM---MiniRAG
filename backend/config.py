"""Konfiguracja aplikacji wczytywana ze zmiennych środowiskowych (.env i compose.yaml)."""

import os
from pathlib import Path

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://demo:demo@db:5432/rag")
TEI_URL = os.environ.get("TEI_URL", "http://embeddings:80").rstrip("/")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
MISTRAL_MODEL = "mistral-small-latest"
REGULAMIN_PATH = Path(os.environ.get("REGULAMIN_PATH", "/data/regulamin.md"))
