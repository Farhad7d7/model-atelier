from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DATASETS_DIR = DATA_DIR / "datasets"
KNOWLEDGE_BASES_DIR = DATA_DIR / "knowledge_bases"
MODELS_DIR = ROOT / "models"
BASE_MODELS_DIR = MODELS_DIR / "base"
ADAPTERS_DIR = MODELS_DIR / "adapters"
EMBEDDINGS_DIR = MODELS_DIR / "embeddings"
WEB_DIR = ROOT / "web"


@dataclass(frozen=True)
class AppSettings:
    host: str = "127.0.0.1"
    port: int = 7860
    max_new_tokens: int = 256


def ensure_dirs() -> None:
    for path in (UPLOADS_DIR, DATASETS_DIR, KNOWLEDGE_BASES_DIR, BASE_MODELS_DIR, ADAPTERS_DIR, EMBEDDINGS_DIR):
        path.mkdir(parents=True, exist_ok=True)
