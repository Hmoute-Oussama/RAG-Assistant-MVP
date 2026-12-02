"""Configuration centrale de l'application (lue depuis les variables d'environnement)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du projet : .../RAG Assistant
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Gemini ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"

    # --- Chunking ---
    chunk_size: int = 800
    chunk_overlap: int = 150

    # --- Retrieval ---
    top_k: int = 4

    # --- Stockage ---
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"

    # --- Frontend ---
    rag_api_base_url: str = "http://localhost:8000"

    # Nom de la collection ChromaDB
    collection_name: str = "rag_documents"

    def ensure_dirs(self) -> None:
        """Cree les dossiers de stockage si necessaire."""
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


settings = get_settings()
