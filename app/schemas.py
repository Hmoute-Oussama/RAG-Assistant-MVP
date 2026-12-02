"""Modeles Pydantic : contrats d'API entre le frontend et le backend."""

from typing import Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
class Chunk(BaseModel):
    """Un morceau de document pret a etre indexe."""

    id: str
    doc_id: str
    text: str
    page: Optional[int] = None
    index: int


class DocumentInfo(BaseModel):
    """Metadonnees d'un document ingere."""

    doc_id: str
    filename: str
    pages: int
    chunks: int
    uploaded_at: str
    status: str = "indexed"


class IngestResponse(BaseModel):
    document: DocumentInfo
    preview: list[Chunk]


# --------------------------------------------------------------------------- #
# Recherche / Retrieval
# --------------------------------------------------------------------------- #
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class SourceChunk(BaseModel):
    """Chunk retourne par la recherche vectorielle, avec son score."""

    doc_id: str
    filename: Optional[str] = None
    text: str
    page: Optional[int] = None
    score: float  # similarite (1 = identique, plus proche de 0 = eloigne)
    distance: float


class SearchResponse(BaseModel):
    query: str
    results: list[SourceChunk]


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    doc_ids: Optional[list[str]] = None  # filtrer sur un sous-ensemble de documents


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str


class HealthResponse(BaseModel):
    status: str
    gemini_configured: bool
    documents: int
