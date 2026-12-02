"""API FastAPI exposant le pipeline RAG au frontend Streamlit."""

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import (
    DocumentInfo,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
)
from app.services import registry, rag_service
from app.services.vector_service import get_vector_store

app = FastAPI(
    title="RAG Assistant API",
    version="0.1.0",
    description="Ingestion PDF, recherche vectorielle et generation groundee (MVP).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Sante
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        gemini_configured=bool(settings.gemini_api_key),
        documents=len(registry.list_documents()),
    )


# --------------------------------------------------------------------------- #
# Documents (Phase 1)
# --------------------------------------------------------------------------- #
@app.post("/api/documents", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptes.")

    # Ecriture dans un fichier temporaire, puis ingestion.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        return rag_service.ingest_pdf(tmp_path, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    return registry.list_documents()


@app.delete("/api/documents/{doc_id}", response_model=DocumentInfo)
def delete_document(doc_id: str) -> DocumentInfo:
    doc = registry.remove_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document introuvable.")
    get_vector_store().delete_document(doc_id)
    return doc


# --------------------------------------------------------------------------- #
# Recherche (Phase 2)
# --------------------------------------------------------------------------- #
@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    try:
        return rag_service.search(request.query, request.top_k)
    except Exception as exc:  # pragma: no cover - remonte l'erreur au frontend
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------------------------------- #
# Question / Reponse (Phase 3)
# --------------------------------------------------------------------------- #
@app.post("/api/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY n'est pas configuree dans le fichier .env.",
        )
    try:
        return rag_service.answer(request.question, request.top_k, request.doc_ids)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc)) from exc
