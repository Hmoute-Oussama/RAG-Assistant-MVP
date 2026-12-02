"""Orchestration du pipeline RAG (ingestion, recherche, generation)."""

import shutil
import uuid
from pathlib import Path

from app.config import settings
from app.schemas import (
    Chunk,
    IngestResponse,
    QueryResponse,
    SearchResponse,
    SourceChunk,
)
from app.services import registry
from app.services.chunk_service import chunk_pages
from app.services.embedding_service import embed_query, embed_texts
from app.services.llm_service import generate_answer
from app.services.pdf_service import extract_pages
from app.services.vector_service import get_vector_store


# --------------------------------------------------------------------------- #
# Phase 1 + 2 : ingestion
# --------------------------------------------------------------------------- #
def ingest_pdf(source_path: Path, filename: str) -> IngestResponse:
    """Ingere un PDF : extraction -> chunking -> embeddings -> ChromaDB."""
    doc_id = uuid.uuid4().hex[:12]

    # 1. Extraction du texte
    pages = extract_pages(source_path)

    # 2. Chunking
    chunks: list[Chunk] = chunk_pages(doc_id, pages)
    if not chunks:
        raise ValueError(
            "Aucun texte exploitable n'a ete extrait de ce PDF "
            "(document scanne ou vide ?)."
        )

    # 3. Embeddings
    embeddings = embed_texts([c.text for c in chunks])

    # 4. Stockage vectoriel
    store = get_vector_store()
    store.add_chunks(chunks, embeddings)

    # 5. Archivage du fichier + registre
    target = settings.uploads_dir / f"{doc_id}_{filename}"
    shutil.move(str(source_path), str(target))

    doc_info = registry.add_document(
        doc_id=doc_id,
        filename=filename,
        pages=len(pages),
        chunks=len(chunks),
    )

    return IngestResponse(document=doc_info, preview=chunks[:20])


# --------------------------------------------------------------------------- #
# Phase 2 : recherche par similarite
# --------------------------------------------------------------------------- #
def search(
    query: str,
    top_k: int,
    doc_ids: list[str] | None = None,
) -> SearchResponse:
    """Recherche vectorielle pure (sans LLM)."""
    embedding = embed_query(query)
    raw = get_vector_store().query(embedding, top_k=top_k, doc_ids=doc_ids)
    return SearchResponse(query=query, results=_to_sources(raw))


# --------------------------------------------------------------------------- #
# Phase 3 : retrieval + generation
# --------------------------------------------------------------------------- #
def answer(
    question: str,
    top_k: int,
    doc_ids: list[str] | None = None,
) -> QueryResponse:
    """Recupere le contexte pertinent puis genere une reponse groundee."""
    embedding = embed_query(question)
    raw = get_vector_store().query(embedding, top_k=top_k, doc_ids=doc_ids)
    sources = _to_sources(raw)

    contexts = [
        {"text": s.text, "page": s.page, "filename": s.filename} for s in sources
    ]
    text = generate_answer(question, contexts)

    return QueryResponse(answer=text, sources=sources, model=settings.gemini_model)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _to_sources(raw: list[dict]) -> list[SourceChunk]:
    names = registry.filenames_map()
    sources: list[SourceChunk] = []
    for item in raw:
        sources.append(
            SourceChunk(
                doc_id=item["doc_id"],
                filename=names.get(item["doc_id"]),
                text=item["text"],
                page=item.get("page"),
                score=round(item["score"], 4),
                distance=round(item["distance"], 4),
            )
        )
    return sources
