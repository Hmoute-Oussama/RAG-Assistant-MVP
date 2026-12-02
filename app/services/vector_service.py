"""Phase 2 - Stockage et recherche de vecteurs dans ChromaDB."""

from typing import Any, Optional

import chromadb

from app.config import settings
from app.schemas import Chunk


class VectorStore:
    """Encapsule la collection ChromaDB utilisee pour le RAG."""

    def __init__(self) -> None:
        # Client persistant : les vecteurs survivent au redemarrage.
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        # Espace cosinus (coherent avec les embeddings normalises).
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ #
    # Ecriture
    # ------------------------------------------------------------------ #
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"doc_id": c.doc_id, "page": c.page or 0, "index": c.index}
                for c in chunks
            ],
        )

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    # ------------------------------------------------------------------ #
    # Lecture
    # ------------------------------------------------------------------ #
    def query(
        self,
        embedding: list[float],
        top_k: int,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Recherche les top_k chunks les plus proches.

        Retourne une liste de dicts : text, doc_id, page, distance, score.
        """
        where = self._build_where(doc_ids)
        raw = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for text, meta, distance in zip(documents, metadatas, distances):
            results.append(
                {
                    "text": text,
                    "doc_id": meta.get("doc_id"),
                    "page": meta.get("page") or None,
                    "index": meta.get("index"),
                    "distance": float(distance),
                    # distance cosinus -> similarite : 1 = identique.
                    "score": 1.0 - float(distance),
                }
            )
        return results

    def count(self) -> int:
        return self.collection.count()

    @staticmethod
    def _build_where(doc_ids: Optional[list[str]]) -> Optional[dict[str, Any]]:
        if not doc_ids:
            return None
        if len(doc_ids) == 1:
            return {"doc_id": doc_ids[0]}
        return {"doc_id": {"$in": doc_ids}}


# Singleton paresseux
_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
