"""Registre JSON des documents ingeres (metadonnees niveau document)."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import settings
from app.schemas import DocumentInfo

_REGISTRY_PATH = settings.data_dir / "documents.json"


def _load() -> dict[str, dict]:
    if not _REGISTRY_PATH.exists():
        return {}
    try:
        return json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save(data: dict[str, dict]) -> None:
    _REGISTRY_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_document(
    doc_id: str,
    filename: str,
    pages: int,
    chunks: int,
) -> DocumentInfo:
    data = _load()
    record = {
        "doc_id": doc_id,
        "filename": filename,
        "pages": pages,
        "chunks": chunks,
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "indexed",
    }
    data[doc_id] = record
    _save(data)
    return DocumentInfo(**record)


def list_documents() -> list[DocumentInfo]:
    data = _load()
    docs = [DocumentInfo(**rec) for rec in data.values()]
    return sorted(docs, key=lambda d: d.uploaded_at, reverse=True)


def get_document(doc_id: str) -> Optional[DocumentInfo]:
    record = _load().get(doc_id)
    return DocumentInfo(**record) if record else None


def remove_document(doc_id: str) -> Optional[DocumentInfo]:
    data = _load()
    record = data.pop(doc_id, None)
    if record:
        _save(data)
        return DocumentInfo(**record)
    return None


def filenames_map() -> dict[str, str]:
    """doc_id -> nom de fichier, pour enrichir les sources citees."""
    return {doc_id: rec["filename"] for doc_id, rec in _load().items()}
