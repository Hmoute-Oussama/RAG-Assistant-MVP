"""Client HTTP du frontend Streamlit vers l'API FastAPI."""

import os
from typing import Any, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("RAG_API_BASE_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 300  # l'ingestion / la generation peuvent etre longues


class ApiError(RuntimeError):
    """Erreur remontee par l'API, avec un message exploitable par l'UI."""


def _handle(response: requests.Response) -> Any:
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(f"[{response.status_code}] {detail}")
    return response.json()


def health() -> dict:
    return _handle(requests.get(f"{BASE_URL}/health", timeout=10))


def upload_document(filename: str, content: bytes) -> dict:
    files = {"file": (filename, content, "application/pdf")}
    return _handle(requests.post(f"{BASE_URL}/api/documents", files=files, timeout=TIMEOUT))


def list_documents() -> list[dict]:
    return _handle(requests.get(f"{BASE_URL}/api/documents", timeout=30))


def delete_document(doc_id: str) -> dict:
    return _handle(requests.delete(f"{BASE_URL}/api/documents/{doc_id}", timeout=30))


def search(query: str, top_k: int) -> dict:
    payload = {"query": query, "top_k": top_k}
    return _handle(requests.post(f"{BASE_URL}/api/search", json=payload, timeout=TIMEOUT))


def query(question: str, top_k: int, doc_ids: Optional[list[str]] = None) -> dict:
    payload: dict[str, Any] = {"question": question, "top_k": top_k}
    if doc_ids:
        payload["doc_ids"] = doc_ids
    return _handle(requests.post(f"{BASE_URL}/api/query", json=payload, timeout=TIMEOUT))
