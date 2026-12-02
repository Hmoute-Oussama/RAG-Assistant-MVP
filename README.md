# RAG Assistant MVP

A minimal **Retrieval-Augmented Generation** web application: upload PDF documents, ask questions in natural language, and get answers grounded in the actual content of your files, with page-level citations.

The goal of this MVP is to demonstrate the full RAG pipeline end to end: ingestion, chunking, embeddings, vector search, retrieval and grounded generation.

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
  - [Global architecture](#global-architecture)
  - [Ingestion pipeline](#ingestion-pipeline)
  - [Query flow](#query-flow)
  - [Deployment](#deployment)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
  - [Local run](#local-run)
  - [Docker](#docker)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Frontend](#frontend)
- [Roadmap](#roadmap)
- [RAG concepts covered](#rag-concepts-covered)

---

## Features

- Import PDF documents (courses, documentation, reports)
- Automatic text extraction, page by page
- Chunking with size and overlap control
- Vector embeddings + persistent vector store
- Similarity search with relevance scores
- Question answering grounded in retrieved context
- Source display: document name, page number, similarity score
- Document management: list and delete indexed documents
- Runs with a Google Gemini API key, or any compatible model

---

## Architecture

### Global architecture

<img src="architecture%20globale.svg" alt="Global architecture" width="100%">

The system is split into four layers:

| Layer | Responsibility |
|---|---|
| Frontend (Streamlit) | Upload, chat, sources and document management |
| Backend (FastAPI) | REST API, ingestion pipeline, retrieval pipeline |
| Storage | ChromaDB vector store + chunk metadata |
| LLM | Answer generation from retrieved context |

### Ingestion pipeline

<img src="ingestion%20flow.svg" alt="Ingestion flow" width="100%">

`PDF → text per page → chunks → embeddings → ChromaDB`

### Query flow

<img src="query%20flow.svg" alt="Query flow" width="100%">

`question → query embedding → top-K similarity search → prompt with context → grounded answer + citations`

### Deployment

<img src="deploiment.svg" alt="Deployment" width="100%">

Two services (API + UI) built from the same image, sharing a mounted `./data` volume.

---

## Tech stack

| Component | Technology |
|---|---|
| Backend / API | Python + FastAPI + Uvicorn |
| PDF extraction | PyMuPDF |
| Chunking | LangChain Text Splitters |
| Embeddings | ChromaDB built-in ONNX model (`all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB (persistent, cosine similarity) |
| LLM | Google Gemini (`google-genai`) |
| Frontend | Streamlit |
| Deployment | Docker + Docker Compose |

> Note on embeddings: `chromadb` ships with an ONNX embedding function, so **PyTorch is not required**. This keeps the install light and fast.

---

## Project structure

```
RAG Assistant/
├── app/
│   ├── api.py                    FastAPI routes
│   ├── main.py                   uvicorn entry point
│   ├── config.py                 Settings loaded from .env
│   ├── schemas.py                Pydantic API contracts
│   ├── services/
│   │   ├── pdf_service.py        Phase 1 - PDF text extraction
│   │   ├── chunk_service.py      Phase 1 - text splitting
│   │   ├── embedding_service.py  Phase 2 - embeddings
│   │   ├── vector_service.py     Phase 2 - ChromaDB operations
│   │   ├── llm_service.py        Phase 3 - prompt + Gemini call
│   │   ├── rag_service.py        Pipeline orchestration
│   │   └── registry.py           Indexed documents registry
│   └── ui/
│       ├── theme.py              Streamlit styling
│       └── api_client.py         HTTP client (UI -> API)
├── data/
│   ├── uploads/                  Uploaded PDFs
│   └── chroma/                   Vector store persistence
├── streamlit_app.py              Streamlit application (4 tabs)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── architecture globale.svg
├── ingestion flow.svg
├── query flow.svg
└── deploiment.svg
```

---

## Quick start

### Local run

Requirements: Python 3.11+ and a Google Gemini API key.

```bash
# 1. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env      # Windows: Copy-Item .env.example .env
# then set GEMINI_API_KEY in .env

# 4. Start the API (terminal 1)
uvicorn app.api:app --port 8000

# 5. Start the UI (terminal 2)
streamlit run streamlit_app.py
```

- API: http://localhost:8000
- UI: http://localhost:8501
- Interactive API docs: http://localhost:8000/docs

### Docker

```bash
docker compose up --build
```

Same URLs. The `./data` folder is mounted as a volume so the vector store survives container restarts.

---

## Configuration

All settings are read from `.env` (see [.env.example](.env.example)).

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | _(empty)_ | Google Gemini API key. Required for answer generation |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Gemini model used for generation |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Number of chunks retrieved per query |
| `RAG_API_BASE_URL` | `http://localhost:8000` | API URL used by the frontend |

Storage defaults to `./data` (`data/uploads` for PDFs, `data/chroma` for the vector store) and the ChromaDB collection is named `rag_documents`.

**Note:** settings are loaded once at startup. After editing `.env`, restart the API.

### Model fallback

The generator is resilient to model availability changes. If the configured model returns a retryable error (model retired `404`, quota `429`, or overload `503`), it automatically falls back to the next model in the chain:

```
GEMINI_MODEL -> gemini-3.8-flash -> gemini-3.7-flash -> gemini-3.6-flash
```

Each request also has a 60-second timeout so a saturated model never blocks the app indefinitely.

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Status, whether Gemini is configured, document count |
| `POST` | `/api/documents` | Upload a PDF (`multipart/form-data`, field `file`) |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Delete a document and its vectors |
| `POST` | `/api/search` | Similarity search only (no generation) |
| `POST` | `/api/query` | Full RAG: retrieval + grounded answer |

Example:

```bash
# Upload
curl -X POST http://localhost:8000/api/documents -F "file=@docker.pdf"

# Ask a question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between a bridge network and a host network?", "top_k": 4}'
```

---

## Frontend

The Streamlit app has four tabs:

| Tab | Purpose |
|---|---|
| `01 · Ingestion` | Upload a PDF, preview the generated chunks |
| `02 · Recherche` | Similarity search with scores, no LLM |
| `03 · Chat` | Conversational Q&A with source citations |
| `04 · Documents` | List and delete indexed documents |

---

## Roadmap

- [x] Phase 1 - Document ingestion (PDF, text, chunks)
- [x] Phase 2 - Embeddings & vector database
- [x] Phase 3 - Retrieval & generation
- [x] Phase 4 - Chat interface, history, sources, document management

Possible next steps:

- Hybrid search (BM25 + vector search)
- Reranking for better relevance
- Conversation memory
- Multi-PDF RAG with per-document filtering
- Evaluation with Recall@K and MRR
- Protection against prompt injection inside documents

---

## RAG concepts covered

| Concept | What it demonstrates |
|---|---|
| Chunking | Why documents are split, and the role of size / overlap |
| Embeddings | Representing text as vectors |
| Vector search | Finding semantically similar passages |
| Top-K | Selecting the best chunks |
| Similarity score | Measuring proximity between query and chunks |
| Prompt engineering | Constraining the LLM to the retrieved context |
| Hallucinations | Limiting unsupported answers, citing sources |
