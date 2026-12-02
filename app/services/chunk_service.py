"""Phase 1 - Decoupage du texte en chunks (LangChain Text Splitters)."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.schemas import Chunk

# Separateurs tries du plus "gros" au plus "fin" :
# on coupe d'abord paragraphe, puis ligne, puis phrase, puis mot.
_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]


def _build_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=_SEPARATORS,
        length_function=len,
    )


def chunk_pages(
    doc_id: str,
    pages: list[tuple[int, str]],
    min_chars: int = 30,
) -> list[Chunk]:
    """Transforme les pages extraites en une liste de chunks indexes.

    Le chunking est fait page par page afin de conserver la provenance
    (numero de page) pour les citations.
    """
    splitter = _build_splitter()
    chunks: list[Chunk] = []
    running_index = 0

    for page_number, text in pages:
        content = (text or "").strip()
        if not content:
            continue

        for piece in splitter.split_text(content):
            piece = piece.strip()
            if len(piece) < min_chars:
                continue
            chunks.append(
                Chunk(
                    id=f"{doc_id}::{running_index}",
                    doc_id=doc_id,
                    text=piece,
                    page=page_number,
                    index=running_index,
                )
            )
            running_index += 1

    return chunks
