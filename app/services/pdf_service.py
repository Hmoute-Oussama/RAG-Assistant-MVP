"""Phase 1 - Extraction du texte d'un PDF page par page (PyMuPDF)."""

from pathlib import Path

import pymupdf  # PyMuPDF


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Retourne une liste (numero_de_page, texte) pour chaque page du PDF.

    Les pages vides sont conservees mais leur texte est vide : le chunker
    les ignorera.
    """
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            text = page.get_text("text")
            pages.append((page_index, text))
    return pages
