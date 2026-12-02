"""Phase 2 - Generation des embeddings.

On utilise l'embedding ONNX integre a ChromaDB (all-MiniLM-L6-v2 via onnxruntime) :
meme qualite que sentence-transformers, mais sans la dependance lourde a torch.
Le modele est telecharge une seule fois puis mis en cache par ChromaDB.
"""

from functools import lru_cache

from chromadb.utils import embedding_functions


@lru_cache(maxsize=1)
def get_model() -> embedding_functions.ONNXMiniLM_L6_V2:
    # EF par defaut de ChromaDB : embeddings normalises (norme L2 = 1),
    # donc directement compatibles avec la similarite cosinus.
    return embedding_functions.ONNXMiniLM_L6_V2()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Encode une liste de textes en vecteurs."""
    if not texts:
        return []
    vectors = get_model()(texts)
    return [[float(value) for value in vector] for vector in vectors]


def embed_query(text: str) -> list[float]:
    """Encode une requete unique."""
    return embed_texts([text])[0]
