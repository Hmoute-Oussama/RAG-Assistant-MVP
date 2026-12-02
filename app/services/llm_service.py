"""Phase 3 - Generation de la reponse avec le LLM (Gemini API).

Prompt engineering : le modele est strictement contraint au contexte fourni
afin de limiter les hallucinations et de citer ses sources.
"""

from functools import lru_cache
from typing import Optional

from google import genai
from google.genai import errors as genai_errors

from app.config import settings

# Modeles essayes dans l'ordre si le modele principal est indisponible
# (retire par Google = 404, surcharge temporaire = 503, quota = 429).
FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
]

# Codes HTTP declenchant le passage au modele suivant.
_FALLBACK_STATUS = {404, 429, 500, 502, 503, 504}

# Timeout par requete (ms) : evite les blocages quand un modele est sature.
_REQUEST_TIMEOUT_MS = 60_000


SYSTEM_INSTRUCTION = """Tu es un assistant documentaire specialise dans le question-answering (RAG).

Regles strictes :
1. Reponds UNIQUEMENT a partir du CONTEXTE fourni ci-dessous.
2. Si le contexte ne contient pas l'information, reponds exactement :
   "Je ne trouve pas cette information dans les documents fournis."
3. N'invente jamais de faits, de chiffres ou de sources.
4. Cite tes sources sous la forme [Source N, page P] apres chaque affirmation
   qui provient du contexte.
5. Reponds de maniere claire, concise et structuree.
6. Reponds dans la meme langue que la question."""


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY n'est pas configuree. Renseigne le fichier .env."
        )
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options={"timeout": _REQUEST_TIMEOUT_MS},
    )


def build_prompt(question: str, contexts: list[dict]) -> str:
    """Construit le prompt final a partir des chunks recuperes."""
    if contexts:
        blocks = []
        for i, ctx in enumerate(contexts, start=1):
            page = ctx.get("page")
            page_label = f"page {page}" if page else "page inconnue"
            blocks.append(
                f"[Source {i} | {ctx.get('filename', 'document')} | {page_label}]\n"
                f"{ctx['text']}"
            )
        context_text = "\n\n".join(blocks)
    else:
        context_text = "(aucun contexte disponible)"

    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"=== CONTEXTE ===\n{context_text}\n=== FIN CONTEXTE ===\n\n"
        f"Question : {question}\n\nReponse :"
    )


def _model_candidates() -> list[str]:
    """Modele configure d'abord, puis les replis (sans doublon)."""
    candidates: list[str] = []
    for model in [settings.gemini_model, *FALLBACK_MODELS]:
        if model and model not in candidates:
            candidates.append(model)
    return candidates


def generate_answer(question: str, contexts: list[dict]) -> str:
    """Envoie le prompt a Gemini et retourne le texte de la reponse.

    Bascule automatiquement sur un modele de repli si le modele courant
    est retire ou momentanement indisponible.
    """
    client = _get_client()
    prompt = build_prompt(question, contexts)

    last_error: Optional[Exception] = None
    for model in _model_candidates():
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            text: Optional[str] = getattr(response, "text", None)
            if text:
                return text
            last_error = RuntimeError(f"le modele {model} n'a renvoye aucune reponse")
        except genai_errors.APIError as exc:
            last_error = exc
            if getattr(exc, "code", None) not in _FALLBACK_STATUS:
                raise

    raise RuntimeError(f"Aucun modele Gemini n'a pu repondre. Derniere erreur : {last_error}")
