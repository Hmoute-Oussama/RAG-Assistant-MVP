"""Theme simple : fond clair, une seule couleur d'accent, aucune decoration.

Expose trois helpers utilises par streamlit_app.py : inject_theme, header, card.
"""

import streamlit as st

# Palette volontairement minimale.
BG = "#FFFFFF"
SURFACE = "#F9FAFB"
BORDER = "#E5E7EB"
TEXT = "#1F2933"
MUTED = "#6B7280"
ACCENT = "#2563EB"
GREEN = "#059669"

CSS = """
<style>
/* Pleine largeur : le contenu occupe tout l'ecran */
.block-container,
.stMainBlockContainer {
    max-width: 100%;
    padding: 2rem 2.5rem 4rem 2.5rem;
}

/* En-tete */
.simple-header {
    border-bottom: 2px solid #E5E7EB;
    padding-bottom: 14px;
    margin-bottom: 20px;
}
.simple-header .title {
    font-size: 26px;
    font-weight: 700;
    color: #1F2933;
    margin: 0;
}
.simple-header .subtitle {
    color: #6B7280;
    font-size: 14px;
    margin-top: 4px;
}
.status-row { display: flex; gap: 18px; margin-top: 12px; flex-wrap: wrap; }
.status-item {
    display: flex; align-items: center; gap: 7px;
    font-size: 13px; color: #6B7280;
}
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.dot.on { background: #059669; }
.dot.off { background: #DC2626; }

/* Carte */
.simple-card {
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.simple-card .meta {
    display: flex; justify-content: space-between; gap: 12px;
    font-size: 12px; color: #6B7280; margin-bottom: 8px;
}
.simple-card .body {
    color: #1F2933; font-size: 14px; line-height: 1.55;
    white-space: pre-wrap;
}
.badge {
    font-size: 12px; color: #2563EB;
    background: #EFF6FF; border-radius: 4px;
    padding: 1px 8px;
}

/* Barre de score */
.score-track {
    height: 5px; background: #E5E7EB; border-radius: 3px;
    margin-top: 10px; overflow: hidden;
}
.score-fill { height: 100%; background: #2563EB; }

/* Chat */
[data-testid="stChatMessage"] {
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(subtitle: str, status_html: str = "") -> None:
    st.markdown(
        f"""
        <div class="simple-header">
            <p class="title">RAG Assistant</p>
            <div class="subtitle">{subtitle}</div>
            <div class="status-row">{status_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_item(label: str, on: bool) -> str:
    cls = "on" if on else "off"
    return f'<div class="status-item"><span class="dot {cls}"></span>{label}</div>'


def card(meta_left: str, meta_right: str, body: str, score: float | None = None) -> None:
    score_html = ""
    if score is not None:
        pct = max(0.0, min(1.0, score)) * 100
        score_html = (
            f'<div class="score-track"><div class="score-fill" style="width:{pct:.1f}%"></div></div>'
        )
    st.markdown(
        f"""
        <div class="simple-card">
            <div class="meta"><span>{meta_left}</span><span class="badge">{meta_right}</span></div>
            <div class="body">{_escape(body)}</div>
            {score_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
