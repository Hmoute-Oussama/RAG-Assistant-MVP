"""Frontend Streamlit du RAG Assistant (MVP).

Lancement :
    streamlit run streamlit_app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv

from app.ui import api_client, theme

load_dotenv()

API_BASE_URL = os.getenv("RAG_API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)
theme.inject_theme()


# --------------------------------------------------------------------------- #
# Etat de session
# --------------------------------------------------------------------------- #
st.session_state.setdefault("messages", [])          # historique de chat
st.session_state.setdefault("last_preview", None)    # apercu des chunks ingeres
st.session_state.setdefault("selected_doc_ids", [])  # filtre pour la recherche


# --------------------------------------------------------------------------- #
# Sante de l'API
# --------------------------------------------------------------------------- #
def _health() -> dict | None:
    try:
        return api_client.health()
    except Exception:
        return None


health = _health()
api_ok = health is not None
gemini_ok = bool(health and health.get("gemini_configured"))
doc_count = health.get("documents", 0) if health else 0

theme.header(
    subtitle="Retrieval-Augmented Generation · Ingestion PDF · Recherche vectorielle",
    status_html=(
        theme.status_item(f"API {'en ligne' if api_ok else 'hors ligne'} · {API_BASE_URL}", api_ok)
        + theme.status_item(f"Gemini {'configure' if gemini_ok else 'non configure'}", gemini_ok)
        + theme.status_item(f"{doc_count} document(s) indexe(s)", doc_count > 0)
    ),
)

if not api_ok:
    st.error(
        "L'API FastAPI est injoignable. Demarre le backend : "
        "`python -m app.main` (ou `uvicorn app.api:app --reload`)."
    )
    st.stop()


# --------------------------------------------------------------------------- #
# Onglets
# --------------------------------------------------------------------------- #
tab_ingest, tab_search, tab_chat, tab_docs = st.tabs(
    ["01 · Ingestion", "02 · Recherche", "03 · Chat", "04 · Documents"]
)


# =========================================================================== #
# 01 - Ingestion
# =========================================================================== #
with tab_ingest:
    st.subheader("Importer un document PDF")
    st.caption("Extraction du texte → decoupage en chunks → embeddings → ChromaDB.")

    uploaded = st.file_uploader("Depose un PDF", type=["pdf"])

    if uploaded is not None:
        if st.button("Ingerer le document", type="primary"):
            with st.spinner("Ingestion en cours (extraction, chunking, embeddings)..."):
                try:
                    result = api_client.upload_document(uploaded.name, uploaded.getvalue())
                    st.session_state["last_preview"] = result
                    st.success(
                        f"{result['document']['filename']} indexe · "
                        f"{result['document']['pages']} page(s) · "
                        f"{result['document']['chunks']} chunk(s)"
                    )
                except api_client.ApiError as exc:
                    st.error(str(exc))

    preview = st.session_state.get("last_preview")
    if preview:
        st.markdown("#### Apercu des chunks generes")
        st.caption(
            f"Document : {preview['document']['filename']} — "
            f"affichage des {len(preview['preview'])} premiers chunks."
        )
        for chunk in preview["preview"]:
            page = chunk.get("page")
            theme.card(
                meta_left=f"chunk #{chunk['index']}",
                meta_right=f"page {page}" if page else "page ?",
                body=chunk["text"],
            )


# =========================================================================== #
# 02 - Recherche (test de similarite sans LLM)
# =========================================================================== #
with tab_search:
    st.subheader("Recherche par similarite")
    st.caption("Query → embedding → Top-K chunks les plus proches (sans generation).")

    col_q, col_k = st.columns([4, 1])
    with col_q:
        search_query = st.text_input("Requete", placeholder="ex : difference entre bridge et host network")
    with col_k:
        search_k = st.slider("Top-K", min_value=1, max_value=10, value=5)

    if st.button("Rechercher") and search_query.strip():
        with st.spinner("Recherche vectorielle..."):
            try:
                response = api_client.search(search_query, search_k)
                results = response["results"]
                if not results:
                    st.warning("Aucun resultat. As-tu ingere au moins un document ?")
                for i, r in enumerate(results, start=1):
                    theme.card(
                        meta_left=f"#{i} · {r.get('filename') or r['doc_id']}",
                        meta_right=f"page {r['page']}" if r.get("page") else "page ?",
                        body=r["text"],
                        score=r["score"],
                    )
                    st.caption(f"score de similarite : {r['score']:.4f} (distance {r['distance']:.4f})")
            except api_client.ApiError as exc:
                st.error(str(exc))


# =========================================================================== #
# 03 - Chat (retrieval + generation)
# =========================================================================== #
with tab_chat:
    st.subheader("Assistant documentaire")
    st.caption("Le LLM repond uniquement a partir du contexte recupere, avec citations.")

    with st.expander("Filtrer sur certains documents (optionnel)"):
        try:
            docs = api_client.list_documents()
        except api_client.ApiError:
            docs = []
        if docs:
            options = {f"{d['filename']} ({d['doc_id']})": d["doc_id"] for d in docs}
            chosen = st.multiselect("Documents a interroger", list(options.keys()))
            st.session_state["selected_doc_ids"] = [options[c] for c in chosen]
        else:
            st.caption("Aucun document indexe pour l'instant.")

    top_k = st.slider("Top-K contexte", min_value=1, max_value=10, value=4, key="chat_topk")

    # Historique
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander(f"Sources ({len(message['sources'])})"):
                    for i, s in enumerate(message["sources"], start=1):
                        theme.card(
                            meta_left=f"Source {i} · {s.get('filename') or s['doc_id']}",
                            meta_right=f"page {s['page']}" if s.get("page") else "page ?",
                            body=s["text"],
                            score=s["score"],
                        )

    question = st.chat_input("Pose ta question sur les documents...")
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Recherche du contexte puis generation..."):
                try:
                    response = api_client.query(
                        question,
                        top_k,
                        st.session_state.get("selected_doc_ids") or None,
                    )
                    answer = response["answer"]
                    sources = response["sources"]
                except api_client.ApiError as exc:
                    answer, sources = f"Erreur : {exc}", []
            st.markdown(answer)
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for i, s in enumerate(sources, start=1):
                        theme.card(
                            meta_left=f"Source {i} · {s.get('filename') or s['doc_id']}",
                            meta_right=f"page {s['page']}" if s.get("page") else "page ?",
                            body=s["text"],
                            score=s["score"],
                        )

        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


# =========================================================================== #
# 04 - Documents
# =========================================================================== #
with tab_docs:
    st.subheader("Gestion des documents")
    try:
        docs = api_client.list_documents()
    except api_client.ApiError as exc:
        docs = []
        st.error(str(exc))

    if not docs:
        st.caption("Aucun document indexe.")
    for d in docs:
        col_info, col_action = st.columns([5, 1])
        with col_info:
            theme.card(
                meta_left=f"{d['filename']}",
                meta_right=f"{d['chunks']} chunks · {d['pages']} pages",
                body=f"doc_id : {d['doc_id']}\ningere le : {d['uploaded_at']}",
            )
        with col_action:
            if st.button("Supprimer", key=f"del_{d['doc_id']}"):
                try:
                    api_client.delete_document(d["doc_id"])
                    st.success(f"{d['filename']} supprime.")
                    st.rerun()
                except api_client.ApiError as exc:
                    st.error(str(exc))
