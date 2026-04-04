"""
Streamlit UI for Nyaya-Sutra.
Run: streamlit run app/main.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
from agents.orchestrator import handle as orchestrator_handle
from rag.retriever import get_loaded_acts
from core.config import ACTS, LLM_PROVIDER, OPENAI_API_KEY, LOCAL_LLM_PATH, VECTOR_DB
from rag.vector_db import get_db_info

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(page_title="Nyaya-Sutra", page_icon="⚖️", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚖️ Nyaya-Sutra")
    st.caption("Indian Legal AI Assistant")
    st.markdown("---")

    act_options = ["ALL"] + list(ACTS.keys())
    act_filter = st.selectbox("Search in Act", act_options, index=0,
                              help="Filter search to a specific act")

    persona = st.radio("Response style", ["citizen", "junior_lawyer"],
                       format_func=lambda x: "👤 Simple (Citizen)" if x == "citizen" else "⚖️ Detailed (Lawyer)")

    top_k = st.slider("Results to retrieve", 3, 15, 5)

    st.markdown("---")

    # Status indicators
    available = get_loaded_acts()
    db_info = get_db_info()
    st.markdown(f"**Vector DB**: `{VECTOR_DB}`")
    if available:
        st.success(f"Collections: {', '.join(available)}")
    else:
        st.error("No indexes! Run `python build_indexes.py`")

    if OPENAI_API_KEY:
        st.info(f"LLM: OpenAI ({LLM_PROVIDER})")
    elif LOCAL_LLM_PATH:
        st.info(f"LLM: Local GGUF")
    else:
        st.warning("No LLM configured (context-only mode)")

    with st.expander("DB Details"):
        for code, stats in db_info.get("acts", {}).items():
            st.caption(f"**{code}**: {stats}")

    st.markdown("---")
    for code, info in ACTS.items():
        st.markdown(f"**{code}**: {info['name']}")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ── Header ──────────────────────────────────────────────────────────────
st.title("⚖️ Nyaya-Sutra")
st.caption("Ask questions about BNS, BNSS & BSA — India's new criminal laws")

# ── Chat history ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f"- **{s.get('act', '?')} §{s.get('section_number', '?')}** "
                        f"— {s.get('title', '')} (score: {s.get('score', 0):.2f})"
                    )

# ── Chat input ──────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about Indian criminal law..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching legal database..."):
            af = act_filter if act_filter != "ALL" else None
            result = orchestrator_handle(
                question=prompt,
                act_filter=af,
                persona=persona,
                top_k=top_k,
            )

        answer = result.get("answer", "No answer generated.")
        st.markdown(answer)

        disclaimer = result.get("disclaimer", "")
        if disclaimer:
            st.caption(disclaimer)

        sources = result.get("results", [])
        if sources:
            with st.expander("📚 Sources"):
                for s in sources:
                    st.markdown(
                        f"- **{s.get('act', '?')} §{s.get('section_number', '?')}** "
                        f"— {s.get('title', '')} (score: {s.get('score', 0):.2f})"
                    )

        detected = result.get("detected_acts", [])
        model_id = result.get("model_id", "?")
        if detected:
            st.caption(f"Searched: {', '.join(detected)} | Model: {model_id} | Persona: {result.get('persona', '?')}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
