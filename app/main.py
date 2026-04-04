"""
Streamlit entry point for Nyaya-Sutra.
Referenced by app.yaml for Databricks App deployment.
"""

import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
from app.state_manager import init_session_state
from app.components.chat_view import render_chat_view
from app.components.scheme_wizard import render_scheme_wizard
from app.components.performance_dashboard import render_performance_dashboard
from agents.orchestrator import handle as orchestrator_handle

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Nyaya-Sutra | Legal & Welfare AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ───────────────────────────────────────────────────────
init_session_state()

# ── Header ──────────────────────────────────────────────────────────────
st.title("⚖️ Nyaya-Sutra: Nyaya-Sahayak Lakehouse")
st.caption(
    "AI-powered Indian legal information & government welfare scheme navigator  •  "
    "Powered by quantized local LLMs on Databricks"
)

# ── Tabs ────────────────────────────────────────────────────────────────
tab_citizen, tab_lawyer, tab_wizard, tab_perf = st.tabs([
    "💬 Chat (Citizen)",
    "⚖️ Chat (Junior Lawyer)",
    "🏛️ Scheme Wizard",
    "📊 Performance",
])

with tab_citizen:
    st.session_state.persona = "citizen"
    render_chat_view(orchestrator_handle)

with tab_lawyer:
    st.session_state.persona = "junior_lawyer"
    render_chat_view(orchestrator_handle)

with tab_wizard:
    render_scheme_wizard(orchestrator_handle)

with tab_perf:
    render_performance_dashboard()

# ── Footer ──────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Nyaya-Sutra** v0.1.0\n\n"
    "Built for Databricks Hackathon\n\n"
    "⚠️ Not legal advice. Consult a qualified advocate."
)
