"""Switch between the uploaded-document library and saved USEK sources."""

import streamlit as st

from rag_pdf.chat_text_ui import render_chat_direction
from rag_pdf.document_ui import render_documents
from rag_pdf.gazette_ui import render_gazette
from rag_pdf.website_ui import render_website


def _choose_usek():
    if st.session_state.get("usek_chatbot_enabled"):
        st.session_state["gazette_chatbot_enabled"] = False


def _choose_gazette():
    if st.session_state.get("gazette_chatbot_enabled"):
        st.session_state["usek_chatbot_enabled"] = False


def render_application(*, default_usek=False, default_gazette=False):
    st.set_page_config(page_title="Gazette, USEK and Document RAG", page_icon="📚", layout="wide")
    render_chat_direction()
    usek = st.sidebar.toggle(
        "USEK Chatbot",
        value=default_usek,
        key="usek_chatbot_enabled",
        help="Turn on to search saved USEK sources. Turn off to upload your own documents.",
        on_change=_choose_usek,
    )
    gazette = st.sidebar.toggle(
        "Lebanon Gazette",
        value=default_gazette,
        key="gazette_chatbot_enabled",
        help="Search indexed gazette years, issues and supplements in English or Arabic.",
        on_change=_choose_gazette,
    )
    if gazette:
        render_gazette()
    elif usek:
        render_website()
    else:
        render_documents()
