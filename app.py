"""Start the file-upload RAG app with an optional USEK chatbot."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st
from dotenv import load_dotenv

from rag_pdf.app_ui import render_application

load_dotenv(ROOT / ".env")
st.navigation(
    [
        st.Page(render_application, title="Custom RAG", default=True),
        st.Page("pages/1_USEK_Website.py", title="USEK Website"),
        st.Page("pages/2_Lebanon_Gazette.py", title="Lebanon Gazette"),
    ]
).run()
