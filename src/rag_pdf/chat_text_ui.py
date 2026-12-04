"""Render bilingual chat text while preserving the app's Markdown and widgets."""

from __future__ import annotations

import json
import re
from inspect import signature

import streamlit as st

from rag_pdf.llm import _answer_language, _question_language, strip_bidi_controls

_CHAT_EDITOR_KEYS = (
    "document_question", "gazette_question", "prepared_question", "website_question",
    "voice-transcript",
)
_CHAT_EDITORS = ", ".join(f".st-key-{key} textarea" for key in _CHAT_EDITOR_KEYS)
_RTL_BLOCK = '[class*="st-key-rtl-chat-message-"]'
_SOURCE = re.compile(r"\[Source \d+\](?!\()")
_CHAT_STYLE = f"""
<style>
{_CHAT_EDITORS} {{
  unicode-bidi: plaintext;
  text-align: start;
}}
{_RTL_BLOCK} {{
  direction: rtl;
  unicode-bidi: isolate;
  text-align: start;
}}
{_RTL_BLOCK} :is(pre, code) {{
  direction: ltr;
  unicode-bidi: isolate;
  text-align: start;
}}
</style>
"""
# Only trusted code and fixed widget selectors reach this script.
_CHAT_SCRIPT = f"""
<script>
(() => {{
  const selector = {json.dumps(_CHAT_EDITORS)};
  const setDirection = (element) => element.setAttribute("dir", "auto");
  document.querySelectorAll(selector).forEach(setDirection);
  if (window.ragPdfAutoChatDirection) return;
  const update = (event) => {{
    if (event.target instanceof Element && event.target.matches(selector)) {{
      setDirection(event.target);
    }}
  }};
  document.addEventListener("focusin", update);
  document.addEventListener("input", update);
  window.ragPdfAutoChatDirection = true;
}})();
</script>
"""
_HTML_ACCEPTS_JAVASCRIPT = "unsafe_allow_javascript" in signature(st.html).parameters


def render_chat_direction() -> None:
    if _HTML_ACCEPTS_JAVASCRIPT:
        st.html(_CHAT_STYLE + _CHAT_SCRIPT, unsafe_allow_javascript=True)
    else:
        st.html(_CHAT_STYLE)


def render_chat_markdown(text: str, turn: int, *, role: str = "assistant") -> None:
    """Keep citations and code readable in the message's direction."""
    text = strip_bidi_controls(text)
    language = _question_language(text) if role == "user" else _answer_language(text)
    if language != "Arabic":
        st.markdown(text)
        return

    # Isolate Latin citation labels so punctuation remains with the Arabic sentence.
    display = _SOURCE.sub(lambda match: "\u2066" + match[0] + "\u2069", text)
    with st.container(key=f"rtl-chat-message-{turn}"):
        st.markdown(display)
