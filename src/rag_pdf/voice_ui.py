"""Shared microphone input and read-aloud controls for the chat pages."""

from __future__ import annotations

from contextlib import suppress
from hashlib import sha256

import streamlit as st

from rag_pdf.config import Settings
from rag_pdf.errors import ProviderError
from rag_pdf.llm import strip_bidi_controls
from rag_pdf.speech import SpeechService


def chat_speech(settings: Settings) -> SpeechService:
    key = settings.groq_api_key
    if not key:
        with suppress(FileNotFoundError, KeyError):
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    return SpeechService(
        key, settings.azure_speech_key, settings.azure_speech_region,
        piper_dir=settings.data_dir / "piper_voices",
    )


def _submit_transcript(draft_key: str, state_key: str) -> None:
    text = strip_bidi_controls(st.session_state.get(draft_key, "")).strip()
    if text:
        st.session_state[f"{state_key}_submitted"] = text
        st.session_state[f"{state_key}_recording_number"] += 1
        st.session_state.pop(draft_key, None)


def render_chat_input(
    label: str, *, key: str, scope: str, ready: bool, speech: SpeechService,
) -> str | None:
    """Return one typed question or one user-confirmed transcript."""
    submitted = st.chat_input(label, disabled=not ready, key=key)
    typed = (strip_bidi_controls(submitted).strip() or None) if submitted else None
    if not ready or not speech.groq_key:
        return typed

    scope_id = sha256(scope.encode()).hexdigest()[:16]
    state_key = f"{key}_voice_{scope_id}"
    draft_key = f"{state_key}_draft"
    number = st.session_state.setdefault(f"{state_key}_recording_number", 0)
    with st.popover("Ask by voice"):
        st.caption("Record up to one minute. Select Transcribe to send the recording to Groq.")
        recording = st.audio_input("Record a question", key=f"{state_key}_audio_{number}")
        if st.button("Transcribe", key=f"{state_key}_transcribe", disabled=recording is None):
            try:
                with st.spinner("Transcribing…"):
                    st.session_state[draft_key] = strip_bidi_controls(
                        speech.transcribe(recording.getvalue())
                    )
            except ProviderError as exc:
                st.error(str(exc))
        if draft_key in st.session_state:
            with st.container(key="voice-transcript"):
                draft = st.text_area("Review and edit your question", key=draft_key)
            st.button(
                "Send question",
                key=f"{state_key}_send",
                on_click=_submit_transcript,
                args=(draft_key, state_key),
                disabled=not draft.strip(),
            )
    spoken = st.session_state.pop(f"{state_key}_submitted", None)
    return typed or spoken


def render_listen(
    answer: str, speech: SpeechService, *, section: str, scope: str, turn: int,
) -> None:
    """Generate audio only on request and retain the most recent clip in this session."""
    provider = speech.playback_provider
    if not provider or not answer.strip():
        return

    fingerprint = sha256(f"{scope}\0{turn}\0{provider}\0{answer}".encode()).hexdigest()
    state_key = f"{section}_voice_playback"
    cached = st.session_state.get(state_key)
    clicked = st.button(
        "Listen",
        key=f"{section}_listen_{fingerprint}",
        help=(
            "Read this answer aloud locally with Piper."
            if provider == "Piper"
            else f"Send this answer to {provider} for read-aloud playback."
        ),
    )
    if clicked and (not cached or cached[0] != fingerprint):
        try:
            with st.spinner("Preparing audio…"):
                audio, mime = speech.synthesize(answer)
            cached = (fingerprint, audio, mime)
            st.session_state[state_key] = cached
        except ProviderError as exc:
            st.error(str(exc))
    if cached and cached[0] == fingerprint:
        st.audio(cached[1], format=cached[2], autoplay=clicked)
