"""Independent, persistent answer-provider selections for the three chat sections."""

from contextlib import suppress
from dataclasses import dataclass, field

import streamlit as st

from rag_pdf.catalog import LLM_MODELS
from rag_pdf.errors import ProviderError
from rag_pdf.ollama import DEFAULT_URL, installed_models, model_details

PROVIDERS = {"groq": "Groq (cloud)", "ollama": "Ollama (local)"}


@dataclass(frozen=True)
class AnswerSelection:
    provider: str
    model: str | None
    api_key: str = field(default="", repr=False)
    base_url: str = DEFAULT_URL
    context_tokens: int = 12288

    @property
    def ready(self):
        return bool(self.model and (self.provider == "ollama" or self.api_key))

    @property
    def label(self):
        return f"{PROVIDERS[self.provider]} · {self.model}"


@st.cache_data(show_spinner=False, ttl=30, max_entries=4)
def local_model_names(base_url):
    return installed_models(base_url)


@st.cache_data(show_spinner=False, ttl=60, max_entries=32)
def local_model_details(model, base_url):
    return model_details(model, base_url)


def render_answer_selector(settings, section, *, api_key=None, show_tools=False):
    """Call inside the sidebar. Preferences survive Streamlit's hidden-widget cleanup."""
    preferences_key = f"{section}_llm_options"
    saved = st.session_state.get(preferences_key, {})
    if not saved and section == "document":
        previous = st.session_state.get("document_options", {}).get("answer_model")
        if previous:
            saved = {"groq_model": previous}
    default = saved.get("provider", settings.llm_provider)
    provider = st.selectbox(
        "Answer provider",
        list(PROVIDERS),
        index=list(PROVIDERS).index(default) if default in PROVIDERS else 0,
        format_func=PROVIDERS.get,
        key=f"{section}_answer_provider",
    )
    key = settings.groq_api_key if api_key is None else api_key
    context_tokens = saved.get("ollama_context_tokens", settings.ollama_context_tokens)
    if provider == "groq":
        if not key:
            with suppress(FileNotFoundError, KeyError):
                key = str(st.secrets.get("GROQ_API_KEY", ""))
        names = list(dict.fromkeys([*LLM_MODELS, settings.groq_model]))
        preferred = saved.get("groq_model", settings.groq_model)
        model = st.selectbox(
            "Answer model",
            names,
            index=names.index(preferred) if preferred in names else 0,
            key=f"{section}_groq_model",
            format_func=lambda name: LLM_MODELS.get(name, name),
        )
        st.caption("Answers use Groq and require internet.")
        if not key:
            st.info("Set GROQ_API_KEY in .env, or choose Ollama (local) to use an installed model.")
    else:
        if st.button("Refresh local models", key=f"{section}_refresh_models"):
            local_model_names.clear()
            local_model_details.clear()
        try:
            names = list(local_model_names(settings.ollama_base_url))
        except ProviderError as exc:
            names = []
            st.warning(str(exc))
        preferred = saved.get("ollama_model", settings.ollama_model)
        model = st.selectbox(
            "Answer model",
            names,
            index=names.index(preferred) if preferred in names else 0,
            key=f"{section}_ollama_model",
            disabled=not names,
            placeholder="No local models available",
        )
        context_options = sorted({8192, 12288, 16384, 32768, context_tokens})
        context_tokens = st.selectbox(
            "Local context size",
            context_options,
            index=context_options.index(context_tokens),
            key=f"{section}_ollama_context",
            format_func=lambda value: f"{value:,} tokens",
            help="The question, evidence and generated answer share this allowance. "
            "Larger settings fit more evidence and use more GPU memory.",
        )
        st.caption("Answers run through Ollama on this computer. No Groq key is needed.")
        if not names:
            st.info("Start Ollama with an installed chat model, then refresh the model list.")
        elif show_tools:
            try:
                capabilities = local_model_details(model, settings.ollama_base_url).get(
                    "capabilities", []
                )
                if "tools" not in capabilities:
                    st.caption(
                        "This model can answer with tables. Calculator and chart tools need "
                        "a model with tool support, such as Qwen3."
                    )
            except ProviderError as exc:
                st.warning(str(exc))
    saved = {**saved, "provider": provider}
    if model:
        saved[f"{provider}_model"] = model
    saved["ollama_context_tokens"] = context_tokens
    st.session_state[preferences_key] = saved
    selection = AnswerSelection(
        provider,
        model,
        key if provider == "groq" else "",
        settings.ollama_base_url,
        context_tokens,
    )
    if selection.ready:
        st.caption(f"Selected: {selection.label}")
    return selection


def render_answer_model(message):
    if message.get("role") == "assistant" and message.get("model"):
        st.caption(
            f"{PROVIDERS.get(message.get('provider', 'groq'), 'Answer model')} · {message['model']}"
        )
