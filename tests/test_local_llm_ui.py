"""Provider/model switching across the real Streamlit entry points."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_gazette import text_repo
from test_pipeline import FakeEmbedder, document
from test_website import export, html_record

from rag_pdf.config import Settings
from rag_pdf.errors import ProviderError
from rag_pdf.gazette import prepare_gazette
from rag_pdf.models import Answer
from rag_pdf.ollama import OllamaLanguageModel
from rag_pdf.presentation import prepare_website

ROOT = Path(__file__).resolve().parents[1]


class Embedder(FakeEmbedder):
    device_label = "Synthetic test device"


@pytest.fixture
def local_environment(tmp_path, monkeypatch):
    crawl = export(tmp_path / "crawl", [html_record()])
    package = prepare_website(crawl, tmp_path / "package", FakeEmbedder(), data_dir=tmp_path)
    gazette = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", FakeEmbedder())
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(
            lambda cls: Settings(
                groq_api_key="",
                data_dir=tmp_path,
                usek_crawl_dir=crawl,
                usek_prepared_dir=package.path,
                llm_provider="ollama",
            )
        ),
    )
    monkeypatch.setattr(
        "rag_pdf.llm_ui.local_model_names",
        lambda *_args: (
            "gemma3:4b",
            "phi4-mini:3.8b",
            "qwen3:8b",
        ),
    )
    monkeypatch.setattr(
        "rag_pdf.llm_ui.local_model_details", lambda *_args: {"capabilities": ["completion"]}
    )
    monkeypatch.setattr("rag_pdf.document_ui.get_embedder", lambda *_args: Embedder())
    monkeypatch.setattr("rag_pdf.document_ui.parse_document", lambda *_args: document())
    monkeypatch.setattr(
        "rag_pdf.website_ui.get_presentation_runtime",
        lambda *_args: (
            package,
            Embedder(),
            object(),
        ),
    )
    monkeypatch.setattr("rag_pdf.website_ui.get_website_embedder", lambda *_args: Embedder())
    monkeypatch.setattr(
        "rag_pdf.gazette_ui.get_gazette_runtime",
        lambda *_args: (
            gazette,
            Embedder(),
            None,
        ),
    )
    return package, gazette


@pytest.mark.parametrize("mode", ["document", "prepared_usek", "configured_usek", "gazette"])
def test_each_workflow_answers_with_chosen_local_model_without_key(
    tmp_path, monkeypatch, local_environment, mode
):
    from types import SimpleNamespace

    from rag_pdf.service import index_document

    uploaded = [SimpleNamespace(name="program.pdf", getvalue=lambda: b"example")]
    monkeypatch.setattr("streamlit.file_uploader", lambda *_args, **_kwargs: uploaded)
    used, indexed = [], []

    def answer(**kwargs):
        used.append(kwargs["language_model"])
        return Answer("Supported answer. [Source 1]", kwargs["question"])

    def gazette_answer(self, question, *args, **kwargs):
        used.append(self.language_model)
        return Answer("Supported gazette answer. [Source 1]", question)

    def index(*args):
        indexed.append(args[0].filename)
        return index_document(*args)

    monkeypatch.setattr("rag_pdf.document_ui.index_document", index)
    monkeypatch.setattr("rag_pdf.document_ui.answer_question", answer)
    monkeypatch.setattr("rag_pdf.website_ui.answer_question", answer)
    monkeypatch.setattr("rag_pdf.gazette.GazetteChat.answer", gazette_answer)
    entry = {
        "document": "app.py",
        "prepared_usek": "pages/1_USEK_Website.py",
        "configured_usek": "pages/1_USEK_Website.py",
        "gazette": "pages/2_Lebanon_Gazette.py",
    }[mode]
    app = AppTest.from_file(str(ROOT / entry)).run(timeout=30)
    assert not app.exception
    section = "document" if mode == "document" else "gazette" if mode == "gazette" else "usek"
    if mode == "document":
        next(b for b in app.button if b.label == "Process all documents").click().run(timeout=30)
    if mode == "configured_usek":
        app.checkbox(key="usek_configure_sources").set_value(True).run()
        next(b for b in app.button if b.label == "Load crawl snapshot").click().run(timeout=30)
        next(b for b in app.button if b.label == "Build or reuse website index").click().run(
            timeout=30
        )
    assert not app.exception
    app.selectbox(key=f"{section}_ollama_model").set_value("qwen3:8b").run()
    app.selectbox(key=f"{section}_ollama_context").set_value(16384).run()
    assert not app.chat_input[0].disabled
    app.chat_input[0].set_value("What does the source say?").run(timeout=30)
    assert not app.exception
    assert isinstance(used[-1], OllamaLanguageModel) and used[-1].model == "qwen3:8b"
    assert used[-1].context_tokens == 16384
    assert any("Ollama (local)" in c.value for c in app.caption)
    app.selectbox(key=f"{section}_answer_provider").set_value("groq").run()
    assert app.chat_input[0].disabled
    app.selectbox(key=f"{section}_answer_provider").set_value("ollama").run()
    assert app.selectbox(key=f"{section}_ollama_model").value == "qwen3:8b"
    assert app.selectbox(key=f"{section}_ollama_context").value == 16384
    assert not app.chat_input[0].disabled
    if mode == "document":
        assert indexed == ["program.pdf"]


def test_sections_keep_independent_provider_and_model_preferences(local_environment):
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    app.selectbox(key="document_ollama_model").set_value("qwen3:8b").run()
    app.toggle(key="usek_chatbot_enabled").set_value(True).run(timeout=30)
    assert app.selectbox(key="usek_ollama_model").value == "gemma3:4b"
    app.toggle(key="gazette_chatbot_enabled").set_value(True).run(timeout=30)
    app.selectbox(key="gazette_ollama_model").set_value("phi4-mini:3.8b").run()
    app.toggle(key="gazette_chatbot_enabled").set_value(False).run(timeout=30)
    assert app.selectbox(key="document_ollama_model").value == "qwen3:8b"
    app.toggle(key="usek_chatbot_enabled").set_value(True).run(timeout=30)
    assert app.selectbox(key="usek_ollama_model").value == "gemma3:4b"
    app.selectbox(key="usek_answer_provider").set_value("groq").run()
    app.toggle(key="gazette_chatbot_enabled").set_value(True).run(timeout=30)
    assert app.selectbox(key="gazette_ollama_model").value == "phi4-mini:3.8b"
    app.toggle(key="usek_chatbot_enabled").set_value(True).run(timeout=30)
    assert app.selectbox(key="usek_answer_provider").value == "groq"
    assert not app.exception


def test_stopped_ollama_disables_only_local_answers(monkeypatch, local_environment):
    from rag_pdf import llm_ui

    def offline(*_args):
        raise ProviderError("Could not connect to Ollama. Start Ollama.")

    monkeypatch.setattr(llm_ui, "local_model_names", offline)
    app = AppTest.from_file(str(ROOT / "pages/1_USEK_Website.py")).run(timeout=30)
    assert not app.exception
    assert app.chat_input[0].disabled
    assert any("Start Ollama" in w.value for w in app.warning)
    assert any("Ready" in s.value for s in app.success)
    app.selectbox(key="usek_answer_provider").set_value("groq").run()
    assert not app.exception
    assert not app.warning
