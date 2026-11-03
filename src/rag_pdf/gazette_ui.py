"""Ask English/Arabic questions over the frozen 2026 gazette OCR collection."""

from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from rag_pdf.catalog import LLM_MODELS
from rag_pdf.config import Settings
from rag_pdf.embeddings import LocalEmbeddingModel
from rag_pdf.gazette import RERANKER_MODEL, GazetteChat, GazetteIndex, active_gazette
from rag_pdf.llm import GAZETTE_RULES, GroqLanguageModel
from rag_pdf.models import ChatTurn
from rag_pdf.reranking import LocalReranker
from rag_pdf.service import ChatRepository


@st.cache_resource(show_spinner=False, max_entries=1)
def get_gazette_index(path, stamp):
    return GazetteIndex(path)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_gazette_chat(path, stamp, device, api_key, model_name, policy):
    index = get_gazette_index(path, stamp)
    embedder = LocalEmbeddingModel(
        index.manifest["embedding_model"], device, 16, local_files_only=True
    )
    reranker = LocalReranker(
        index.manifest.get("reranker_model", RERANKER_MODEL),
        device=device,
        local_files_only=True,
    )
    language_model = GroqLanguageModel(api_key, model_name)
    language_model.evidence_domain = "gazette"
    language_model.rate_limit_wait_seconds = 120
    return GazetteChat(index, embedder, language_model, reranker)


def safe_source_url(url):
    try:
        parts = urlsplit(url)
        return (
            parts.scheme in {"http", "https"}
            and parts.hostname in {"github.com", "pcm.gov.lb", "www.pcm.gov.lb"}
            and not parts.username
            and not parts.password
            and not any(character.isspace() for character in url)
        )
    except (ValueError, TypeError):
        return False


def render_sources(sources, index):
    if not sources:
        return
    with st.expander("Sources and OCR evidence"):
        by_id = {page["page_id"]: page for page in index.pages.values()}
        for number, source in enumerate(sources, 1):
            st.markdown(f"**[Source {number}] {source['location']}**")
            page = by_id.get(source["document_id"], {})
            for label, url in [
                ("Open saved OCR text", source.get("source_url", "")),
                ("Open official scan", page.get("image_url", "")),
                ("Open official issue index", page.get("official_url", "")),
            ]:
                if safe_source_url(url):
                    st.link_button(label, url)
            st.text(source["text"])


def render_gazette():
    st.title("Lebanon Official Gazette 2026")
    st.caption(
        "Ask in English or Arabic. Answers follow your question's language "
        "and cite the saved pages."
    )
    settings = Settings.from_env()
    active = active_gazette(settings.data_dir)
    if not active or not (Path(active) / "manifest.json").is_file():
        st.info("Prepare the gazette search index once before asking questions.")
        st.code("python scripts/prepare_gazette.py", language="powershell")
        progress = settings.data_dir / "gazette/2026/progress.json"
        if progress.is_file():
            import json

            try:
                status = json.loads(progress.read_text(encoding="utf-8"))
                st.caption(
                    f"Preparation: {status['stage']} · {status.get('done', 0):,} / "
                    f"{status.get('total', 0):,} chunks"
                )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return
    try:
        stamp = (Path(active) / "manifest.json").stat().st_mtime_ns
        index = get_gazette_index(str(active), stamp)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not open the saved gazette index: {exc}")
        return
    coverage = index.manifest["coverage"]
    columns = st.columns(3)
    columns[0].metric("Searchable pages", f"{coverage['page_count']:,}")
    columns[1].metric("Issues and supplements", coverage["issue_count"])
    columns[2].metric("Searchable passages", f"{index.manifest['chunk_count']:,}")
    if not coverage["complete"]:
        missing = ", ".join(map(str, coverage["missing_regular_issues"])) or "none"
        partial = (
            f"Issues with incomplete page coverage: {len(coverage['partial_issues'])}."
            if coverage["discovery_verified"]
            else "Individual issue completeness is unverified."
        )
        st.warning(f"Partial 2026 collection. Regular issues not indexed: {missing}. " + partial)
    st.caption(
        "OCR can misread names, dates, amounts and decree numbers. "
        "Source page numbers are scan order."
    )
    with st.expander("Collection coverage"):
        st.write("Indexed regular issues: " + ", ".join(map(str, coverage["regular_issues"])))
        st.write(f"Supplements: {coverage['supplements']}")
        for item in coverage["partial_issues"]:
            st.write(
                f"Issue {item['issue']}: {item['saved_pages']} saved pages; "
                f"{item.get('discovered_pages', 'unknown')} discovered pages."
            )
        if not coverage["discovery_verified"]:
            st.caption(
                "Only the supplied text snapshot was counted; full website coverage is unverified."
            )
    with st.sidebar:
        issue = st.selectbox(
            "Search issue",
            [None, *coverage["regular_issues"]],
            format_func=lambda value: "All saved issues" if value is None else f"Issue {value}",
            key="gazette_issue",
        )
        top_k = st.slider("Evidence pages", 3, 12, 8, key="gazette_top_k")
        names = list(dict.fromkeys([settings.groq_model, *LLM_MODELS]))
        answer_model = st.selectbox(
            "Gazette answer model",
            names,
            key="gazette_answer_model",
            format_func=lambda name: LLM_MODELS.get(name, name),
        )
        st.caption("Search runs locally. Generating answers uses Groq and requires internet.")
    repository = ChatRepository(settings.data_dir / "gazette_chat")
    key = f"gazette:{Path(active).name}:{issue or 'all'}"
    messages = repository.load(key)
    if st.button("Clear gazette conversation", disabled=not messages):
        repository.save(key, [])
        st.rerun()
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_sources(message.get("sources", []), index)
    if not settings.groq_api_key:
        st.info("Set GROQ_API_KEY in .env to generate answers from the saved gazette text.")
    question = st.chat_input(
        "Ask about the 2026 gazette / اسأل عن الجريدة الرسمية لعام 2026",
        disabled=not settings.groq_api_key,
        key="gazette_question",
    )
    if question:
        history = [ChatTurn(m["role"], m["content"]) for m in messages[-8:]]
        messages.append({"role": "user", "content": question})
        repository.save(key, messages)
        with st.chat_message("user"):
            st.markdown(question)
        try:
            with st.chat_message("assistant"), st.spinner("Searching the saved gazette pages..."):
                chat = get_gazette_chat(
                    str(active),
                    stamp,
                    settings.embedding_device,
                    settings.groq_api_key,
                    answer_model,
                    GAZETTE_RULES,
                )
                answer = chat.answer(question, history, top_k=top_k, issue=issue)
                sources = [asdict(source) for source in answer.sources]
                st.markdown(answer.text)
                render_sources(sources, index)
                messages.append({"role": "assistant", "content": answer.text, "sources": sources})
                repository.save(key, messages)
        except Exception as exc:
            st.error(f"Could not answer the gazette question: {exc}")
