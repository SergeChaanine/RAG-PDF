"""Ask English/Arabic questions over the frozen gazette OCR collection and its years."""

from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from rag_pdf.chat_text_ui import render_chat_markdown
from rag_pdf.config import Settings
from rag_pdf.gazette import (
    RERANKER_MODEL,
    GazetteChat,
    GazetteIndex,
    active_gazette,
    coverage_by_year,
)
from rag_pdf.gazette_scans import saved_scan
from rag_pdf.inference_runtime import shared_embedder, shared_reranker
from rag_pdf.llm import GAZETTE_RULES, create_language_model
from rag_pdf.llm_ui import render_answer_model, render_answer_selector
from rag_pdf.models import ChatTurn
from rag_pdf.service import ChatRepository
from rag_pdf.voice_ui import chat_speech, render_chat_input, render_listen


@st.cache_resource(show_spinner=False, max_entries=1)
def get_gazette_index(path, stamp):
    return GazetteIndex(path)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_gazette_runtime(path, stamp, device):
    index = get_gazette_index(path, stamp)
    embedder = shared_embedder(index.manifest["embedding_model"], device, 16, local_files_only=True)
    reranker = shared_reranker(
        index.manifest.get("reranker_model", RERANKER_MODEL),
        device=device,
    )
    return index, embedder, reranker


@st.cache_resource(show_spinner=False, max_entries=1)
def get_gazette_chat(
    path,
    stamp,
    device,
    api_key,
    model_name,
    policy,
    provider="groq",
    base_url="http://127.0.0.1:11434",
    context_tokens=12288,
):
    index, embedder, reranker = get_gazette_runtime(path, stamp, device)
    language_model = create_language_model(provider, model_name, api_key, base_url, context_tokens)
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


def render_sources(sources, index, *, turn):
    if not sources:
        return
    with st.expander("Sources and OCR evidence"):
        by_id = {page["page_id"]: page for page in index.pages.values()}
        for number, source in enumerate(sources, 1):
            st.markdown(f"**[Source {number}] {source['location']}**")
            page = by_id.get(source["document_id"], {})
            scan = saved_scan(page)
            historical = page.get("year") in {2024, 2025} and page.get("source_kind") == "local_ocr"
            if scan and st.toggle(
                "View saved scan", key=f"gazette_scan_{turn}_{number}_{source['document_id']}"
            ):
                try:
                    st.image(scan.read_bytes(), caption=source["location"])
                except OSError:
                    st.caption("The saved scan could not be opened.")
            seen_urls = set()
            for label, url in [
                (
                    "Open source scan"
                    if page.get("source_kind") == "local_ocr"
                    else "Open saved OCR text",
                    source.get("source_url", ""),
                ),
                ("Open official scan", page.get("image_url", "")),
                ("Open official issue index", page.get("official_url", "")),
            ]:
                if not safe_source_url(url) or url in seen_urls:
                    continue
                parts = urlsplit(url)
                if historical and parts.hostname in {"pcm.gov.lb", "www.pcm.gov.lb"}:
                    path = parts.path.lower()
                    if path in {"", "/"} or path.startswith(("/archive/", "/arabic/")):
                        continue
                st.link_button(label, url)
                seen_urls.add(url)
            if historical and scan is None and not seen_urls:
                st.caption("Original scan unavailable for this page. Saved OCR evidence follows.")
            st.text(source["text"])


def render_gazette():
    st.title("Lebanon Official Gazette")
    st.caption(
        "Ask in English or Arabic. Answers follow your question's language "
        "and cite the saved pages."
    )
    settings = Settings.from_env()
    active = active_gazette(settings.data_dir)
    if not active or not (Path(active) / "manifest.json").is_file():
        st.info("Prepare the gazette search index once before asking questions.")
        st.code("python scripts/prepare_gazette.py", language="powershell")
        progress = settings.data_dir / "gazette/library/progress.json"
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
    by_year = coverage_by_year(coverage)
    columns = st.columns(3)
    columns[0].metric("Searchable pages", f"{coverage['page_count']:,}")
    columns[1].metric("Issues and supplements", coverage["issue_count"])
    columns[2].metric("Searchable passages", f"{index.manifest['chunk_count']:,}")
    if not coverage["complete"]:
        st.warning("Partial gazette collection. Check coverage for each publication year below.")
    st.caption(
        "OCR can misread names, dates, amounts and decree numbers. "
        "Source page numbers are scan order."
    )
    with st.expander("Collection coverage"):
        for published_year, details in sorted(by_year.items()):
            st.write(
                f"**{published_year}:** {details['page_count']:,} pages; "
                f"{details['issue_count']} issues and supplements."
            )
            st.write("Indexed regular issues: " + ", ".join(map(str, details["regular_issues"])))
            missing = ", ".join(map(str, details["missing_regular_issues"])) or "none"
            st.write(
                f"Regular issues not indexed: {missing}. Supplements: {details['supplements']}."
            )
            for item in details["partial_issues"]:
                st.write(
                    f"{published_year}, issue {item['issue']}"
                    + (f" supplement {item['supplement']}" if item.get("supplement") else "")
                    + f": {item['saved_pages']} saved pages; "
                    f"{item.get('discovered_pages', 'unknown')} discovered pages."
                )
            if details.get("unindexed_issues"):
                st.caption(
                    f"{len(details['unindexed_issues'])} catalogued entries have no OCR text."
                )
            if not details["discovery_verified"]:
                st.caption(f"{published_year}: full website/issue completeness is unverified.")
    with st.sidebar:
        year = st.selectbox(
            "Publication year",
            [None, *sorted(map(int, by_year))],
            format_func=lambda value: "All indexed years" if value is None else str(value),
            key="gazette_year",
        )
        regular_issues = (
            coverage["regular_issues"] if year is None else by_year[str(year)]["regular_issues"]
        )
        issue = st.selectbox(
            "Search issue",
            [None, *regular_issues],
            format_func=lambda value: "All saved issues" if value is None else f"Issue {value}",
            key=f"gazette_issue_{year or 'all'}",
        )
        top_k = st.slider("Evidence pages", 3, 12, 8, key="gazette_top_k")
        selection = render_answer_selector(settings, "gazette")
    speech = chat_speech(settings)
    repository = ChatRepository(settings.data_dir / "gazette_chat")
    key = f"gazette:{Path(active).name}:{year or 'all'}:{issue or 'all'}"
    messages = repository.load(key)
    if st.button("Clear gazette conversation", disabled=not messages):
        repository.save(key, [])
        st.rerun()
    for turn, message in enumerate(messages):
        with st.chat_message(message["role"]):
            render_chat_markdown(message["content"], turn, role=message["role"])
            render_sources(message.get("sources", []), index, turn=turn)
            render_answer_model(message)
            if message["role"] == "assistant":
                render_listen(message["content"], speech, section="gazette", scope=key, turn=turn)
    new_turn = st.container()
    question = render_chat_input(
        "Ask about the gazette; specify the year / اسأل عن الجريدة الرسمية وحدد السنة",
        key="gazette_question",
        scope=key,
        ready=selection.ready,
        speech=speech,
    )
    if question:
        history = [ChatTurn(m["role"], m["content"]) for m in messages[-8:]]
        messages.append({"role": "user", "content": question})
        repository.save(key, messages)
        with new_turn, st.chat_message("user"):
            render_chat_markdown(question, len(messages) - 1, role="user")
        try:
            with (
                new_turn,
                st.chat_message("assistant"),
                st.spinner("Searching the saved gazette pages..."),
            ):
                chat = get_gazette_chat(
                    str(active),
                    stamp,
                    settings.embedding_device,
                    selection.api_key,
                    selection.model,
                    GAZETTE_RULES,
                    selection.provider,
                    selection.base_url,
                    selection.context_tokens,
                )
                answer = chat.answer(question, history, top_k=top_k, issue=issue, year=year)
                sources = [asdict(source) for source in answer.sources]
                render_chat_markdown(answer.text, len(messages))
                render_sources(sources, index, turn=len(messages))
                st.caption(f"Answered with {selection.label}")
                render_listen(answer.text, speech, section="gazette", scope=key, turn=len(messages))
                messages.append(
                    {
                        "role": "assistant",
                        "content": answer.text,
                        "sources": sources,
                        "provider": selection.provider,
                        "model": selection.model,
                    }
                )
                repository.save(key, messages)
        except Exception as exc:
            with new_turn:
                st.error(f"Could not answer the gazette question: {exc}")
