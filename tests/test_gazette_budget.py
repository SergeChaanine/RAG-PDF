"""Arabic request packing and recovery from provider-specific input limits."""

import copy
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_llm import model_with_client, response

from rag_pdf.errors import ProviderError
from rag_pdf.gazette import GazetteChat
from rag_pdf.llm import _message_tokens
from rag_pdf.models import ChatTurn, SearchResult


def sources(count=8, *, oversized=True):
    excerpt = "الهبة مخصصة للمديرية العامة لأمن الدولة. " * 8
    return tuple(
        SearchResult(
            str(i),
            "نص سابق غير متعلق بالهبة. " * 1000 + excerpt if oversized else excerpt,
            i + 1,
            i,
            1,
            filename="Official Gazette 2026 | Issue 1",
            location=f"Issue 1, scan {i + 1}",
            matched_text=excerpt,
        )
        for i in range(count)
    )


def gazette_model():
    model = model_with_client()
    model.evidence_domain = "gazette"
    model._client.chat.completions.create.return_value = response(
        "The donation benefits State Security. [Source 1]"
    )
    return model


def evidence(call):
    return json.loads(call.kwargs["messages"][1]["content"])["gazette_evidence"]


@pytest.mark.parametrize(
    "question,reply,language",
    [
        ("Who received the donation?", "State Security. [Source 1]", "English"),
        ("من المستفيد من الهبة؟", "المديرية العامة لأمن الدولة. [Source 1]", "Arabic"),
    ],
)
def test_oversized_arabic_pages_keep_matched_clauses_and_original_question(
    question, reply, language
):
    model = gazette_model()
    create = model._client.chat.completions.create
    create.return_value = response(reply)
    assert model.answer(question, sources(), visualization="off") == reply
    call = create.call_args
    payload = json.loads(call.kwargs["messages"][1]["content"])
    assert payload["ORIGINAL USER QUESTION"] == question
    assert payload["REQUIRED RESPONSE LANGUAGE"] == language
    assert _message_tokens(call.kwargs["messages"]) <= model.gazette_input_token_budget
    assert len(evidence(call)) == model.last_source_count >= 2
    for i, entry in enumerate(evidence(call), 1):
        assert entry["source"] == f"[Source {i}]"
        assert entry["text"] == sources()[0].matched_text
        assert "matched_excerpt" not in entry  # Never send the same passage twice.
    assert "plot_table" not in call.kwargs["messages"][0]["content"]
    assert create.call_count == 1


def test_413_retries_smaller_evidence_without_waiting_or_altering_question(monkeypatch):
    model = gazette_model()
    create = model._client.chat.completions.create
    error = RuntimeError("Request too large on input tokens per minute: Limit 3000, Requested 6000")
    error.status_code = 413
    create.side_effect = [error, response("State Security. [Source 1]")]
    sleep = Mock(side_effect=AssertionError("An oversized input cannot be fixed by waiting"))
    monkeypatch.setattr("rag_pdf.llm.time.sleep", sleep)
    model.answer("Who received the donation?", sources(oversized=False), visualization="off")
    first, second = create.call_args_list
    assert len(evidence(second)) < len(evidence(first))
    assert evidence(second)[0]["source"] == "[Source 1]"
    assert _message_tokens(second.kwargs["messages"]) < _message_tokens(first.kwargs["messages"])
    assert "Who received the donation?" in second.kwargs["messages"][1]["content"]
    assert model.gazette_input_token_budget < 5000
    sleep.assert_not_called()


def test_citations_to_dropped_sources_are_rejected():
    model = gazette_model()
    model.gazette_input_token_budget = 2000
    model._client.chat.completions.create.return_value = response("State Security. [Source 8]")
    with pytest.raises(ProviderError, match="invalid source"):
        model.answer("Who received the donation?", sources(oversized=False), visualization="off")
    assert model.last_source_count < 8


def test_gazette_chat_displays_only_the_sources_sent_to_the_model():
    model = gazette_model()
    model.gazette_input_token_budget = 1400
    model.prepare_search = lambda question, *_: (question, (question,))
    index = Mock()
    index.search.return_value = sources(oversized=False)
    chat = GazetteChat(index, Mock(), model)
    answer = chat.answer("Who received the donation?")
    assert len(answer.sources) == model.last_source_count < 8
    assert len(answer.sources) == len(evidence(model._client.chat.completions.create.call_args))


def test_follow_up_history_is_bounded_and_latest_question_is_preserved():
    model = gazette_model()
    model.gazette_input_token_budget = 1600
    create = model._client.chat.completions.create
    create.return_value = response(
        json.dumps({"question": "What was the donation?", "translation": "ما الهبة؟"})
    )
    history = [ChatTurn("assistant", "نص قديم طويل " * 1200), ChatTurn("user", "decree 2173")]
    original = copy.deepcopy(history)
    model.prepare_search("What was it?", history)
    payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
    assert payload["question"] == "What was it?"
    assert payload["history"] == [["user", "decree 2173"]]
    assert history == original
    assert _message_tokens(create.call_args.kwargs["messages"]) <= 1600


def test_cannot_fit_minimum_evidence_fails_before_sending_an_oversized_request():
    model = gazette_model()
    model.gazette_input_token_budget = 50
    with pytest.raises(ProviderError, match="minimum evidence"):
        model.answer("Who received the donation?", sources(), visualization="off")
    model._client.chat.completions.create.assert_not_called()


def test_unrelated_413_is_not_retried():
    model = model_with_client()
    error = RuntimeError("Request too large: Limit 3000, Requested 6000")
    error.status_code = 413
    model._client.chat.completions.create.side_effect = error
    with pytest.raises(ProviderError):
        model._request([])
    assert model._client.chat.completions.create.call_count == 1


def test_best_page_keeps_surrounding_clauses_before_lower_ranked_evidence():
    model = gazette_model()
    selected = list(sources())
    clause = "الغاية من السلفة دفع المساعدة الاجتماعية للعاملين."
    page = "المادة الأولى: أعطيت المؤسسة سلفة خزينة.\n" * 30 + clause
    selected[0] = replace(selected[0], text=page, matched_text="عنوان المرسوم فقط")
    model.answer("What was the purpose?", selected, visualization="off")
    sent = evidence(model._client.chat.completions.create.call_args)
    assert sent[0]["text"] == page and clause in sent[0]["text"]
    messages = model._client.chat.completions.create.call_args.kwargs["messages"]
    assert _message_tokens(messages) <= 5000
