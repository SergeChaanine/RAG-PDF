"""Gazette policy must not inherit USEK rules or the language of Arabic OCR."""

import pytest
from test_llm import model_with_client, response

from rag_pdf.gazette import GAZETTE_NOT_FOUND, GAZETTE_NOT_FOUND_AR
from rag_pdf.llm import GAZETTE_RULES
from rag_pdf.models import SearchResult


@pytest.mark.parametrize(
    "question,wrong,correct,language",
    [
        (
            "Which ministry issued the decree?",
            "وزارة المالية. [Source 1]",
            "The Ministry of Finance issued it. [Source 1]",
            "English",
        ),
        (
            "ما الوزارة التي أصدرت المرسوم؟",
            "The Ministry of Finance issued it. [Source 1]",
            "أصدرت وزارة المالية المرسوم. [Source 1]",
            "Arabic",
        ),
    ],
)
def test_gazette_uses_original_language_and_repairs_wrong_language(
    question,
    wrong,
    correct,
    language,
):
    model = model_with_client()
    model.evidence_domain = "gazette"
    source = SearchResult(
        "x",
        "وزارة المالية، مرسوم رقم 2386.",
        1,
        0,
        1,
        filename="Official Gazette 2026, issue 4 supplement 1",
        source_url="https://github.com/SergeChaanine/lebanese-official-gazette-2026",
    )
    create = model._client.chat.completions.create
    create.side_effect = [response(wrong), response(correct)]
    assert (
        model.answer("ما الوزارة؟", [source], original_question=question, visualization="off")
        == correct
    )
    prompt = create.call_args_list[0].kwargs["messages"][0]["content"]
    assert f"Required response language: {language}" in prompt
    assert GAZETTE_RULES in prompt
    assert "experimental assistant for USEK" not in prompt
    assert create.call_count == 2


@pytest.mark.parametrize(
    "question,expected",
    [
        ("What does the decree say?", GAZETTE_NOT_FOUND),
        ("ما مضمون المرسوم؟", GAZETTE_NOT_FOUND_AR),
    ],
)
def test_gazette_missing_evidence_never_mentions_usek_or_uploaded_documents(question, expected):
    model = model_with_client()
    model.evidence_domain = "gazette"
    assert model.answer(question, []) == expected
    model._client.chat.completions.create.assert_not_called()


def test_language_repair_retains_supported_draft_and_evidence():
    model = model_with_client()
    model.evidence_domain = "gazette"
    draft = "الجهة المستفيدة هي المديرية العامة لرئاسة الجمهورية. [Source 1]"
    final = "The beneficiary is the General Directorate of the Presidency. [Source 1]"
    create = model._client.chat.completions.create
    create.side_effect = [response(draft), response(final)]
    source = SearchResult("p", "رئاسة الجمهورية، المديرية العامة لرئاسة الجمهورية.", 1, 0, 1)
    assert model.answer("Who is the beneficiary?", [source], visualization="off") == final
    messages = create.call_args.kwargs["messages"]
    assert any(message["role"] == "assistant" and message["content"] == draft
               for message in messages)
    assert "رئاسة الجمهورية" in messages[1]["content"]
