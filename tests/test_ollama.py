"""Ollama uses the same grounding policy without constructing a Groq client."""

from unittest.mock import Mock

import pytest
import requests

from rag_pdf.errors import ProviderError
from rag_pdf.llm import create_language_model
from rag_pdf.models import DocumentTable, SearchResult
from rag_pdf.ollama import OllamaLanguageModel, installed_models, ollama_request


def reply(content="Eight weeks. [Source 1]", **kwargs):
    return {
        "message": {"content": content},
        "done_reason": "stop",
        "prompt_eval_count": 100,
        "eval_count": 20,
        **kwargs,
    }


def transport(monkeypatch, replies, capabilities=("completion", "tools", "thinking")):
    chat = Mock(side_effect=replies)

    def request(_url, endpoint, *, payload=None, **kwargs):
        if endpoint == "/api/show":
            return {"capabilities": list(capabilities)}
        assert endpoint == "/api/chat"
        # A copy preserves each actual request when a reasoning retry updates options.
        import copy

        return chat(copy.deepcopy(payload))

    monkeypatch.setattr("rag_pdf.ollama.ollama_request", request)
    return chat


def test_local_factory_never_constructs_groq(monkeypatch):
    groq = Mock(side_effect=AssertionError("Cloud client must not be constructed"))
    monkeypatch.setattr("rag_pdf.llm.Groq", groq)
    local = create_language_model("ollama", "gemma3:4b")
    assert isinstance(local, OllamaLanguageModel)
    groq.assert_not_called()
    with pytest.raises(ValueError, match="Groq API key"):
        create_language_model("groq", "openai/gpt-oss-20b")


def test_local_translation_and_answer_use_selected_model_and_gpu(monkeypatch):
    chat = transport(monkeypatch, [reply("كم تدوم فترة التدريب؟"), reply()])
    model = OllamaLanguageModel("qwen3:8b")
    assert len(model.prepare_search("How long is the internship?", ())[1]) == 2
    answer = model.answer(
        "How long is the internship?", [SearchResult("a", "Internship: eight weeks.", 1, 0, 1)]
    )
    assert answer == "Eight weeks. [Source 1]"
    assert all(c.args[0]["model"] == "qwen3:8b" for c in chat.call_args_list)
    assert all(c.args[0]["options"]["num_gpu"] == 99 for c in chat.call_args_list)
    assert chat.call_args.args[0]["think"] is False


def test_native_plot_tool_executes_and_returns_result_by_tool_name(monkeypatch):
    chat = transport(
        monkeypatch,
        [
            reply(
                "",
                message={
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "plot_table",
                                "arguments": {
                                    "source_number": 1,
                                    "x_column": 1,
                                    "y_columns": [2],
                                    "chart_type": "line",
                                    "title": "Revenue by month",
                                },
                            },
                        }
                    ],
                },
            ),
            reply("Revenue increased. [Source 1]"),
        ],
    )
    model = OllamaLanguageModel("qwen3:8b")
    source = SearchResult(
        "a",
        "Monthly revenue",
        1,
        0,
        1,
        table=DocumentTable(
            "t", ("Month", "Revenue"), (("January", "100"), ("February", "125")), "p. 1"
        ),
    )
    assert model.answer("How did revenue change over the months?", [source])
    assert len(model.last_charts) == 1
    assert list(model.last_charts[0]["series"].values()) == [[100, 125]]
    messages = chat.call_args.args[0]["messages"]
    assert messages[-1]["role"] == "tool"
    assert messages[-1]["tool_name"] == "plot_table"
    assert "created" in messages[-1]["content"]
    assert "tool_call_id" not in messages[-1]
    assert isinstance(messages[-2]["tool_calls"][0]["function"]["arguments"], dict)


def test_model_without_tools_can_answer_numeric_question(monkeypatch):
    chat = transport(monkeypatch, [reply("Revenue increased. [Source 1]")], ("completion",))
    model = OllamaLanguageModel("gemma3:4b")
    source = SearchResult(
        "a",
        "Revenue",
        1,
        0,
        1,
        table=DocumentTable("t", ("Month", "Revenue"), (("Jan", "100"), ("Feb", "125")), "p. 1"),
    )
    assert model.answer("How did revenue change over the months?", [source])
    assert "tools" not in chat.call_args.args[0]
    assert "think" not in chat.call_args.args[0]


def test_invalid_local_citations_are_rejected_after_one_repair(monkeypatch):
    chat = transport(monkeypatch, [reply("Eight weeks. [Source 9]")] * 2)
    model = OllamaLanguageModel("gemma3:4b")
    with pytest.raises(ProviderError, match="invalid source"):
        model.answer("How long is it?", [SearchResult("a", "Eight weeks.", 1, 0, 1)])
    assert chat.call_count == 2


def test_reasoning_only_output_has_one_bounded_retry(monkeypatch):
    chat = transport(
        monkeypatch,
        [
            reply("", message={"content": "", "thinking": "Analysis"}, done_reason="length"),
            reply("السؤال المترجم؟"),
        ],
    )
    model = OllamaLanguageModel("deepseek-r1:8b")
    assert model._content(model._request([], max_completion_tokens=256)) == "السؤال المترجم؟"
    assert [c.args[0]["options"]["num_predict"] for c in chat.call_args_list] == [256, 4096]
    assert model.last_usage["total_tokens"] == 240


def test_repeated_reasoning_exhaustion_reports_error_not_reasoning(monkeypatch):
    chat = transport(
        monkeypatch,
        [reply("", message={"content": "", "thinking": "Hidden"}, done_reason="length")] * 2,
    )
    with pytest.raises(ProviderError, match="output limit"):
        OllamaLanguageModel("deepseek-r1:8b")._request([], max_completion_tokens=256)
    assert chat.call_count == 2


def test_specific_cuda_startup_failure_retries_same_model_once(monkeypatch):
    error = ProviderError("Ollama could not start: CUDA error: shared object initialization failed")
    chat = transport(monkeypatch, [error, reply()], ("completion",))
    model = OllamaLanguageModel("gemma3:4b")
    assert model._content(model._request([])) == "Eight weeks. [Source 1]"
    assert chat.call_count == 2
    assert all(c.args[0]["model"] == "gemma3:4b" for c in chat.call_args_list)


def test_repeated_cuda_startup_failure_stops_after_one_retry(monkeypatch):
    error = ProviderError("CUDA error: shared object initialization failed")
    chat = transport(monkeypatch, [error, error], ("completion",))
    with pytest.raises(ProviderError, match="GPU runner could not start"):
        OllamaLanguageModel("gemma3:4b")._request([])
    assert chat.call_count == 2


def test_oversized_evidence_is_not_silently_truncated(monkeypatch):
    chat = transport(monkeypatch, [])
    with pytest.raises(ProviderError, match="context allowance"):
        OllamaLanguageModel("gemma3:4b")._request(
            [{"role": "user", "content": "long evidence " * 5000}]
        )
    chat.assert_not_called()


def test_connection_failure_does_not_use_cloud_or_forward_proxy(monkeypatch):
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    session.request.side_effect = requests.ConnectionError()
    monkeypatch.setattr("rag_pdf.ollama.requests.Session", lambda: session)
    with pytest.raises(ProviderError, match="Start Ollama"):
        installed_models()
    assert session.trust_env is False


def test_model_discovery_handles_empty_installation(monkeypatch):
    monkeypatch.setattr("rag_pdf.ollama.ollama_request", lambda *_args: {"models": []})
    assert installed_models() == ()
    with pytest.raises(ProviderError, match="without credentials"):
        ollama_request("https://name:secret@example.com", "/api/tags")
