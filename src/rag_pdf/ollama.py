"""Native local Ollama transport using the shared evidence and tool policy."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

import requests

from rag_pdf.calculations import CALCULATE_TOOL, PLOT_TABLE_TOOL
from rag_pdf.errors import ProviderError
from rag_pdf.llm import GroundedLanguageModel, _estimated_tokens, _message_tokens

DEFAULT_URL = "http://127.0.0.1:11434"


def ollama_request(base_url, endpoint, *, payload=None, timeout=10):
    parts = urlsplit(base_url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ProviderError("OLLAMA_BASE_URL must be an HTTP(S) server URL without credentials.")
    try:
        # Do not forward local prompts through HTTP_PROXY/HTTPS_PROXY.
        with requests.Session() as session:
            session.trust_env = False
            response = session.request(
                "GET" if payload is None else "POST",
                base_url.rstrip("/") + endpoint,
                json=payload,
                timeout=(3, timeout),
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                "Ollama returned an invalid response. Check OLLAMA_BASE_URL."
            ) from exc
        if not response.ok or not isinstance(data, dict) or data.get("error"):
            detail = (
                data.get("error", f"HTTP {response.status_code}")
                if isinstance(data, dict)
                else "Invalid JSON"
            )
            raise ProviderError(f"Ollama could not complete the request: {detail}")
        return data
    except requests.Timeout as exc:
        raise ProviderError(
            "Ollama timed out. Try a smaller local model or a shorter question."
        ) from exc
    except requests.ConnectionError as exc:
        raise ProviderError(
            "Could not connect to Ollama. Start Ollama, then select Refresh local models."
        ) from exc
    except requests.RequestException as exc:
        raise ProviderError("Could not contact the configured Ollama server.") from exc


def installed_models(base_url=DEFAULT_URL):
    data = ollama_request(base_url, "/api/tags")
    models = data.get("models")
    if not isinstance(models, list):
        raise ProviderError("Ollama did not return an installed model list.")
    return tuple(sorted({m["name"] for m in models if isinstance(m, dict) and m.get("name")}))


def model_details(model, base_url=DEFAULT_URL):
    return ollama_request(base_url, "/api/show", payload={"model": model})


def _release_unused_cuda_workspace():
    # Embedding/reranking tensors remain intact. Return only unused allocator
    # workspace to the driver before Ollama allocates its model and KV cache.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class _Message:
    content: str
    tool_calls: list

    def model_dump(self, *, exclude_none=True):
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ],
        }


def _native_messages(messages):
    """Translate tool IDs/JSON strings into Ollama's tool-name/object contract."""
    converted, names = [], {}
    for message in messages:
        item = {"role": message["role"], "content": message.get("content") or ""}
        if message.get("tool_calls"):
            item["tool_calls"] = []
            for call in message["tool_calls"]:
                function = call["function"]
                names[call["id"]] = function["name"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                item["tool_calls"].append(
                    {
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": arguments,
                        },
                    }
                )
        if item["role"] == "tool":
            item["tool_name"] = names[message["tool_call_id"]]
        converted.append(item)
    return converted


class OllamaLanguageModel(GroundedLanguageModel):
    def __init__(self, model, base_url=DEFAULT_URL, context_tokens=12288):
        super().__init__(model)
        if not model:
            raise ValueError("Choose an installed Ollama model.")
        if context_tokens < 4096:
            raise ValueError("Ollama context must be at least 4096 tokens.")
        self.base_url, self.context_tokens = base_url, context_tokens
        self._capabilities = None
        self.gazette_input_token_budget = min(5000, context_tokens - 2560)

    def available_models(self):
        return set(installed_models(self.base_url))

    def _request(self, messages, tools=False, tool_choice="auto", *, max_completion_tokens=2048):
        if self._capabilities is None:
            details = model_details(self.model, self.base_url)
            self._capabilities = set(details.get("capabilities", []))
            if "completion" not in self._capabilities:
                raise ProviderError("The selected Ollama model does not support text answers.")
        if getattr(self, "evidence_domain", "") == "gazette":
            messages = self._fit_gazette_messages(messages)
        tool_list = [CALCULATE_TOOL, PLOT_TABLE_TOOL] if tools is True else tools
        if "tools" not in self._capabilities:
            tool_list = []
        try:
            native = _native_messages(messages)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(
                "The local model returned an invalid tool call. Please retry."
            ) from exc
        if tool_list and tool_choice == "required":
            native = [
                *native,
                {
                    "role": "system",
                    "content": "Use one of the offered tools before writing the final answer, "
                    "when its required inputs are supported by the supplied table.",
                },
            ]
        estimated = _message_tokens(native)
        if tool_list:
            estimated += _estimated_tokens(json.dumps(tool_list))
        if estimated + max_completion_tokens + 128 > self.context_tokens:
            raise ProviderError(
                f"The evidence exceeds this local model's {self.context_tokens:,}-token context "
                "allowance. Increase Local context size in the sidebar, or reduce "
                "Top K/evidence pages."
            )
        payload = {
            "model": self.model,
            "messages": native,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "num_ctx": self.context_tokens,
                "num_predict": max_completion_tokens,
                "temperature": 0,
                "seed": 42,
                "num_gpu": 99,
                "num_batch": 128,
            },
        }
        if "thinking" in self._capabilities:
            payload["think"] = False
        if tool_list:
            payload["tools"] = tool_list
        if any(
            "Return only JSON:" in m.get("content", "") for m in native if m["role"] == "system"
        ):
            payload["format"] = "json"
        for attempt in range(2):
            _release_unused_cuda_workspace()
            for startup_attempt in range(2):
                try:
                    data = ollama_request(self.base_url, "/api/chat", payload=payload, timeout=240)
                    break
                except ProviderError as exc:
                    # Windows CUDA can fail while the runner warms up. Retry
                    # this specific pre-generation failure once with the same
                    # model/settings; never switch provider or fall back to CPU.
                    if "shared object initialization failed" not in str(exc).lower():
                        raise
                    if startup_attempt:
                        raise ProviderError(
                            "Ollama's GPU runner could not start this model. "
                            "Try another installed model or restart Ollama."
                        ) from exc
                    _release_unused_cuda_workspace()
            prompt, generated = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
            for key, count in {
                "prompt_tokens": prompt,
                "completion_tokens": generated,
                "total_tokens": prompt + generated,
            }.items():
                self.last_usage[key] = self.last_usage.get(key, 0) + count
            message = data.get("message", {})
            content = message.get("content") or ""
            content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.S)
            # Native reasoning is never presented as an answer. One bounded retry
            # accommodates thinking models that ignore think=false on short tasks.
            larger = max(4096, max_completion_tokens * 2)
            if (
                attempt == 0
                and not content.strip()
                and message.get("thinking")
                and data.get("done_reason") == "length"
                and estimated + larger + 128 <= self.context_tokens
            ):
                payload["options"]["num_predict"] = larger
                continue
            if data.get("done_reason") == "length":
                raise ProviderError(
                    "The local model reached its output limit before finishing a final answer. "
                    "Try another installed model or a shorter question."
                )
            calls = []
            try:
                for call in message.get("tool_calls") or []:
                    function = call["function"]
                    arguments = function["arguments"]
                    calls.append(
                        SimpleNamespace(
                            id=uuid4().hex,
                            function=SimpleNamespace(
                                name=function["name"],
                                arguments=arguments
                                if isinstance(arguments, str)
                                else json.dumps(arguments, ensure_ascii=False),
                            ),
                        )
                    )
            except (KeyError, TypeError) as exc:
                raise ProviderError("Ollama returned an invalid tool call. Please retry.") from exc
            return SimpleNamespace(
                choices=[SimpleNamespace(message=_Message(content, calls))],
                usage=None,
            )
