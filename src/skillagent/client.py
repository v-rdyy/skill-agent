"""Wraps the OpenAI client so that SR-Agents, unchanged, sends and saves what we need.

SR-Agents returns only the answer text. This adds the seed to each request, checks that
thinking mode is really set, and keeps token counts, timing and stop reasons.
"""

import time
from types import SimpleNamespace

from sragents.llm import get_extra_body


class EmptyReply(RuntimeError):
    """The model sent no text. SR-Agents would save this as an answer, with no error."""


def check_served_name(name: str, thinking: bool) -> None:
    """SR-Agents only controls thinking when the last part of the name contains "qwen3"."""
    body = get_extra_body(name, thinking=thinking)
    if (body or {}).get("chat_template_kwargs") != {"enable_thinking": thinking}:
        raise ValueError(
            f"served name {name!r}: SR-Agents would not send a thinking setting for it. "
            'The part after the last "/" must contain "qwen3".'
        )


class RecordingClient:
    """Use one per attempt. Looks like an OpenAI client to SR-Agents."""

    def __init__(self, client, *, seed: int, thinking: bool):
        self._client, self._seed, self._thinking = client, seed, thinking
        self.calls: list[dict] = []
        self.first_messages: list[dict] = []
        self.tool_results: list[str] = []  # the ones the model got to read
        self.last_reply = ""
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        sent = (request.get("extra_body") or {}).get("chat_template_kwargs", {})
        if sent.get("enable_thinking") is not self._thinking:
            raise RuntimeError(f"thinking should be {self._thinking}, request has {sent}")
        if not self.calls:
            self.first_messages = [dict(m) for m in request["messages"]]
        self.tool_results = [m["content"] for m in request["messages"]
                             if m["content"].startswith("TOOL_RESULT: ")]
        start = time.monotonic()
        response = self._client.chat.completions.create(**request, seed=self._seed)
        choice, usage = response.choices[0], response.usage
        if usage is None:
            raise RuntimeError("the server sent no token counts")
        details = getattr(usage, "prompt_tokens_details", None)
        self.calls.append({
            "seconds": round(time.monotonic() - start, 3),
            "prompt_tokens": usage.prompt_tokens,
            "cached_tokens": getattr(details, "cached_tokens", None),
            "output_tokens": usage.completion_tokens,
            "finish_reason": choice.finish_reason,
        })
        if not (choice.message.content or "").strip():
            raise EmptyReply(f"empty reply, finish reason {choice.finish_reason!r}")
        self.last_reply = choice.message.content
        return response
