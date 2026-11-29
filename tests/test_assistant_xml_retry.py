"""A local model's malformed tool-call XML is asked again once at temperature 0 (#1351)."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from assistant_helpers import _chunks, _Resp
from cutpoint.assistant import providers, toolcalls
from cutpoint.assistant.providers import OllamaProvider, ProviderError, ToolCall

HI = [{"role": "user", "content": "hi"}]
BAD = "expected element type <function> but have <parameter>"
CALLS = [{"function": {"name": "get_moment", "arguments": '{"id": "m2"}'}}]


def wire(monkeypatch, answers: list[_Resp]) -> list[dict[str, Any]]:
    """Each post answers with the next response; returns the payloads sent."""
    sent: list[dict[str, Any]] = []

    def post(url, json, timeout, **kw):
        sent.append(json)
        return answers[len(sent) - 1]

    monkeypatch.setattr(providers.requests, "post", post)
    return sent


def provider() -> OllamaProvider:
    p = OllamaProvider("http://h:1", "qwen3.5:9b", 8192)
    p._model = "qwen3.5:9b"
    return p


def status_500(why: str = BAD) -> _Resp:
    return _Resp({"error": why}, 500)


def stream_error(why: str = BAD) -> _Resp:
    return _Resp(lines=[{"error": why}])


def good() -> _Resp:
    return _Resp(lines=_chunks(calls=CALLS))


@pytest.mark.parametrize("bad", [status_500, stream_error], ids=["http-500", "stream-chunk"])
def test_a_tool_call_parse_error_is_asked_again_at_temperature_0(monkeypatch, caplog, bad) -> None:
    sent = wire(monkeypatch, [bad(), good()])
    with caplog.at_level(logging.INFO, logger=providers.logger.name):
        reply = provider().chat(HI, tools=toolcalls.TOOLS)
    assert reply.tool_calls == [ToolCall("get_moment", {"id": "m2"})]
    assert len(sent) == 2
    assert sent[0]["options"]["temperature"] != 0 and "presence_penalty" in sent[0]["options"]
    assert sent[1]["options"]["temperature"] == 0
    assert "presence_penalty" not in sent[1]["options"]
    assert sent[1]["options"]["num_ctx"] == sent[0]["options"]["num_ctx"] == 8192
    assert sum("asking again" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("bad", [status_500, stream_error], ids=["http-500", "stream-chunk"])
@pytest.mark.parametrize(
    "why",
    [BAD, "XML syntax error on line 11: element <function> closed by </parameter>"],
)
def test_two_parse_errors_fail_with_a_clear_message_without_the_raw_text(
    monkeypatch, bad, why
) -> None:
    sent = wire(monkeypatch, [bad(why), bad(why)])
    with pytest.raises(ProviderError) as info:
        provider().chat(HI, tools=toolcalls.TOOLS)
    assert len(sent) == 2
    text = str(info.value)
    assert text == (
        "The local model wrote a tool call Ollama could not read (twice). Try again, "
        "or pick another model in the Models tab."
    )
    assert "<function>" not in text and "XML" not in text


def test_a_second_error_of_another_kind_is_not_hidden(monkeypatch) -> None:
    wire(monkeypatch, [status_500(), status_500("model runner has unexpectedly stopped")])
    with pytest.raises(ProviderError, match="unexpectedly stopped"):
        provider().chat(HI, tools=toolcalls.TOOLS)


def test_other_errors_are_not_asked_again(monkeypatch) -> None:
    sent = wire(monkeypatch, [status_500("model runner has unexpectedly stopped"), good()])
    with pytest.raises(ProviderError, match="unexpectedly stopped"):
        provider().chat(HI, tools=toolcalls.TOOLS)
    assert len(sent) == 1


def test_a_request_without_tools_is_not_asked_again(monkeypatch) -> None:
    sent = wire(monkeypatch, [status_500(), good()])
    with pytest.raises(ProviderError):
        provider().chat(HI)
    assert len(sent) == 1


def test_a_deterministic_request_is_not_asked_again(monkeypatch) -> None:
    sent = wire(monkeypatch, [status_500(), good()])
    with pytest.raises(ProviderError, match="could not read\\. Try again"):
        provider().chat(HI, tools=toolcalls.TOOLS, deterministic=True)
    assert len(sent) == 1


def test_a_cancelled_turn_is_not_asked_again(monkeypatch) -> None:
    resp = _Resp(lines=[{"message": {"role": "assistant", "content": "a"}, "done": False}])
    sent = wire(monkeypatch, [resp, good()])
    with pytest.raises(providers.CancelledError):
        provider().chat(HI, tools=toolcalls.TOOLS, cancelled=lambda: True)
    assert len(sent) == 1 and resp.closed


def test_a_turn_cancelled_during_the_failed_try_is_not_asked_again(monkeypatch) -> None:
    flag = {"stop": False}

    def bad_then_stop() -> _Resp:
        flag["stop"] = True  # the user cancels while the first request fails
        return status_500()

    sent = wire(monkeypatch, [bad_then_stop(), good()])
    with pytest.raises(providers.CancelledError):
        provider().chat(HI, tools=toolcalls.TOOLS, cancelled=lambda: flag["stop"])
    assert len(sent) == 1
