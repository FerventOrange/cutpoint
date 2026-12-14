"""Ollama's "token repeat limit reached" abort is asked again once, then ends the turn with a
plain message (#987)."""

from __future__ import annotations

import logging

import pytest

from assistant_helpers import _chunks, _Resp, run
from cutpoint.assistant import providers, toolcalls
from cutpoint.assistant.providers import OllamaProvider, ProviderError, ToolCall
from test_assistant_xml_retry import HI, good, provider, status_500, stream_error, wire

ABORT = "prediction aborted, token repeat limit reached"


def test_a_repeat_limit_abort_is_asked_again_once_the_same_way(monkeypatch, caplog) -> None:
    for bad in (status_500, stream_error):
        sent = wire(monkeypatch, [bad(ABORT), good()])
        with caplog.at_level(logging.INFO, logger=providers.logger.name):
            reply = provider().chat(HI, tools=toolcalls.TOOLS)
        assert reply.tool_calls == [ToolCall("get_moment", {"id": "m2"})]
        assert len(sent) == 2 and sent[0] == sent[1]  # nothing changed, `think` included


@pytest.mark.parametrize("bad", [status_500, stream_error], ids=["http-500", "stream-chunk"])
def test_two_repeat_limit_aborts_fail_with_a_readable_message(monkeypatch, bad) -> None:
    sent = wire(monkeypatch, [bad(ABORT), bad(ABORT)])
    with pytest.raises(ProviderError) as info:
        provider().chat(HI, tools=toolcalls.TOOLS)
    assert len(sent) == 2
    text = str(info.value)
    assert isinstance(info.value, providers.RepeatAbortedError)
    assert "stuck repeating itself" in text and "Try again" not in text  # the chat adds it
    assert "token repeat limit" not in text and "aborted" not in text


def test_a_repeat_limit_abort_without_tools_is_asked_again_too(monkeypatch) -> None:
    sent = wire(monkeypatch, [stream_error(ABORT), _Resp(lines=_chunks("hello"))])
    assert provider().chat(HI).text == "hello"
    assert len(sent) == 2


def test_a_turn_ends_with_the_readable_message_after_two_aborts(monkeypatch) -> None:
    answers = [stream_error(ABORT), stream_error(ABORT)]
    wire(monkeypatch, answers)
    p: OllamaProvider = provider()
    monkeypatch.setattr(
        p, "capabilities", lambda: providers.Capabilities(tool_calls=True, json_schema=False)
    )
    turn = run(p, "make it shorter")
    assert turn.status == "failed"
    assert "stuck repeating itself" in (turn.error or "")
    assert "Try again, or reword your message." in (turn.error or "")
    assert "token repeat limit" not in (turn.error or "")


def test_a_turn_cancelled_during_the_aborted_try_is_not_asked_again(monkeypatch) -> None:
    flag = {"stop": False}

    def abort_then_stop() -> _Resp:
        flag["stop"] = True  # the user cancels while the first request aborts
        return status_500(ABORT)

    sent = wire(monkeypatch, [abort_then_stop(), good()])
    with pytest.raises(providers.CancelledError):
        provider().chat(HI, tools=toolcalls.TOOLS, cancelled=lambda: flag["stop"])
    assert len(sent) == 1


def test_a_deterministic_ask_is_not_repeated(monkeypatch) -> None:
    sent = wire(monkeypatch, [status_500(ABORT), good()])
    with pytest.raises(ProviderError, match="stuck repeating itself"):
        provider().chat(HI, tools=toolcalls.TOOLS, deterministic=True)
    assert len(sent) == 1
