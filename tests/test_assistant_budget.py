"""The AI Chat fixes for small contexts: a reply cut off at the context end, the budget and
what a turn leaves out of the conversation, the one nudge to propose, and the rules text.

The model is a :class:`FakeProvider`; every provider's HTTP is stubbed (``Wire``, ``_Resp``).
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

from assistant_helpers import (
    KEY,
    FakeProvider,
    Wire,
    _Resp,
    an_reply,
    call,
    durations,
    oa_call,
    oa_reply,
    project,
    rs_reply,
    rs_text,
    run,
)
from cutpoint.assistant import cliproxy, context, ops, providers, session, toolcalls, watch
from cutpoint.assistant.providers import (
    AnthropicProvider,
    OllamaProvider,
    OpenAIProvider,
    OutputCapError,
    Reply,
    ToolCall,
    TruncatedError,
)

pytestmark = pytest.mark.usefixtures("no_keys")  # no real key variable or keyring

HI = [{"role": "user", "content": "hi"}]
PROPOSE = {"summary": "Add the laugh", "ops": [{"op": "add", "id": "m1", "at": 1}]}
NAMES = "I would take m1 and m2 first."
OPENAI_COMPAT = (
    "https://openrouter.ai/api/v1"  # chat/completions (a bare OpenAI URL uses responses)
)
JSON_ONLY = providers.Capabilities(False, True)


def answer(text: str) -> Reply:
    return Reply(text, [], {"role": "assistant", "content": text})


def cut(_messages: Any) -> Reply:
    raise TruncatedError("cut off at the end of the context")


def as_json(tool: str, **args: Any) -> Reply:
    return Reply(json.dumps({"tool": tool, "arguments": args}))


def as_reply(text: str) -> Reply:
    return Reply(json.dumps({"tool": "reply", "text": text}))


# -- a reply cut off: each provider says so ------------------------------------------------------


def ollama(monkeypatch, chunks: list[dict]) -> OllamaProvider:
    monkeypatch.setattr(providers.requests, "post", lambda url, **kw: _Resp(lines=chunks))
    p = OllamaProvider("http://h:1", "qwen3.5:9b", 8192)
    p._model = "qwen3.5:9b"
    return p


def final(reason: str) -> list[dict]:
    return [
        {"message": {"role": "assistant", "content": "Take m1 and"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason},
    ]


def test_ollama_done_reason_length_is_a_truncated_reply(monkeypatch) -> None:
    """Ollama sends what it had as if whole: only the final chunk's done_reason says otherwise."""
    with pytest.raises(TruncatedError, match="cut off"):
        ollama(monkeypatch, final("length")).chat(HI)


def test_ollama_done_reason_stop_is_a_whole_reply(monkeypatch) -> None:
    assert ollama(monkeypatch, final("stop")).chat(HI).text == "Take m1 and"


def test_openai_chat_finish_reason_length_is_a_truncated_reply(monkeypatch) -> None:
    msg = {"role": "assistant", "content": "Take m1"}
    Wire(monkeypatch, _Resp({"choices": [{"message": msg, "finish_reason": "length"}]}))
    with pytest.raises(TruncatedError, match="cut off"):
        OpenAIProvider(OPENAI_COMPAT, "m", 0, KEY).chat(HI)


def test_openai_tool_call_cut_off_is_truncated_not_run(monkeypatch) -> None:
    calls = [oa_call("c1", "propose_edit", '{"summary": "x", "ops": [{"op"')]
    msg = {"role": "assistant", "content": "", "tool_calls": calls}
    Wire(monkeypatch, _Resp({"choices": [{"message": msg, "finish_reason": "length"}]}))
    with pytest.raises(TruncatedError):
        OpenAIProvider(OPENAI_COMPAT, "m", 0, KEY).chat(HI, tools=toolcalls.TOOLS)


def test_openai_finish_reason_stop_is_a_whole_reply(monkeypatch) -> None:
    Wire(monkeypatch, oa_reply("All good."))
    assert OpenAIProvider(OPENAI_COMPAT, "m", 0, KEY).chat(HI).text == "All good."


def test_openai_responses_incomplete_is_a_truncated_reply(monkeypatch) -> None:
    Wire(monkeypatch, rs_reply(rs_text("Take"), status="incomplete"))
    with pytest.raises(TruncatedError, match="cut off"):
        OpenAIProvider("", "gpt-6.1-sol", 0, KEY).chat(HI)


def test_anthropic_max_tokens_is_the_output_cap_not_the_context(monkeypatch) -> None:
    # stop_reason max_tokens is the reply's cap: the turn asks for a shorter reply (SHORT_REPLY)
    # instead of dropping context and hitting the same cap again (A292)
    Wire(monkeypatch, _Resp({"content": [], "stop_reason": "max_tokens"}))
    with pytest.raises(OutputCapError, match="cut off at its limit") as err:
        AnthropicProvider("", "m", 0, KEY).chat(HI)
    assert err.value.tokens == providers.MAX_TOKENS


def test_an_anthropic_reply_has_time_for_its_whole_cap(monkeypatch) -> None:
    # not streamed: the read timeout covers a whole MAX_TOKENS reply at 30 tokens/s (F1)
    wire = Wire(monkeypatch, an_reply({"type": "text", "text": "ok"}))
    AnthropicProvider("", "m", 0, KEY).chat(HI)
    timeout = wire.sent[0]["timeout"]
    assert timeout == (providers.CONNECT_TIMEOUT_S, providers.ANTHROPIC_TIMEOUT_S)
    assert timeout[1] >= providers.MAX_TOKENS / 30 > providers.HOSTED_TIMEOUT_S
    Wire(monkeypatch, an_reply({"type": "text", "text": "ok"}))
    assert AnthropicProvider("", "m", 0, KEY).chat(HI).text == "ok"


def test_a_truncated_reply_is_a_provider_error() -> None:
    assert issubclass(TruncatedError, providers.ProviderError)


# -- the turn asks again, once ------------------------------------------------------------------


def many(n: int = 120) -> session.Project:
    """A project with more moments than a halved prompt can list."""
    cands = [
        {
            "id": f"c{i}",
            "source": "/v/a.mp4",
            "start": float(i * 10),
            "end": float(i * 10 + 5),
            "score": 90 - i % 50,
            "label": f"moment number {i} with a longish label",
        }
        for i in range(n)
    ]
    return session.Project(cands, [], durations(), "", "key0")


def sent(request: dict[str, Any]) -> int:
    return context.size(request["messages"])


def test_a_cut_off_reply_is_asked_again_with_a_smaller_conversation() -> None:
    fake = FakeProvider([cut, answer("Nothing to change.")])
    turn = run(fake, "what is here?", proj=many())
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 2
    first, second = fake.requests
    assert sent(second) < sent(first)
    assert second["messages"][-1] == {"role": "user", "content": "what is here?"}
    assert turn.events[-1]["kind"] == "reply" and turn.events[-1]["text"] == "Nothing to change."


def test_a_cut_off_after_tool_results_leaves_out_the_older_ones() -> None:
    fake = FakeProvider(
        [
            call("get_moment", id="m1"),
            call("get_moment", id="m2"),
            cut,
            call("propose_edit", **PROPOSE),
        ]
    )
    turn = run(fake, "add the laugh", proj=many())
    assert turn.status == "done", turn.error
    retry = fake.requests[3]["messages"]
    results = [m for m in retry if m.get("role") == "tool"]
    assert results[0]["content"] == context.LEFT_OUT
    assert results[-1]["content"] != context.LEFT_OUT
    assert turn.events[-1]["kind"] == "proposal"


def test_a_cut_off_after_one_tool_result_asks_again_with_less() -> None:
    """With a single result there is nothing older to leave out; the retry must still be smaller
    than the request that was cut off, or asking again changes nothing."""
    fake = FakeProvider([call("get_moment", id="m1"), cut, answer("Done.")])
    turn = run(fake, "what is m1?", proj=many())
    assert turn.status == "done", turn.error
    assert sent(fake.requests[2]) < sent(fake.requests[1])


def test_cut_off_twice_fails_the_turn_naming_the_context_size() -> None:
    fake = FakeProvider([cut, cut, answer("never asked")])
    fake.context_tokens = 4096
    turn = run(fake, "make a montage", proj=many())
    assert turn.status == "failed"
    assert "cut off at the end" in (turn.error or "") and "cut off again" in (turn.error or "")
    assert len(fake.requests) == 2 and len(fake.script) == 1
    assert [e["kind"] for e in turn.events] == ["error"]
    assert turn.events[0]["text"] == turn.error


def cut_with(message: str):
    def step(_messages: Any) -> Reply:
        raise TruncatedError(message)

    return step


def test_the_second_cut_off_error_keeps_the_providers_message_and_advises_only_for_ollama() -> None:
    err = TruncatedError("Anthropic's reply was cut off at 4096 tokens; try a simpler request")
    anthropic = session.cut_again_error(AnthropicProvider("", "m", 0, KEY), err)
    assert "cut off at 4096 tokens" in str(anthropic)
    assert "context_tokens" not in str(anthropic)
    lmstudio = session.cut_again_error(OpenAIProvider("http://127.0.0.1:1234", "m", 0, None), err)
    assert "context_tokens" not in str(lmstudio)
    ollama = session.cut_again_error(OllamaProvider("http://h:1", "m", 4096), err)
    assert "cut off at 4096 tokens" in str(ollama)
    assert "assistant.context_tokens" in str(ollama) and "4096 tokens" in str(ollama)


def test_cut_again_error_says_again_only_when_asked_to() -> None:
    err = TruncatedError("cut off at the end")
    assert "cut off again" in str(session.cut_again_error(AnthropicProvider("", "m", 0, KEY), err))
    once = session.cut_again_error(AnthropicProvider("", "m", 0, KEY), err, again=False)
    assert str(once) == "cut off at the end"


def test_a_reply_cut_off_in_the_final_round_names_the_cut_off_not_the_round_count() -> None:
    script = [call("get_moment", id="m1") for _ in range(session.MAX_ROUNDS - 1)] + [cut]
    fake = FakeProvider(script)
    turn = run(fake, "x", proj=many())
    assert turn.status == "failed"
    assert "cut off" in (turn.error or "") and "no answer after" not in (turn.error or "")
    assert "cut off again" not in (turn.error or "")


def test_a_second_cut_off_in_a_later_round_still_fails() -> None:
    fake = FakeProvider([call("get_moment", id="m1"), cut, call("get_moment", id="m2"), cut])
    turn = run(fake, "x", proj=many())
    assert turn.status == "failed" and "cut off again" in (turn.error or "")


def test_json_mode_cut_off_once_is_asked_again() -> None:
    fake = FakeProvider([cut, as_reply("Nothing to change.")], JSON_ONLY)
    turn = run(fake, "what is here?", proj=many())
    assert turn.status == "done", turn.error
    assert sent(fake.requests[1]) < sent(fake.requests[0])


# -- _fit -----------------------------------------------------------------------------------------


def results_for(provider: Any, n: int, size: int = 4000) -> list[dict[str, Any]]:
    return [
        provider.tool_result(ToolCall("get_moment", {}, f"id{i}"), "x" * size) for i in range(n)
    ]


def text_of(msg: dict[str, Any]) -> str:
    """The tool result text in a message of any provider's shape."""
    if "output" in msg:
        return msg["output"]
    if isinstance(msg["content"], list):
        return msg["content"][0]["content"]
    return msg["content"]


PROVIDERS = {
    "ollama": lambda: OllamaProvider("http://h:1", "m", 2048),
    "openai chat": lambda: OpenAIProvider(OPENAI_COMPAT, "m", 2048, KEY),
    "openai responses": lambda: OpenAIProvider("", "gpt-6.1-sol", 2048, KEY),
    "anthropic": lambda: AnthropicProvider("", "m", 2048, KEY),
}


@pytest.mark.parametrize("which", list(PROVIDERS))
def test_fit_leaves_out_the_oldest_tool_results_of_every_provider_shape(which: str) -> None:
    provider = PROVIDERS[which]()
    turn = session.Turn(provider, project(), "tidy up")
    results = results_for(provider, 4)
    system = {"role": "system", "content": "rules " * 10}
    user = {"role": "user", "content": "tidy up"}
    messages = [system, user]
    for r in results:
        messages += [{"role": "assistant", "content": "calling"}, r]
    turn._results = list(results)

    assert turn._fit(messages, False) is True

    assert text_of(results[0]) == context.LEFT_OUT  # the oldest goes first
    assert text_of(results[-1]) == "x" * 4000  # the latest stays whole
    assert messages[0] is system and system["content"] == "rules " * 10
    assert messages[1] is user and user["content"] == "tidy up"
    assert len(messages) == 2 + 2 * 4  # nothing dropped, only the text replaced


def test_fit_only_leaves_out_as_much_as_needed() -> None:
    provider = OllamaProvider("http://h:1", "m", 4096)  # about 6500 chars of room
    turn = session.Turn(provider, project(), "x")
    results = results_for(provider, 4, size=1500)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "x"}, *results]
    turn._results = list(results)
    assert turn._fit(messages, False) is True
    left = [text_of(r) == context.LEFT_OUT for r in results]
    assert left[0] and not left[-1] and not all(left)


def test_fit_changes_nothing_when_the_conversation_fits() -> None:
    provider = OllamaProvider("http://h:1", "m", 50000)
    turn = session.Turn(provider, project(), "x")
    results = results_for(provider, 3, size=500)
    turn._results = list(results)
    assert turn._fit([{"role": "user", "content": "x"}, *results], False) is False
    assert all(text_of(r) == "x" * 500 for r in results)


def test_fit_never_drops_the_only_result_even_when_it_is_too_big() -> None:
    provider = OllamaProvider("http://h:1", "m", 2048)
    turn = session.Turn(provider, project(), "x")
    only = results_for(provider, 1, size=9000)
    turn._results = list(only)
    assert turn._fit([{"role": "user", "content": "x"}, *only], False) is False
    assert text_of(only[0]) == "x" * 9000


def test_fit_tight_leaves_out_all_but_the_latest_even_when_it_fits() -> None:
    provider = OllamaProvider("http://h:1", "m", 50000)
    turn = session.Turn(provider, project(), "x")
    results = results_for(provider, 3, size=200)
    turn._results = list(results)
    assert turn._fit([{"role": "user", "content": "x"}, *results], False, tight=True) is True
    assert [text_of(r) == context.LEFT_OUT for r in results] == [True, True, False]


def test_fit_in_json_mode_replaces_the_result_text_of_user_messages() -> None:
    provider = OllamaProvider("http://h:1", "m", 2048)
    turn = session.Turn(provider, project(), "x")
    msgs = [{"role": "user", "content": f"get_moment result:\n{'x' * 4000}"} for _ in range(3)]
    turn._results = list(msgs)
    assert turn._fit([{"role": "system", "content": "rules"}, *msgs], True) is True
    assert msgs[0]["content"] == context.LEFT_OUT and msgs[2]["content"].startswith("get_moment")


@pytest.mark.parametrize("tokens", [2048, 4096, 8192, 50000])
@pytest.mark.parametrize("json_mode", [False, True])
def test_fit_accepts_only_what_stays_under_two_characters_per_token(
    tokens: int, json_mode: bool
) -> None:
    """Whatever _fit leaves is, with the tool definitions, under ctx * 2.0 characters (less the
    room for a reply), unless only the latest result is left."""
    provider = OllamaProvider("http://h:1", "m", tokens)
    turn = session.Turn(provider, project(), "x")
    results = results_for(provider, 12, size=1000)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "x"}, *results]
    turn._results = list(results)
    turn._fit(messages, json_mode)
    tools = 0 if json_mode else len(json.dumps(turn._tools()))
    total = context.size(messages) + tools
    left = sum(text_of(r) == context.LEFT_OUT for r in results)
    assert total <= (tokens - context.REPLY_TOKENS) * 2.0 or left == len(results) - 1
    assert total < tokens * 2.0 or left == len(results) - 1


def test_a_long_turn_sends_old_results_out_of_the_request_itself() -> None:
    """End to end: with a small context the last request no longer carries the first results."""
    fake = FakeProvider([call("get_moment", id=f"m{i}") for i in range(1, 5)] + [answer("ok")])
    fake.context_tokens = 2048
    turn = run(fake, "look at them", proj=many(30))
    assert turn.status == "done", turn.error
    last = [m for m in fake.requests[-1]["messages"] if m.get("role") == "tool"]
    assert len(last) == 4 and last[0]["content"] == context.LEFT_OUT
    assert last[-1]["content"] != context.LEFT_OUT


# -- budget() and size() --------------------------------------------------------------------------


def test_budget_counts_the_tool_definitions_and_keeps_room_for_a_reply() -> None:
    plain = context.budget(8192)
    with_tools = context.budget(8192, toolcalls.TOOLS)
    assert plain.tools == 0
    assert with_tools.tools == int(len(json.dumps(toolcalls.TOOLS)) / context.CHARS_PER_TOKEN)
    assert with_tools.tools > 500 and with_tools.chars < plain.chars
    reserve = max(context.REPLY_TOKENS, int(8192 * context.REPLY_SHARE))
    assert reserve == 2457 and plain.chars == 7384  # the fit limit less one result, not 14337
    assert (with_tools.moments, with_tools.turns) == (40, 4)


def sheet_chars(provider: OllamaProvider) -> int:
    """What _fit counts one of the provider's sheets as."""
    msg = watch.image_message("x", b"", watch.sheet_tokens(provider))
    return context.size(msg["content"][1])


@pytest.mark.parametrize(
    ("tokens", "watching"),
    [
        (12288, False),
        (16384, False),
        (16384, True),  # 12288 with a sheet: earlier results may go each round (#1478, accepted)
        (20000, True),
        (24576, True),
        (32768, True),
    ],
)
def test_a_prompt_leaves_room_for_a_result_inside_the_fit_limit(
    tokens: int, watching: bool
) -> None:
    """The table, the rules (look_for's and view_moment's too), the tool definitions and the
    sheets of a turn leave one whole tool result under the limit _fit works to, or every round
    would leave out every earlier result. Above 8192 tokens; at 8192 and below the budget is at
    its floor (test_at_8192_one_small_sheet_leaves_the_budget_at_its_floor)."""
    provider = OllamaProvider("http://h:1", "m", tokens)
    turn = session.Turn(provider, many(), "x")
    turn._watch = watching
    sheets = watch.view_cap(provider) if watching else 0
    messages = turn._messages(False)
    if watching:
        assert "view_moment(id)" in messages[0]["content"]
    assert "look_for" in messages[0]["content"]
    tools = len(json.dumps(turn._tools()))
    total = context.size(messages) + tools + sheets * sheet_chars(provider)
    limit = (tokens - context.REPLY_TOKENS) * context.FIT_CHARS_PER_TOKEN
    assert total + context.MAX_RESULT_CHARS <= limit


def test_at_8192_one_small_sheet_leaves_the_budget_at_its_floor() -> None:
    """At 8192 tokens with view_moment the rules, tools and one half-size sheet leave no room
    for a whole result inside the fit limit: the budget takes its floor (a quarter of the
    context) and a round may leave earlier results out. The prompt is still built."""
    provider = OllamaProvider("http://h:1", "m", 8192)
    assert (watch.view_cap(provider), watch.sheet_tokens(provider)) == (1, 750)
    turn = session.Turn(provider, many(), "x")
    turn._watch = True
    plan = context.budget(8192, turn._tools(), images=1, image_tokens=750)
    assert plan.chars == int(8192 // 4 * context.CHARS_PER_TOKEN)  # the floor
    messages = turn._messages(False)
    assert "view_moment(id)" in messages[0]["content"]
    # the rules all but fill the floor, but the first context.MIN_MOMENTS moments are listed
    # whatever the room (#1478); find_moments looks up the others
    assert "110 more moments are not listed" in messages[1]["content"]
    assert messages[-1] == {"role": "user", "content": "x"}


def listed(text: str, *, json_mode: bool = False, rows: int = 0) -> int:
    """How many of :func:`many`'s 120 moments a turn with ``text`` lists at 8192 tokens, with
    its first ``rows`` moments in the sequence."""
    proj = many()
    proj.segments = [
        {k: c[k] for k in ("id", "source", "start", "end", "label")} for c in proj.candidates[:rows]
    ]
    turn = session.Turn(OllamaProvider("http://h:1", "m", 8192), proj, text)
    table = turn._messages(json_mode)[1]["content"]
    more = re.search(r"(\d+) more moments are not listed", table)
    return 120 - (int(more.group(1)) if more else 0)


def test_at_8192_a_plain_turn_keeps_its_moments_and_an_output_turn_pays_for_its_rule() -> None:
    """The set_output op costs a plain turn nothing (#1385): only its schema mention is sent on
    every turn; the turn-only rule of a message that names an export setting costs it a row.
    The color op's rule is turn-only too (#1410): 3 more rows on a turn without it, and a color
    turn lists what it did when every turn had the rule (4 and 18). The JSON propose_edit line
    names both ops, which costs a plain JSON turn a row; the shorter tighten line gives it back
    (#1711: 20 before); naming the rename op there costs it again (#1712: 21 before). The
    fit_to and shorten lines cost a color JSON turn a row (#1370: 18 before). A native turn
    lists at least context.MIN_MOMENTS (#1478: 7, 5 and 4 before)."""
    assert listed("x") == context.MIN_MOMENTS == 10
    assert listed("x", json_mode=True) == 20
    assert listed("make it vertical with captions") == 10
    assert listed("make it vertical with captions", json_mode=True) == 19
    assert listed("colour") == 10
    assert listed("colour", json_mode=True) == 17


def test_at_8192_the_name_rule_costs_only_a_rename_turn() -> None:
    """#1712: the rename op's rule is a late rule of a turn that asks to rename clips, as the
    color rule is (#1410): a rename JSON turn lists a row fewer than a plain one (20), with 3
    sequence rows too (16); a native turn keeps context.MIN_MOMENTS."""
    assert listed("rename the clips") == context.MIN_MOMENTS == 10
    assert listed("rename the clips", json_mode=True) == 19
    assert listed("rename the clips", rows=3, json_mode=True) == 15
    assert listed("rename the clips", rows=12, json_mode=True) == 10


def test_at_8192_edit_time_at_on_sequence_rows_costs_a_long_sequence_one_json_row() -> None:
    """#1387: every sequence row carries at (its start in the edit) and the rules say what at
    and in_edit are; a 3-row sequence keeps its JSON rows, a 12-row one lists one fewer. The
    color rule sent only on color turns (#1410) gives each 2 or 3 rows back, and a native turn
    with 3 sequence rows lists 2 (none with it on every turn); a color turn lists what it did
    before (13 and 2). At least context.MIN_MOMENTS are listed (#1478: 5, 2, 0 and 2 before)."""
    assert listed("x", rows=3, json_mode=True) == 16
    assert listed("x", rows=12, json_mode=True) == 10
    assert listed("x", rows=3) == 10
    assert listed("x", rows=12) == 10
    assert listed("colour", rows=3, json_mode=True) == 13
    assert listed("colour", rows=12, json_mode=True) == 10


def test_the_fit_cap_counts_the_tools_and_sheets_as_size_counts_them() -> None:
    """F13: in the fit cap a sheet takes what _fit counts it as (CHARS_PER_TOKEN), not
    FIT_CHARS_PER_TOKEN."""
    b = context.budget(20000, toolcalls.TOOLS, images=2, image_tokens=750)
    fits = int((20000 - context.REPLY_TOKENS) * context.FIT_CHARS_PER_TOKEN)
    fits -= int((b.tools + 2 * 750) * context.CHARS_PER_TOKEN) + context.MAX_RESULT_CHARS
    assert b.chars == fits


def test_the_8192_budget_is_what_the_fit_allows_less_the_tools_and_one_result() -> None:
    plain = context.budget(8192)
    assert plain.chars == int((8192 - context.REPLY_TOKENS) * context.FIT_CHARS_PER_TOKEN) - 6000
    with_sheets = context.budget(8192, toolcalls.TOOLS, images=1, image_tokens=750)
    assert with_sheets.chars == int(8192 // 4 * context.CHARS_PER_TOKEN)  # the floor
    assert with_sheets.chars <= plain.chars


def test_the_budget_for_a_large_or_hosted_context_is_not_cut_by_the_fit_limit() -> None:
    for tokens in (50000, 200000):
        b = context.budget(tokens, toolcalls.TOOLS, images=4)
        reserve = max(context.REPLY_TOKENS, int(tokens * context.REPLY_SHARE))
        free = tokens - reserve - b.tools - 4 * context.IMAGE_TOKENS
        assert b.chars == int(free * context.CHARS_PER_TOKEN)


def test_budget_tight_halves_the_prompt_and_the_turns() -> None:
    normal = context.budget(32768, toolcalls.TOOLS)
    tight = context.budget(32768, toolcalls.TOOLS, tight=True)
    assert tight.tight and not normal.tight
    assert tight.chars == normal.chars // 2
    assert tight.turns == normal.turns // 2 and tight.moments == normal.moments


def test_budget_keeps_at_least_a_quarter_of_the_context_for_the_prompt() -> None:
    b = context.budget(4096, [{"x": "y" * 40000}])
    assert b.chars == int(4096 // 4 * context.CHARS_PER_TOKEN)


def test_size_counts_text_wherever_it_sits_and_an_image_as_its_tokens() -> None:
    assert context.size("abcd") == 4
    assert context.size([{"a": "ab"}, {"a": "cde"}]) == 5
    nested = {
        "content": [{"type": "text", "text": "hello"}, {"function": {"arguments": {"id": "m1"}}}]
    }
    assert context.size(nested) == len("text") + len("hello") + len("m1")
    image = {"type": "image", "media_type": "image/jpeg", "data": "A" * 100000}
    assert context.size(image) == int(context.IMAGE_TOKENS * context.CHARS_PER_TOKEN)
    assert context.size({**image, "tokens": 750}) == int(750 * context.CHARS_PER_TOKEN)
    assert context.size(None) == 0 and context.size(7) == 0


class Served:
    """``requests.get`` of a server on this machine: ``answers`` per URL path (a dict is its
    JSON, an int a status without one, an exception is raised); every URL asked is kept."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def __call__(self, url: str, **_kw: Any) -> Any:
        self.asked.append(url)
        got = self.answers.get(urlsplit(url).path, 404)
        if isinstance(got, Exception):
            raise got
        body = got if isinstance(got, dict) else None
        return SimpleNamespace(
            status_code=200 if body is not None else got,
            headers={},
            json=lambda: body,
            close=lambda: None,
            text="",
        )


def served(monkeypatch: pytest.MonkeyPatch, **answers: Any) -> Served:
    fake = Served({"/" + k.replace("__", "/"): v for k, v in answers.items()})
    monkeypatch.setattr(providers.requests, "get", fake)
    return fake


LMS = {
    "models": [
        {"key": "other", "loaded_instances": [], "max_context_length": 131072},
        {
            "key": "qwen3",
            "loaded_instances": [{"id": "qwen3", "config": {"context_length": 32768}}],
            "max_context_length": 262144,
        },
    ]
}
PROPS = {"default_generation_settings": {"n_ctx": 16384, "params": {}}}


def test_lm_studio_tells_the_context_of_the_loaded_model(monkeypatch) -> None:
    fake = served(monkeypatch, api__v1__models=LMS)
    p = OpenAIProvider("http://127.0.0.1:1234", "qwen3", 0, None)
    assert p.context_tokens == 32768  # the loaded instance's, not the model's maximum
    assert p.context_tokens == 32768 and fake.asked == ["http://127.0.0.1:1234/api/v1/models"]
    only = served(monkeypatch, api__v1__models=LMS)  # no model chosen: the only one loaded
    assert OpenAIProvider("http://127.0.0.1:1234", "", 0, None).context_tokens == 32768
    assert len(only.asked) == 1


def test_llama_server_tells_the_context_of_a_slot(monkeypatch) -> None:
    fake = served(monkeypatch, props=PROPS)
    assert OpenAIProvider("http://127.0.0.1:8080/v1", "m", 0, None).context_tokens == 16384
    assert fake.asked == ["http://127.0.0.1:8080/api/v1/models", "http://127.0.0.1:8080/props"]


@pytest.mark.parametrize(
    "answers",
    [
        {},  # neither endpoint
        {"api__v1__models": {"models": [{"key": "m", "loaded_instances": []}]}},  # not loaded
        {"props": {"default_generation_settings": {"n_ctx": 0}}},
        {"props": {"default_generation_settings": {"n_ctx": "8k"}}},
        {"props": {"unexpected": True}},
    ],
)
def test_a_server_that_tells_no_context_gets_the_on_machine_default(monkeypatch, answers) -> None:
    fake = served(monkeypatch, **answers)
    p = OpenAIProvider("http://127.0.0.1:1234", "m", 0, None)
    assert p.context_tokens == providers.ON_MACHINE_CONTEXT_TOKENS == 24576
    asked = len(fake.asked)
    assert p.context_tokens == 24576 and len(fake.asked) == asked  # asked once per provider


def test_an_unreachable_server_is_asked_once(monkeypatch) -> None:
    fake = served(monkeypatch, api__v1__models=providers.requests.ConnectionError("refused"))
    assert OpenAIProvider("http://127.0.0.1:1234", "m", 0, None).context_tokens == 24576
    assert len(fake.asked) == 1


def test_a_session_asks_a_server_once_per_url_and_model(monkeypatch) -> None:
    """A provider is made per request: the reported context is kept for the session, per base
    URL and model; a server that reported none is asked again."""
    fake = served(monkeypatch, api__v1__models=LMS)
    for _ in range(3):
        assert OpenAIProvider("http://127.0.0.1:1234", "qwen3", 0, None).context_tokens == 32768
    assert len(fake.asked) == 1
    assert OpenAIProvider("http://127.0.0.1:1234", "other", 0, None).context_tokens == 24576
    assert OpenAIProvider("http://127.0.0.1:1234", "other", 0, None).context_tokens == 24576
    assert len(fake.asked) == 1 + 2 * 2  # both endpoints, each time: nothing kept for "other"
    assert len(providers._SERVED) == 1


def test_the_subscription_proxy_gets_the_hosted_context_and_is_not_asked(monkeypatch) -> None:
    fake = served(monkeypatch, api__v1__models=LMS, props=PROPS)
    proxy = f"https://127.0.0.1:{cliproxy.DEFAULT_PORT}/v1"
    assert providers.is_proxy(proxy)
    assert OpenAIProvider(proxy, "qwen3", 0, None).context_tokens == 32768
    assert providers.HOSTED_CONTEXT_TOKENS == 32768
    assert OpenAIProvider(proxy, "qwen3", 50000, None).context_tokens == 50000  # set: it wins
    assert fake.asked == []


def test_a_context_set_or_a_hosted_model_asks_no_server(monkeypatch) -> None:
    fake = served(monkeypatch, api__v1__models=LMS, props=PROPS)
    assert OpenAIProvider("http://127.0.0.1:1234", "qwen3", 4096, None).context_tokens == 4096
    hosted = OpenAIProvider("https://api.example.com/v1", "m", 0, "k")
    assert hosted.context_tokens == providers.HOSTED_CONTEXT_TOKENS
    assert fake.asked == []


# -- the nudge ------------------------------------------------------------------------------------


def nudges(fake: FakeProvider) -> list[dict[str, Any]]:
    return [
        r for r in fake.requests if r["messages"][-1] == {"role": "user", "content": session.NUDGE}
    ]


JSON_MODES = pytest.mark.parametrize("json_mode", [False, True], ids=["native", "json"])


def scripted(json_mode: bool):
    """The ``(text reply, propose_edit call, capabilities)`` of one provider mode."""
    if json_mode:
        return as_reply, lambda **a: as_json("propose_edit", **a), JSON_ONLY
    return answer, lambda **a: call("propose_edit", **a), providers.Capabilities(True, True)


@JSON_MODES
def test_text_naming_a_moment_gets_one_nudge_and_may_then_propose(json_mode: bool) -> None:
    text, propose, caps = scripted(json_mode)
    fake = FakeProvider([text(NAMES), propose(**PROPOSE)], caps)
    turn = run(fake, "build a montage")
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 2 and len(nudges(fake)) == 1
    # the nudged text is never the proposal's reply line (#1713)
    assert [e["kind"] for e in turn.events] == ["proposal"]
    if not json_mode:
        assert fake.requests[1]["tools"] == toolcalls.TOOLS  # the nudged request can still propose


def test_an_advice_question_answered_with_example_moment_ids_is_not_nudged() -> None:
    text = "Select a moment, then press remove, for example m1."
    fake = FakeProvider([answer(text)])
    turn = run(fake, "how do I use the timeline?")
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and not nudges(fake)
    assert turn.events[-1]["text"] == text


def test_a_nudge_then_tool_calls_until_the_rounds_run_out_keeps_the_first_answer() -> None:
    script = [answer(NAMES)] + [call("get_moment", id="m1") for _ in range(session.MAX_ROUNDS)]
    fake = FakeProvider(script)
    turn = run(fake, "build a montage")
    assert turn.status == "done", turn.error
    assert [e["text"] for e in turn.events if e["kind"] == "reply"] == [NAMES]


@JSON_MODES
def test_a_second_text_only_reply_is_final(json_mode: bool) -> None:
    text, _, caps = scripted(json_mode)
    fake = FakeProvider([text(NAMES), text("Still m1 and m2, as you asked.")], caps)
    turn = run(fake, "build a montage")
    assert turn.status == "done"
    assert len(fake.requests) == 2 and len(nudges(fake)) == 1
    replies = [e["text"] for e in turn.events if e["kind"] == "reply"]
    assert replies == ["Still m1 and m2, as you asked."]


def test_an_empty_second_answer_falls_back_to_the_first() -> None:
    fake = FakeProvider([answer(NAMES), answer("")])
    turn = run(fake, "build a montage")
    assert len(fake.requests) == 2 and len(nudges(fake)) == 1
    assert turn.status == "done", turn.error
    assert [e["text"] for e in turn.events if e["kind"] == "reply"] == [NAMES]
    assert turn.record()["reply"] == NAMES  # chat.json keeps the first text as the reply


def test_an_empty_first_answer_is_still_an_error() -> None:
    turn = run(FakeProvider([answer("")]), "hi")
    assert turn.status == "failed" and "empty answer" in (turn.error or "")


@JSON_MODES
@pytest.mark.parametrize("text", ["Nothing to change.", "Take m99 maybe.", "Try item3 or hm1x."])
def test_a_reply_naming_no_known_moment_is_not_nudged(json_mode: bool, text: str) -> None:
    reply, _, caps = scripted(json_mode)
    fake = FakeProvider([reply(text)], caps)
    turn = run(fake, "hi")
    assert turn.status == "done" and len(fake.requests) == 1
    assert turn.events[-1]["text"] == text


@JSON_MODES
def test_a_turn_that_proposed_ends_there_and_is_not_nudged(json_mode: bool) -> None:
    text, propose, caps = scripted(json_mode)
    fake = FakeProvider([propose(**PROPOSE), text(NAMES)], caps)
    turn = run(fake, "build a montage")
    assert turn.status == "done" and len(fake.requests) == 1 and not nudges(fake)
    assert [e["kind"] for e in turn.events] == ["proposal"]


def test_a_rejected_proposal_is_not_one_made_so_the_text_after_it_is_nudged() -> None:
    bad = {"summary": "x", "ops": [{"op": "trim", "id": "m2", "end": 999}]}
    fake = FakeProvider(
        [call("propose_edit", **bad), answer(NAMES), call("propose_edit", **PROPOSE)]
    )
    turn = run(fake, "build a montage")
    assert turn.status == "done", turn.error
    assert len(nudges(fake)) == 1
    assert [e["kind"] for e in turn.events] == ["rejected", "proposal"]


def test_the_nudge_is_not_an_event_nor_in_the_saved_turn() -> None:
    fake = FakeProvider([answer(NAMES), call("propose_edit", **PROPOSE)])
    turn = run(fake, "build a montage")
    assert session.NUDGE not in json.dumps(turn.view())
    rec = turn.record()
    assert session.NUDGE not in json.dumps(rec)
    assert (
        rec["user"] == "build a montage"
        and rec["reply"] == "Proposed: Add the laugh (changes: 1 added)"
    )
    # a later turn repeats this one as user and reply only
    table = context.MomentTable(project().candidates, [])
    later = context.build_messages(
        table, [{"user": rec["user"], "reply": rec["reply"]}], "next", context.budget(8192)
    )
    assert session.NUDGE not in json.dumps(later)


def test_at_8192_earlier_turns_give_way_to_the_minimum_moments_and_the_page_is_told() -> None:
    """#1478: a small context drops earlier turns before it lists fewer than MIN_MOMENTS, and
    the turn's view says how many earlier turns the model was not shown."""
    earlier = [{"user": "u" * 600, "reply": "r" * 600} for _ in range(6)]
    turn = session.Turn(OllamaProvider("http://h:1", "m", 8192), many(), "x", earlier)
    messages = turn._messages(False)
    assert "110 more moments are not listed" in messages[1]["content"]
    shown = sum(m["role"] == "user" for m in messages[2:-1])
    assert shown < len(earlier)
    assert turn.view()["earlier_left_out"] == len(earlier) - shown
    assert turn.record()["earlier_left_out"] == len(earlier) - shown  # chat.json keeps it
    alone = session.Turn(OllamaProvider("http://h:1", "m", 8192), many(), "x")
    alone._messages(False)
    assert alone.view()["earlier_left_out"] == 0
    assert "earlier_left_out" not in alone.record()


def test_the_propose_tool_lists_each_ops_required_fields_and_stays_small_at_8192() -> None:
    """#1478: propose_edit's ops are an anyOf of the ops with their required fields only (no
    descriptions but snap's one sentence of when and how to use it); a suggestion's ops stay
    plain objects, so the tools cost 2746 tokens of an 8192 context (1356 with plain objects).
    set_output lists its six settings as optional, and tighten its mode (#1711: 2226 before);
    rename takes its id and label (#1712: 2303 before); tighten its ids (#1462: 2492 before);
    snap its five optional fields and its name in the ops text (2514 before), its sentence
    (2688 before)."""
    propose = next(t for t in toolcalls.TOOLS if t["function"]["name"] == "propose_edit")
    props = propose["function"]["parameters"]["properties"]
    schemas = {s["properties"]["op"]["enum"][0]: s for s in props["ops"]["items"]["anyOf"]}
    assert list(schemas) == list(ops.OPS)
    assert schemas["add"]["required"] == ["op", "id"]
    assert schemas["remove"]["required"] == ["op", "id"]
    assert schemas["trim"]["required"] == ["op", "id"]  # its edges are optional
    assert set(schemas["trim"]["properties"]) == {"op", "id"}
    assert schemas["add_range"]["required"] == ["op", "source", "start", "end"]
    described = [s for s in schemas.values() if "description" in json.dumps(s)]
    assert described == [schemas["snap"]] and "description" in schemas["snap"]
    assert props["suggestions"]["items"]["properties"]["ops"]["items"] == {"type": "object"}
    out = schemas["set_output"]
    assert out["required"] == ["op"]  # every setting is optional
    assert set(out["properties"]) == {"op", *ops.OUTPUT_FIELDS}
    assert len(ops.OUTPUT_FIELDS) == 6
    assert out["properties"]["transition"]["enum"] == ["cut", "fade"]
    tighten = schemas["tighten"]  # its mode is optional, the default first (#1711)
    assert tighten["required"] == ["op"]
    assert set(tighten["properties"]) == {"op", "mode", "ids"}  # its clips, as shorten's (#1462)
    assert tighten["properties"]["mode"] == {"type": "string", "enum": ["dead_air", "every_pause"]}
    shorten = schemas["shorten"]  # seconds or to, both optional in the schema (#1369)
    assert shorten["required"] == ["op"]
    assert {"seconds", "to", "ids"} <= set(shorten["properties"])
    assert schemas["fit_to"]["required"] == ["op", "seconds"]  # #1370
    assert schemas["rename"]["required"] == ["op", "id", "label"]
    snap = schemas["snap"]  # code finds the sentence ends: every field is optional
    assert snap["required"] == ["op"]
    assert set(snap["properties"]) == {"op", "to", "edges", "direction", "max_move", "ids"}
    assert snap["properties"]["direction"]["enum"] == ["nearest", "later", "earlier"]
    assert '{"op": "snap"}' in snap["description"] and "trim" in snap["description"]
    assert "snap (cuts to sentence ends)" in props["ops"]["description"]
    assert context.budget(8192, toolcalls.TOOLS).tools == 2746
