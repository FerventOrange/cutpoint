"""The texts the AI Chat shows its model: none quotes a benchmark case's message.

The bench measures reading, not memory (the owner's rule): no phrase quoted in the reader's
prompt, the chat rules, a tool's description, the JSON-mode prompt or any other constant of
``cutpoint.assistant`` equals a message of a case of tests/fixtures/chat_eval/cases.json.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import re
import types
from pathlib import Path
from typing import Any

import cutpoint.assistant as assistant
from cutpoint.assistant import ranking


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _strings(value: Any) -> list[str]:
    """Every string in ``value``: the dicts' values (a tool's schema, its ``description`` s) and
    the lists' items, walked."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def _model_texts() -> list[str]:
    """The constants of every module of the package (the rules, the prompts, the tool
    definitions and their parameters' descriptions), the intent reader's regexes apart (not
    shown to a model), and the texts a function builds from them: the ranking tool, its
    rules."""
    texts: list[str] = []
    for info in pkgutil.iter_modules(assistant.__path__):
        if info.name.startswith("_") or info.name == "intent":
            continue
        module = importlib.import_module(f"cutpoint.assistant.{info.name}")
        for name, value in vars(module).items():
            if not name.startswith("__") and not isinstance(value, (types.ModuleType, type)):
                texts += _strings(value)
    styles = [("balanced", "all kinds"), ("talk", "more talk")]
    texts += _strings(ranking.tool([n for n, _ in styles]))
    texts += [ranking.rules(styles, "balanced"), ranking.brief(styles, "balanced", names=True)]
    return texts


def test_no_text_the_model_is_shown_quotes_a_bench_case_message() -> None:
    """A tool description quoted a case's message ('show me the funny bits first', ranking.py)
    that the reader's own test did not reach: every phrase of two words or more in single or
    double quotes, in every text the model is shown, is not a message of a case (its own or an
    earlier turn's), lowercased with the whitespace collapsed."""
    path = Path(__file__).parent / "fixtures" / "chat_eval" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    said = {_norm(c["message"]) for c in cases} | {
        _norm(t["user"]) for c in cases for t in c.get("prior", [])
    }
    quoted = {
        _norm(a or b)
        for text in _model_texts()
        for a, b in re.findall(r"\"([^\"]+)\"|(?<!\w)'([^']+)'(?!\w)", text)
        if len((a or b).split()) >= 2
    }
    assert len(quoted) >= 60  # it does look at the reader's prompt and the tools
    assert quoted & said == set()
