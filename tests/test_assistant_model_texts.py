"""The texts the AI Chat shows its model: none quotes a benchmark case's message.

The bench measures reading, not memory (the owner's rule): no phrase quoted in the reader's
prompt, the chat rules, a tool's description, the JSON-mode prompt or any other constant of
``cutpoint.assistant`` equals a message of a case of tests/fixtures/chat_eval/cases.json.
"""

from __future__ import annotations

import ast
import importlib
import json
import pkgutil
import re
import types
from pathlib import Path
from typing import Any

import cutpoint.assistant as assistant
from cutpoint.assistant import ranking

# a phrase in double quotes, or in single quotes (an apostrophe inside a word stays in it:
# "user's" and "players'" in running text open none)
_QUOTED = re.compile(r"\"([^\"]+)\"|(?<!\w)'((?:[^']|(?<=\w)'(?=\w))+)'(?!\w)")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _phrases(text: str) -> set[str]:
    """Every phrase quoted in ``text``, normalised (a message of any length is compared)."""
    return {_norm(a or b) for a, b in _QUOTED.findall(text)}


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


def _literals(path: Path) -> list[str]:
    """The string literals of a source file but its docstrings: a constant, and a f-string with
    ``{}`` for each value (a phrase can quote across one)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and n.body
        and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant)
    }
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            out.append(n.value)
        elif isinstance(n, ast.JoinedStr):
            out.append("".join(v.value if isinstance(v, ast.Constant) else "{}" for v in n.values))
    return out


def _model_texts() -> list[tuple[str, str]]:
    """``(source, text)`` of what the model is shown. ``const:<module>``: the constants of every
    module of the package, as assembled at import (the reader's prompt, the rules, the tool
    definitions and their parameters' descriptions; the intent reader's regexes, ``intent``,
    are not shown to a model). ``built:``: the texts a function builds from them (the ranking
    tool and its rules). ``ast:<file>``: every string literal of the sources, in a function too
    (its sentences to the model), a quote across an interpolation included."""
    texts: list[tuple[str, str]] = []
    for info in pkgutil.walk_packages(assistant.__path__, "cutpoint.assistant."):
        last = info.name.rsplit(".", 1)[1]
        if last.startswith("_") or info.name == "cutpoint.assistant.intent":
            continue
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if not name.startswith("__") and not isinstance(value, (types.ModuleType, type)):
                texts += [(f"const:{last}", s) for s in _strings(value)]
    styles = [("balanced", "all kinds"), ("talk", "more talk")]
    texts += [("built:ranking.tool", s) for s in _strings(ranking.tool([n for n, _ in styles]))]
    texts += [
        ("built:ranking.rules", ranking.rules(styles, "balanced")),
        ("built:ranking.brief", ranking.brief(styles, "balanced", names=True)),
    ]
    root = Path(assistant.__file__).parent
    for path in sorted(root.rglob("*.py")):
        if path != root / "intent.py":
            texts += [(f"ast:{path.name}", s) for s in _literals(path)]
    return texts


def test_a_quoted_phrase_is_found_with_an_apostrophe_inside_a_word() -> None:
    """The extraction: 'don't normalize the loudness' is a phrase, "user's" and "players'" in
    running text open none, and a one-word quote is kept."""
    assert _phrases("(\"Show Me\", 'don't  normalize the loudness', 'more talk')") == {
        "show me",
        "don't normalize the loudness",
        "more talk",
    }
    assert _phrases("the user's list and the players' kills; 1\u5206\u306b\u3057\u3066 'x'") == {
        "x"
    }


def test_no_text_the_model_is_shown_quotes_a_bench_case_message() -> None:
    """A tool description quoted a case's message ('show me the funny bits first', ranking.py)
    that the reader's own test did not reach: every phrase in single or double quotes, in every
    text the model is shown, is not a message of a case (its own or an earlier turn's),
    lowercased with the whitespace collapsed. Anchors and floors keep the walk from passing
    because it reached less: the reader's prompt alone gives most of the phrases."""
    path = Path(__file__).parent / "fixtures" / "chat_eval" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    said = {_norm(c["message"]) for c in cases} | {
        _norm(t["user"]) for c in cases for t in c.get("prior", [])
    }
    found: dict[str, set[str]] = {}
    for source, text in _model_texts():
        found.setdefault(source, set()).update(_phrases(text))
    every = set().union(*found.values())
    assert every & said == set()
    # the floors count phrases of two words or more
    assert len({q for q in every if len(q.split()) >= 2}) >= 60
    outside = set().union(*(v for k, v in found.items() if k != "const:intent_reader"))
    assert len({q for q in outside if len(q.split()) >= 2}) >= 8
    anchors = {
        "built:ranking.tool": "put the funniest moments first",  # a tool's description
        "built:ranking.rules": "rank it for sport",  # a rule a function fills in
        "const:context": "you got it",  # the chat rules (NO_KILL_CREDIT)
        "const:intent_reader": "half as long",  # the reader's prompt
        "ast:session.py": "i couldn't find ... in these moments",  # a sentence in a function
    }
    assert {k: v in found.get(k, set()) for k, v in anchors.items()} == dict.fromkeys(anchors, True)
