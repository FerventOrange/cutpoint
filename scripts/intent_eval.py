"""Development check: how well AI Chat's model reading of a user message (#1167,
:mod:`cutpoint.assistant.intent_reader`) agrees with the expected intent, next to the English
regexes alone and the two merged. Not part of the package and not run in CI: it sends
:data:`CASES` (invented messages, several languages) to real models.

Usage::

    uv run --offline python scripts/intent_eval.py --local
    uv run --offline python scripts/intent_eval.py --local --ollama-model qwen3.5:9b
    uv run --offline python scripts/intent_eval.py --chat
    uv run --offline python scripts/intent_eval.py --local --chat --json out.json

``--local`` asks an Ollama (``--ollama-url``, default the configured one; ``--ollama-model``,
default the AI Chat model when that is an Ollama, else ``qwen3.5:9b``), with AI Chat's
``context_tokens``, so a loaded chat model is not reloaded. ``--chat`` asks the AI Chat model
of config.json as it is (a hosted one only with the user's ``assistant-v3:`` consent there).
Each message is one request with the reader's own deadline; a timeout, error or invalid reply
counts as no reading (the regexes alone), as in a turn.

Per model it prints, for each field, the share of messages where the model alone, the regexes
alone and the merge (:func:`cutpoint.assistant.intent.merge`) give the expected value; how many
replies were usable; the median and slowest request; and the messages the merge gets wrong.
``target_seconds`` agrees within 2%.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FIELDS = (
    "target_seconds",
    "length_bound",
    "length_change",
    "edit",
    "advice",
    "remove",
    "clear",
    "mix",
    "dialogue",
    "color",
)
TARGET_TOLERANCE = 0.02

# (message, the fields that are not empty); every other field is null or false, and
# length_bound about
CASES: list[tuple[str, dict[str, Any]]] = [
    ("make it about 2 minutes", {"target_seconds": 120, "edit": True}),
    ("each clip around 4 seconds please", {"edit": True}),
    ("remove the clip at 1:30", {"edit": True, "remove": True}),
    (
        "start over and build a 45 second reel",
        {"target_seconds": 45, "edit": True, "remove": True, "clear": True},
    ),
    ("what would you cut?", {"advice": True}),
    ("add some banter between the action clips", {"edit": True, "mix": True, "dialogue": True}),
    ("no dialogue please, just the best jumps", {"edit": True}),
    ("make the video 3:30", {"target_seconds": 210, "edit": True}),
    ("mach daraus ein 90-Sekunden-Video", {"target_seconds": 90, "edit": True}),
    ("Lösche alle Clips und fang neu an", {"edit": True, "remove": True, "clear": True}),
    ("Welcher Moment ist der lustigste?", {"advice": True}),
    ("hazlo de un minuto y medio", {"target_seconds": 90, "edit": True}),
    (
        "intercala algunas conversaciones entre las escenas de acción",
        {"edit": True, "mix": True, "dialogue": True},
    ),
    ("quita el clip del minuto 3", {"edit": True, "remove": True}),
    (
        "fais une vidéo de 3 minutes avec quelques moments drôles de temps en temps",
        {"target_seconds": 180, "edit": True, "mix": True},
    ),
    ("chaque clip doit durer 6 secondes", {"edit": True}),
    # a length or a time in another language: no English rule sets it aside
    ("gör en video på 3 min", {"target_seconds": 180, "edit": True}),
    ("haz un video de 1:30", {"target_seconds": 90, "edit": True}),
    ("déjalo sobre 45s", {"target_seconds": 45, "edit": True}),
    ("lösche den Clip bei 1:30", {"edit": True, "remove": True}),
    ("rendilo più corto, circa 40 secondi", {"target_seconds": 40, "edit": True}),
    ("o que você acha da ordem atual?", {"advice": True}),
    ("voeg wat gesprekken toe", {"edit": True, "dialogue": True}),
    ("動画を2分にまとめて", {"target_seconds": 120, "edit": True}),
    # a request worded as a question in another language: an edit, not advice
    ("Kannst du daraus ein 90-Sekunden-Video machen?", {"target_seconds": 90, "edit": True}),
    ("¿Puedes dejarlo en dos minutos?", {"target_seconds": 120, "edit": True}),
    # a change to the whole video's length is read as one (#1787)
    ("make it 30 s longer", {"length_change": 30, "edit": True}),
    ("mach es eine Minute kürzer", {"length_change": -60, "edit": True}),
    # a place or a clip's length is no length of the video
    ("trim the first 5 minutes", {"edit": True}),
    ("make each clip 5 s", {"edit": True}),
    ("remove the clip at 3 minutes", {"edit": True, "remove": True}),
    ("cut 2 minutes from the intro", {"edit": True}),
    # time taken off is no removal of clips
    ("trim the first 10 seconds of the opening", {"edit": True}),
    ("cut a minute out of the middle part", {"edit": True}),
    # a word for how often something happens is no mix (#1478)
    ("the audio occasionally cuts out, can you fix it", {"edit": True}),
    ("occasionally the commentary is too loud, remove those clips", {"edit": True, "remove": True}),
    ("mix in some quiet moments", {"edit": True, "mix": True}),
    # a length's bound (#1478): an upper or a lower one, else about
    ("keep it under 90 seconds", {"target_seconds": 90, "length_bound": "at_most", "edit": True}),
    ("make it 60 seconds or less", {"target_seconds": 60, "length_bound": "at_most", "edit": True}),
    (
        "at least 2 minutes please",
        {"target_seconds": 120, "length_bound": "at_least", "edit": True},
    ),
    ("no shorter than a minute", {"target_seconds": 60, "length_bound": "at_least", "edit": True}),
    ("höchstens zwei Minuten", {"target_seconds": 120, "length_bound": "at_most", "edit": True}),
    ("mindestens 90 Sekunden", {"target_seconds": 90, "length_bound": "at_least", "edit": True}),
    (
        "que dure como máximo un minuto",
        {"target_seconds": 60, "length_bound": "at_most", "edit": True},
    ),
    # "shorter than" names no length of the video
    ("make it shorter than before", {"edit": True}),
    # the picture's colors, not the pace (#1478)
    ("fix the colors, they look washed out", {"edit": True, "color": True}),
    ("die Farben wirken blass, mach sie kräftiger", {"edit": True, "color": True}),
    ("the footage looks too blue", {"edit": True, "color": True}),
    ("the middle feels dull, add more action", {"edit": True}),
]


def expected(fields: dict[str, Any]) -> dict[str, Any]:
    """Every field of a case: null and false where it names none."""
    out: dict[str, Any] = {
        "target_seconds": None,
        "length_bound": "about",
        "length_change": None,
        **dict.fromkeys(FIELDS[3:], False),
    }
    return out | fields


def agrees(field: str, got: Any, want: Any) -> bool:
    """Whether ``got`` is the expected ``want`` (a length within :data:`TARGET_TOLERANCE`)."""
    if field != "target_seconds" or got is None or want is None:
        return got == want
    return abs(float(got) - float(want)) <= TARGET_TOLERANCE * float(want)


@dataclass
class Row:
    """One message read three ways (``model`` None: no usable reading)."""

    text: str
    want: dict[str, Any]
    regex: dict[str, Any]
    model: dict[str, Any] | None
    merged: dict[str, Any]
    seconds: float


def read_all(reader: Any, cases: list[tuple[str, dict[str, Any]]] = CASES) -> list[Row]:
    """Each case read by ``reader`` (an :class:`~cutpoint.assistant.intent_reader.IntentReader`
    or anything with its ``read``), the regexes and the merge."""
    from cutpoint.assistant import intent  # noqa: PLC0415

    rows = []
    for text, fields in cases:
        regex = intent.Intent.from_regex(text)
        t0 = time.monotonic()
        model = reader.read(text)
        took = time.monotonic() - t0
        rows.append(
            Row(
                text,
                expected(fields),
                asdict(regex),
                None if model is None else asdict(model),
                asdict(intent.merge(regex, model)),
                round(took, 2),
            )
        )
    return rows


def summary(rows: list[Row]) -> dict[str, Any]:
    """Per field, the share of rows where each reading agrees; usable replies and times."""
    n = len(rows) or 1
    fields = {}
    for f in FIELDS:
        fields[f] = {
            "model": sum(r.model is not None and agrees(f, r.model[f], r.want[f]) for r in rows)
            / n,
            "regex": sum(agrees(f, r.regex[f], r.want[f]) for r in rows) / n,
            "merged": sum(agrees(f, r.merged[f], r.want[f]) for r in rows) / n,
        }
    times = [r.seconds for r in rows]
    return {
        "fields": fields,
        "usable": sum(r.model is not None for r in rows),
        "messages": len(rows),
        "median_s": statistics.median(times) if times else 0.0,
        "max_s": max(times, default=0.0),
        "wrong": [
            {"text": r.text, "fields": [f for f in FIELDS if not agrees(f, r.merged[f], r.want[f])]}
            for r in rows
            if any(not agrees(f, r.merged[f], r.want[f]) for f in FIELDS)
        ],
    }


def print_summary(name: str, data: dict[str, Any]) -> None:
    print(
        f"\n{name}: {data['usable']}/{data['messages']} usable replies, "
        f"median {data['median_s']:.2f} s, slowest {data['max_s']:.2f} s"
    )
    print(f"  {'field':<15} {'model':>6} {'regex':>6} {'merged':>7}")
    for f, s in data["fields"].items():
        print(f"  {f:<15} {s['model']:>6.0%} {s['regex']:>6.0%} {s['merged']:>7.0%}")
    for w in data["wrong"]:
        print(f"  merge wrong: {w['text']!r}: {', '.join(w['fields'])}")


def local_provider(url: str | None, model: str | None) -> Any:
    """An Ollama with AI Chat's context size (and its model, when AI Chat is an Ollama)."""
    from cutpoint.assistant import providers  # noqa: PLC0415
    from cutpoint.config import AssistantSettings, get_config  # noqa: PLC0415

    chat = get_config().assistant
    own = chat.provider == "ollama"
    settings = AssistantSettings(
        "ollama",
        model or (chat.model if own else "") or providers.DEFAULT_OLLAMA_MODEL,
        url or (chat.url if own else ""),
        chat.context_tokens if own else 0,
    )
    return providers.make(settings)


def chat_provider() -> Any:
    """The AI Chat model of config.json; a hosted one only with the user's consent."""
    from cutpoint.assistant import providers  # noqa: PLC0415
    from cutpoint.config import get_config  # noqa: PLC0415

    settings = get_config().assistant
    provider = providers.make(settings)
    key = providers.consent_key(provider)
    if key is not None and key not in settings.consent:
        raise ValueError(f"{provider.name} has no consent ({key}); allow it in the AI Chat tab")
    return provider


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--local", action="store_true", help="ask an Ollama")
    ap.add_argument("--ollama-url", help="Ollama base URL (default: the configured one)")
    ap.add_argument("--ollama-model", help="Ollama model (default: AI Chat's or qwen3.5:9b)")
    ap.add_argument("--chat", action="store_true", help="ask the AI Chat model of config.json")
    ap.add_argument("--json", type=Path, help="also write the rows and summaries here")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    reconfigure = getattr(sys.stdout, "reconfigure", None)  # a cp1252 console: no mojibake
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    if not (args.local or args.chat):
        ap.error("give --local, --chat or both")
    from cutpoint.assistant.intent_reader import IntentReader  # noqa: PLC0415
    from cutpoint.assistant.providers import ProviderError  # noqa: PLC0415

    out: dict[str, Any] = {}
    try:
        targets = []
        if args.local:
            targets.append(local_provider(args.ollama_url, args.ollama_model))
        if args.chat:
            targets.append(chat_provider())
    except (ValueError, ProviderError) as err:
        logger.error("%s", err)
        return 1
    for provider in targets:
        name = f"{provider.name}:{provider.model}"
        rows = read_all(IntentReader(provider))
        data = summary(rows)
        print_summary(name, data)
        out[name] = {"summary": data, "rows": [asdict(r) for r in rows]}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", "utf-8")
        logger.info("Wrote %s", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
