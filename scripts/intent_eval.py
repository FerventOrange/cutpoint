"""Development check: how well AI Chat's model reading of a user message (#1167,
:mod:`cutpoint.assistant.intent_reader`) agrees with the expected intent, next to the English
regexes alone and the two merged. Not part of the package and not run in CI: it sends
:data:`CASES` (invented messages, several languages) to real models.

Usage::

    uv run --offline python scripts/intent_eval.py --local
    uv run --offline python scripts/intent_eval.py --local --ollama-model qwen3.5:9b
    uv run --offline python scripts/intent_eval.py --chat
    uv run --offline python scripts/intent_eval.py --local --chat --json out.json
    uv run --offline python scripts/intent_eval.py --replay run1.json run2.json

``--local`` asks an Ollama (``--ollama-url``, default the configured one; ``--ollama-model``,
default the AI Chat model when that is an Ollama, else ``qwen3.5:9b``), with AI Chat's
``context_tokens``, so a loaded chat model is not reloaded. ``--chat`` asks the AI Chat model
of config.json as it is (a hosted one only with the user's ``assistant-v3:`` consent there).
Each message is one request with the reader's own deadline; a timeout, error or invalid reply
counts as no reading (the regexes alone), as in a turn.

Per model it prints, for each field, the share of messages where the model alone, the regexes
alone and the merge (:func:`cutpoint.assistant.intent.merge`) give the expected value; how many
replies were usable; the median and slowest request; and the messages the merge gets wrong.
``target_seconds`` agrees within 2%. Then the roles of schema 5 and 6 (:data:`ROLE_CASES`,
#1787, #1833):
per role, how many of the messages that name it each reading gets right, and per set, category
and language the messages it gets wholly right.

``--replay`` calls no model: it scores the readings recorded by earlier ``--json`` runs again,
with this checkout's regexes, :func:`~cutpoint.assistant.intent_reader.parse` and
:func:`~cutpoint.assistant.intent.merge` (:func:`replay`), so a change to the merge is measured
on the same model replies before and after. The regexes are the frozen fallback (#1749): a
phrase they miss becomes a row here and is fixed in the reader's prompt, not in a new pattern.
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


# The roles of schema 5 (#1787), scored on the fields each row names, in the reader's words:
#   target       the whole video's seconds, None, or (lo, hi): any value in it is right
#   window       (lo, hi): a span of lengths, both ends read ("between 2 and 3 minutes")
#   bound        about | at_most | at_least | exactly
#   change       signed seconds added to (+) or taken off (-) the whole video
#   change_from  start | end | any
#   factor       a share of the current length ("half that": 0.5)
#   clip         seconds of one clip or each clip
#   range        (keep | cut, from, to), seconds of the edit
#   pauses       none | dead_air | every_pause
#   direction    none | shorter | longer: the whole video's, with no amount (schema 6, #1833),
#                or a tuple of them: any one is right (a row that names an amount: none or its own)
#   part         a length of the message names a part of the video (names_part, #1807)
#   trims        it asks to take time off, with or without an amount (trims_time, #1839)
#   remove clear advice dialogue output rename edit mix color   booleans
#   adds         it asks to add clips (the reader's clips add or add_one, #1855)
#   keeps        only some of the clips there stay (clips kept, #1855)
#   settings     the export settings it names, a sorted tuple, or None for none or every one
#                (a platform or the settings as a whole: nothing left out; #1821, #1855)
ROLE_FIELDS = (
    "target",
    "window",
    "bound",
    "change",
    "change_from",
    "factor",
    "clip",
    "range",
    "pauses",
    "direction",
    "part",
    "trims",
    "remove",
    "clear",
    "advice",
    "dialogue",
    "output",
    "rename",
    "edit",
    "mix",
    "color",
    "adds",
    "keeps",
    "settings",
)
RANGE_TOLERANCE_S = 1.0
N = None
# (set, category, language, message, the fields scored); set B from the reader's bug history,
# set H held out, D3 the change to the length (#1787), D4 its direction with no amount (#1833),
# F the regex fallback's open issues, closed as "fallback, frozen" (#1749), A the clips asked in or
# kept and the export settings named, read by the model past the English words (#1855)
ROLE_CASES: list[tuple[str, str, str, str, dict[str, Any]]] = [
    ("D4", "direction", "en", "make it a bit shorter", {"direction": "shorter", "target": N}),
    ("D4", "direction", "de", "mach es etwas kürzer", {"direction": "shorter", "target": N}),
    ("D4", "direction", "es", "hazlo un poco más corto", {"direction": "shorter", "target": N}),
    ("D4", "direction", "en", "can it run a little longer?", {"direction": "longer", "change": N}),
    ("D4", "direction", "de", "mach das Video etwas länger", {"direction": "longer"}),
    ("D4", "direction", "es", "hazlo un poco más largo", {"direction": "longer"}),
    ("D4", "direction", "en", "make the intro shorter", {"direction": "none"}),
    ("D4", "direction", "de", "mach es nicht kürzer", {"direction": "none"}),
    ("D4", "direction", "es", "cambia el color", {"direction": "none"}),
    (
        "D4",
        "direction",
        "en",
        "make it 20 s shorter",
        {"direction": ("none", "shorter"), "change": -20},
    ),
    (
        "D4",
        "direction",
        "de",
        "mach es 30 Sekunden kürzer",
        {"direction": ("none", "shorter"), "change": -30},
    ),
    (
        "D4",
        "direction",
        "es",
        "hazlo 15 segundos más largo",
        {"direction": ("none", "longer"), "change": 15},
    ),
    ("D3", "numbers", "en", "make it 30 s longer", {"change": 30, "target": N, "edit": True}),
    (
        "D3",
        "numbers",
        "de",
        "mach es eine Minute kürzer",
        {"change": -60, "target": N, "edit": True},
    ),
    ("B", "negation", "en", "don't remove the intro", {"remove": False, "clear": False}),
    ("B", "negation", "en", "please do not remove all clips", {"remove": False, "clear": False}),
    (
        "B",
        "negation",
        "en",
        "don't start over, just trim the ending",
        {"clear": False, "remove": False},
    ),
    (
        "B",
        "negation",
        "en",
        "don't remove the intro, remove the outro",
        {"remove": True, "clear": False},
    ),
    ("B", "negation", "en", "never clear the timeline", {"clear": False, "remove": False}),
    (
        "B",
        "negation",
        "en",
        "no dialogue please, make it 60 seconds",
        {"dialogue": False, "target": 60},
    ),
    ("B", "negation", "en", "not longer than 90 seconds", {"target": 90, "bound": "at_most"}),
    (
        "B",
        "negation",
        "en",
        "keep it short but not under 30 seconds",
        {"target": 30, "bound": "at_least"},
    ),
    ("B", "negation", "en", "I don't want 2 minutes, make it 1 minute", {"target": 60}),
    ("B", "negation", "en", "don't cut the dead air", {"pauses": "none"}),
    ("B", "negation", "de", "lösche das Intro nicht", {"remove": False, "clear": False}),
    (
        "B",
        "negation",
        "es",
        "no empieces de nuevo, solo acorta el final",
        {"clear": False, "remove": False},
    ),
    (
        "B",
        "scope",
        "en",
        "make the first clip 30 seconds and the whole video 2 minutes",
        {"clip": 30, "target": 120},
    ),
    ("B", "scope", "en", "make the last clip 8 s and the video 60 s", {"clip": 8, "target": 60}),
    (
        "B",
        "scope",
        "en",
        "the video is 2 minutes long, make the first clip 30 s",
        {"target": None, "clip": 30},
    ),
    ("B", "scope", "en", "make the whole video 2 minutes", {"target": 120, "clip": None}),
    ("B", "scope", "en", "the whole thing 2 minutes", {"target": 120}),
    ("B", "scope", "en", "shorten clip 3 to 10 seconds", {"clip": 10, "target": None}),
    ("B", "scope", "en", "every clip should run 6 seconds", {"clip": 6, "target": None}),
    ("B", "scope", "en", "make it only 2 to 3 minutes", {"window": (120, 180), "range": None}),
    ("B", "scope", "en", "keep it between 2 and 3 minutes", {"window": (120, 180), "range": None}),
    ("B", "scope", "en", "keep only 2:00 to 3:00", {"range": ("keep", 120, 180), "target": None}),
    (
        "B",
        "scope",
        "en",
        "cut out 1:00 to 1:30",
        {"range": ("cut", 60, 90), "target": None, "remove": False},
    ),
    (
        "B",
        "scope",
        "en",
        "only keep the part from 0:45 to 1:15",
        {"range": ("keep", 45, 75), "target": None},
    ),
    (
        "B",
        "scope",
        "en",
        "the clip at 3:00 is boring, remove it",
        {"remove": True, "target": None, "range": None},
    ),
    (
        "B",
        "scope",
        "en",
        "trim the first 5 minutes",
        {"change": -300, "change_from": "start", "target": None, "remove": False},
    ),
    (
        "B",
        "scope",
        "en",
        "it's 4 minutes right now, can it be half that?",
        {"factor": 0.5, "target": None},
    ),
    ("B", "numbers", "en", "make it a minute and a half", {"target": 90}),
    ("B", "numbers", "en", "make it ninety seconds", {"target": 90}),
    ("B", "numbers", "en", "1m30s total", {"target": 90}),
    ("B", "numbers", "en", "make it 1.5 minutes", {"target": 90}),
    ("B", "numbers", "en", "about two and a half minutes", {"target": 150}),
    ("B", "numbers", "en", "make it 45 secs", {"target": 45}),
    ("B", "numbers", "en", "half a minute, tops", {"target": 30, "bound": "at_most"}),
    ("B", "numbers", "en", "make it exactly 90 seconds", {"target": 90, "bound": "exactly"}),
    ("B", "numbers", "en", "under 1 min 15", {"target": 75, "bound": "at_most"}),
    ("B", "numbers", "en", "cut it down to 2 mins max", {"target": 120, "bound": "at_most"}),
    ("B", "numbers", "en", "make it 30 s longer", {"change": 30, "target": None}),
    ("B", "numbers", "en", "make it a minute shorter", {"change": -60, "target": None}),
    ("B", "numbers", "en", "add another 20 seconds of action", {"change": 20, "target": None}),
    (
        "B",
        "numbers",
        "en",
        "shave 10 seconds off the end",
        {"change": -10, "change_from": "end", "target": None},
    ),
    (
        "B",
        "numbers",
        "en",
        "tighten it by 20 seconds",
        {"change": -20, "pauses": "none", "target": None},
    ),
    (
        "B",
        "numbers",
        "en",
        "a 60-second reel for tiktok",
        {"target": 60, "output": True, "settings": None},
    ),
    ("B", "numbers", "en", "forty-five seconds, no more", {"target": 45, "bound": "at_most"}),
    ("B", "ops", "en", "cut the dead air", {"pauses": "dead_air", "remove": False}),
    ("B", "ops", "en", "cut every pause, make it snappy", {"pauses": "every_pause"}),
    (
        "B",
        "ops",
        "en",
        "remove pauses longer than 2 seconds",
        {"pauses": "dead_air", "target": None, "change": None},
    ),
    (
        "B",
        "ops",
        "en",
        "make it vertical with captions",
        {"output": True, "settings": ("captions", "vertical")},
    ),
    ("B", "ops", "en", "rename the clips", {"rename": True}),
    ("B", "ops", "en", "what would you trim?", {"advice": True}),
    (
        "B",
        "ops",
        "en",
        "can you trim the first 10 seconds?",
        {"advice": False, "change": -10, "change_from": "start"},
    ),
    ("B", "ops", "en", "is 2 minutes too long?", {"advice": True, "target": None}),
    ("B", "ops", "en", "start over", {"clear": True}),
    ("B", "ops", "en", "replace the second clip with the crash", {"remove": True, "clear": False}),
    ("B", "language", "de", "genau 45 Sekunden bitte", {"target": 45, "bound": "exactly"}),
    ("B", "language", "ja", "1分にして", {"target": 60}),
    ("B", "language", "de", "mach es 30 Sekunden länger", {"change": 30, "target": None}),
    (
        "B",
        "language",
        "de",
        "behalte nur 2:00 bis 3:00",
        {"range": ("keep", 120, 180), "target": None},
    ),
    ("B", "language", "es", "quita los silencios", {"pauses": "dead_air", "remove": False}),
    (
        "B",
        "language",
        "es",
        "recorta los primeros 5 minutos",
        {"change": -300, "change_from": "start", "target": None},
    ),
    ("B", "language", "fr", "rends chaque clip de 4 secondes", {"clip": 4, "target": None}),
    (
        "B",
        "language",
        "nl",
        "maak het verticaal met ondertitels",
        {"output": True, "settings": ("captions", "vertical")},
    ),
    ("B", "language", "ja", "2分から3分だけ残して", {"range": ("keep", 120, 180), "target": None}),
    ("B", "language", "es", "hazlo de menos de un minuto", {"target": 60, "bound": "at_most"}),
    ("B", "language", "ja", "30秒短くして", {"change": -30, "target": None}),
    (
        "B",
        "language",
        "de",
        "schneide 1:00 bis 1:30 raus",
        {"range": ("cut", 60, 90), "target": None},
    ),
    ("B", "language", "de", "entferne die langen Pausen", {"pauses": "dead_air", "remove": False}),
    ("B", "language", "de", "benenne die Clips um", {"rename": True}),
    (
        "B",
        "language",
        "fr",
        "fais une vidéo d'une minute et demie maximum",
        {"target": 90, "bound": "at_most"},
    ),
    (
        "B",
        "language",
        "pt",
        "deixa o primeiro clipe com 20 segundos e o vídeo todo com 2 minutos",
        {"clip": 20, "target": 120},
    ),
    ("B", "language", "it", "non rimuovere l'intro", {"remove": False}),
    ("B", "language", "zh", "把视频剪到90秒以内", {"target": 90, "bound": "at_most"}),
    (
        "H",
        "negation",
        "en",
        "please don't delete any clips, just make it tighter",
        {"remove": False, "clear": False},
    ),
    (
        "H",
        "negation",
        "en",
        "leave the intro alone and drop the last clip",
        {"remove": True, "clear": False},
    ),
    ("H", "negation", "en", "no need to start from scratch", {"clear": False}),
    (
        "H",
        "negation",
        "en",
        "don't make it longer than a minute",
        {"target": 60, "bound": "at_most"},
    ),
    (
        "H",
        "negation",
        "en",
        "skip the pause removal, just reorder by score",
        {"pauses": "none", "remove": False},
    ),
    ("H", "negation", "de", "nicht kürzer als 40 Sekunden", {"target": 40, "bound": "at_least"}),
    ("H", "negation", "fr", "ne supprime aucun clip", {"remove": False, "clear": False}),
    (
        "H",
        "scope",
        "en",
        "the second clip should be 12 seconds, the full edit 90 seconds",
        {"clip": 12, "target": 90},
    ),
    (
        "H",
        "scope",
        "en",
        "right now it's 3 minutes; get rid of the clip at 1:20",
        {"target": None, "remove": True},
    ),
    (
        "H",
        "scope",
        "en",
        "only keep from 1:05 to 1:45",
        {"range": ("keep", 65, 105), "target": None},
    ),
    (
        "H",
        "scope",
        "en",
        "delete the section between 0:20 and 0:35",
        {"range": ("cut", 20, 35), "target": None, "remove": False},
    ),
    (
        "H",
        "scope",
        "en",
        "lose the opening 30 seconds",
        {"change": -30, "change_from": "start", "target": None, "remove": False},
    ),
    ("H", "scope", "en", "aim for somewhere around 2-3 min", {"window": (120, 180), "range": None}),
    ("H", "scope", "en", "give every clip 7 seconds max", {"clip": 7, "target": None}),
    ("H", "numbers", "en", "a 75 second cut please", {"target": 75}),
    ("H", "numbers", "en", "three and a half minutes", {"target": 210}),
    ("H", "numbers", "en", "no more than 2:30", {"target": 150, "bound": "at_most"}),
    ("H", "numbers", "en", "a minute at minimum", {"target": 60, "bound": "at_least"}),
    ("H", "numbers", "en", "bump it up by 15 seconds", {"change": 15, "target": None}),
    (
        "H",
        "numbers",
        "en",
        "take 25 s off the end",
        {"change": -25, "change_from": "end", "target": None},
    ),
    ("H", "numbers", "en", "precisely two minutes", {"target": 120, "bound": "exactly"}),
    ("H", "numbers", "en", "2min 45sec", {"target": 165}),
    ("H", "ops", "en", "kill the silent gaps", {"pauses": "dead_air", "remove": False}),
    ("H", "ops", "en", "jump-cut the whole thing", {"pauses": "every_pause"}),
    ("H", "ops", "en", "export it as a youtube short", {"output": True, "settings": None}),
    ("H", "ops", "en", "give each clip a proper name", {"rename": True}),
    ("H", "ops", "en", "how does the ranking work?", {"advice": True}),
    (
        "H",
        "ops",
        "en",
        "could you swap clip 4 for something funnier?",
        {"remove": True, "advice": False},
    ),
    ("H", "ops", "en", "wipe everything and rebuild it", {"clear": True}),
    (
        "H",
        "ops",
        "en",
        "add a fade between the clips",
        {"output": True, "remove": False, "settings": ("transition",), "adds": False},
    ),
    ("H", "language", "de", "mach es eine Minute kürzer", {"change": -60, "target": None}),
    (
        "H",
        "language",
        "es",
        "deja solo de 1:00 a 2:00",
        {"range": ("keep", 60, 120), "target": None},
    ),
    ("H", "language", "fr", "coupe de 0:40 à 0:55", {"range": ("cut", 40, 55), "target": None}),
    ("H", "language", "it", "fai ogni clip di 3 secondi", {"clip": 3, "target": None}),
    ("H", "language", "nl", "maak het precies 60 seconden", {"target": 60, "bound": "exactly"}),
    ("H", "language", "pt", "remova as pausas", {"pauses": "dead_air", "remove": False}),
    (
        "H",
        "language",
        "ja",
        "字幕を付けて縦長にして",
        {"output": True, "settings": ("captions", "vertical")},
    ),
    (
        "H",
        "language",
        "zh",
        "把最后20秒删掉",
        {"change": -20, "change_from": "end", "target": None},
    ),
    ("H", "language", "pt", "renomeie os clipes", {"rename": True}),
    ("H", "language", "de", "maximal anderthalb Minuten", {"target": 90, "bound": "at_most"}),
    ("H", "language", "es", "hazlo 20 segundos más largo", {"change": 20, "target": None}),
    (
        "H",
        "language",
        "de",
        "mach es hochkant mit Untertiteln",
        {"output": True, "settings": ("captions", "vertical")},
    ),
    (
        "H",
        "language",
        "nl",
        "verwijder de clip op 2:10",
        {"remove": True, "target": None, "range": None},
    ),
    ("H", "language", "it", "non ricominciare da capo", {"clear": False}),
    # F: the examples of the regex fallback's open issues; the model reads them, and the regexes
    # only switch a flag on beside its reading (#1749). A length stated, not asked (#1749):
    (
        "F",
        "scope",
        "en",
        "it's 3 minutes long now, make the last clip 10 s",
        {"target": None, "clip": 10},
    ),
    (
        "F",
        "scope",
        "de",
        "das Video ist 2 Minuten lang, mach den ersten Clip 30 Sekunden",
        {"target": None, "clip": 30},
    ),
    # ... a clip's length and the whole video's together (#1740)
    (
        "F",
        "scope",
        "en",
        "make the first clip 30 seconds, 2 minutes in total",
        {"clip": 30, "target": 120},
    ),
    # ... a change, a window and a share (#1827)
    ("F", "numbers", "en", "make it 30 seconds less", {"change": -30, "target": None}),
    ("F", "scope", "en", "make it 2 to 3 minutes long", {"window": (120, 180), "range": None}),
    ("F", "scope", "en", "make it between 2 and 3 minutes", {"window": (120, 180)}),
    ("F", "numbers", "en", "make it half as long", {"factor": 0.5, "target": None}),
    # ... time taken off: negated, inside a part, an edge after the length (#1839)
    (
        "F",
        "negation",
        "en",
        "don't trim the first 5 minutes",
        {"change": None, "trims": False, "remove": False},
    ),
    ("F", "scope", "en", "tighten the first 5 minutes", {"change": None, "remove": False}),
    (
        "F",
        "scope",
        "en",
        "keep the first 5 minutes and trim the rest",
        {"range": ("keep", 0, 300), "target": None, "remove": False},
    ),
    (
        "F",
        "numbers",
        "en",
        "trim 10 s off the end",
        {"change": -10, "change_from": "end", "target": None},
    ),
    (
        "F",
        "scope",
        "en",
        "drop the first 10 seconds",
        {"change": -10, "change_from": "start", "remove": False},
    ),
    # ... a length with "only" names no part (#1807)
    (
        "F",
        "scope",
        "en",
        "keep it only 2-3 minutes",
        {"window": (120, 180), "range": None, "part": False},
    ),
    # ... a range cut out is no removal of clips (#1462)
    (
        "F",
        "scope",
        "en",
        "remove the part from 0:50 to 1:20",
        {"range": ("cut", 50, 80), "remove": False, "trims": True},
    ),
    (
        "F",
        "scope",
        "es",
        "quita la parte de 0:50 a 1:20",
        {"range": ("cut", 50, 80), "remove": False},
    ),
    # ... a removal beside a range: the range veto holds the removal back (measured, #1998)
    (
        "F",
        "scope",
        "en",
        "remove clip 2 and cut 1:00 to 1:30",
        {"range": ("cut", 60, 90), "remove": True},
    ),
    # A: an add asked or not, read by the model past the English words (#1855, #1857): a negated
    # ask is no add, a question why it is missing is one. The first four rows are the test
    # messages of contributor jay23606's PR #1856; thanks to him for them
    ("A", "negation", "en", "make it shorter, I didn't ask you to add clips", {"adds": False}),
    ("A", "negation", "en", "make it shorter, you shouldn't add more clips", {"adds": False}),
    ("A", "negation", "en", "make it shorter, why didn't you add the goal", {"adds": True}),
    ("A", "negation", "en", "make it shorter, why you didn't add the goal", {"adds": True}),
    ("A", "negation", "en", "you did not add the goal", {"adds": True}),
    ("A", "negation", "en", "the goal did not show so add it", {"adds": True}),
    ("A", "negation", "en", "why did you not add the goal", {"adds": True}),
    ("A", "negation", "en", "I wasn't asking you to add clips", {"adds": False}),
    ("A", "negation", "en", "I haven't asked you to add clips", {"adds": False}),
    ("A", "negation", "en", "I didn't ask you to add or insert clips", {"adds": False}),
    ("A", "negation", "es", "hazlo más corto, no te pedí añadir clips", {"adds": False}),
    ("A", "negation", "en", "you added too many clips, make it shorter", {"adds": False}),
    # ... a swap, a replace or a clip put back is an add (the longer check's risk, #1855)
    ("A", "swap", "en", "swap m3 for the goal and make it a bit shorter", {"adds": True}),
    ("A", "swap", "en", "replace the second clip with the laugh", {"adds": True}),
    ("A", "swap", "en", "make it shorter but put the laugh back in", {"adds": True}),
    ("A", "swap", "en", "make it shorter, then bring in another joke", {"adds": True}),
    ("A", "swap", "en", "make it shorter and include the goal", {"adds": True}),
    ("A", "swap", "de", "mach es kürzer, aber nimm das Tor wieder rein", {"adds": True}),
    ("A", "swap", "fr", "rends-la plus courte et ajoute le but", {"adds": True}),
    ("A", "swap", "es", "cambia el clip 2 por la caída", {"adds": True}),
    # ... only some of the clips kept is no add (the half-removed guard)
    (
        "A",
        "kept",
        "en",
        "make it shorter and only include the best kills",
        {"adds": False, "keeps": True},
    ),
    ("A", "kept", "en", "keep only the kills", {"keeps": True, "adds": False}),
    ("A", "kept", "en", "only keep the dialogue clips", {"keeps": True, "adds": False}),
    ("A", "kept", "de", "behalte nur die Kills", {"keeps": True, "adds": False}),
    ("A", "kept", "en", "add the goal", {"adds": True, "keeps": False}),
    # ... the export settings named, in any language; none for a platform or the settings whole
    (
        "A",
        "settings",
        "en",
        "turn off smart tails and cut it to 60 s",
        {"settings": ("smart_tail",)},
    ),
    (
        "A",
        "settings",
        "en",
        "vertical, and level the sound",
        {"settings": ("loudnorm", "vertical")},
    ),
    ("A", "settings", "en", "don't cut people off mid-sentence", {"settings": ("speech_aware",)}),
    ("A", "settings", "en", "export it for tiktok", {"settings": None}),
    ("A", "settings", "en", "vertical, and use the best export settings", {"settings": None}),
    ("A", "settings", "en", "move the crash first", {"settings": None}),
    # ... a word for what the footage shows names no setting (out-vertical-footage)
    ("A", "settings", "en", "keep the vertical drop", {"output": False, "settings": None}),
    ("A", "settings", "fr", "garde la chute verticale", {"output": False, "settings": None}),
    (
        "A",
        "settings",
        "en",
        "put the quiet sunset after the jump",
        {"output": False, "settings": None},
    ),
    (
        "A",
        "settings",
        "fr",
        "mets-la en vertical avec des sous-titres",
        {"settings": ("captions", "vertical")},
    ),
    ("A", "settings", "es", "sin transiciones, cortes directos", {"settings": ("transition",)}),
]


def _settings(named: Any) -> tuple[str, ...] | None:
    """The settings a reading names, sorted; None for none or every one (nothing left out)."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    if not named or set(named) >= set(intent_reader.SETTINGS):
        return None
    return tuple(sorted(named))


def roles(read: dict[str, Any]) -> dict[str, Any]:
    """An :class:`~cutpoint.assistant.intent.Intent` (as a dict) in the words of
    :data:`ROLE_FIELDS`."""
    cut = read["cut_seconds"]
    change = read["length_change"]
    if change is None and cut is not None:
        change = -cut
    span = None
    if read["keep_range"] is not None:
        span = ("keep", *read["keep_range"])
    elif read["cut_range"] is not None:
        span = ("cut", *read["cut_range"])
    high = read["max_seconds"]
    return {
        "target": read["target_seconds"],
        "window": (read["target_seconds"], high) if high is not None else None,
        "bound": read["length_bound"],
        "change": change,
        "change_from": read["cut_from"] or "any",
        "factor": read["change_factor"],
        "clip": read["clip_seconds"],
        "range": span,
        "pauses": "every_pause"
        if read["every_pause"]
        else "dead_air"
        if read["tightens"]
        else "none",
        "direction": "shorter" if read["shorter"] else "longer" if read["longer"] else "none",
        "adds": read["adds"],
        "keeps": read["keeps"],
        "settings": _settings(read["settings"]),
        "part": read["names_part"],
        "trims": read["trims_time"],
        "remove": read["remove"],
        "clear": read["clear"] or read["clear_model"],
        "advice": read["advice"],
        "dialogue": read["dialogue"],
        "output": read["output"],
        "rename": read["renames"],
        "edit": read["edit"],
        "mix": read["mix"],
        "color": read["color"],
    }


def _near(got: Any, want: float, tolerance: float) -> bool:
    return isinstance(got, int | float) and abs(float(got) - want) <= tolerance


def role_agrees(field: str, got: Any, want: Any) -> bool:
    """Whether the role ``got`` is the expected ``want``: a number within
    :data:`TARGET_TOLERANCE`, a target in a (lo, hi) span, a direction one of a tuple, a
    window's ends and a range's times within :data:`RANGE_TOLERANCE_S`; else equal."""
    if want is None or got is None:
        return got == want
    if field == "target" and isinstance(want, tuple):
        return isinstance(got, int | float) and want[0] <= got <= want[1]
    if field == "direction" and isinstance(want, tuple):
        return got in want
    if field in ("target", "change", "factor", "clip"):
        return _near(got, float(want), TARGET_TOLERANCE * abs(float(want)))
    if field == "window":
        return all(_near(g, w, RANGE_TOLERANCE_S) for g, w in zip(got, want, strict=True))
    if field == "range":
        return got[0] == want[0] and all(
            _near(g, w, RANGE_TOLERANCE_S) for g, w in zip(got[1:], want[1:], strict=True)
        )
    return got == want


@dataclass
class RoleRow:
    """One :data:`ROLE_CASES` message read three ways, in the words of :data:`ROLE_FIELDS`
    (``model`` None: no usable reading)."""

    set: str
    category: str
    language: str
    text: str
    want: dict[str, Any]
    regex: dict[str, Any]
    model: dict[str, Any] | None
    merged: dict[str, Any]
    seconds: float

    def right(self, reading: str) -> bool:
        """Whether ``reading`` (model, regex, merged) gets every field the row names."""
        got = getattr(self, reading)
        return got is not None and all(role_agrees(f, got[f], w) for f, w in self.want.items())


def read_roles(
    reader: Any, cases: list[tuple[str, str, str, str, dict[str, Any]]] = ROLE_CASES
) -> list[RoleRow]:
    """Each role case read by ``reader``, the regexes and the merge."""
    from cutpoint.assistant import intent  # noqa: PLC0415

    rows = []
    for name, category, language, text, want in cases:
        regex = intent.Intent.from_regex(text)
        t0 = time.monotonic()
        model = reader.read(text)
        took = time.monotonic() - t0
        merged = intent.merge(regex, model)
        rows.append(
            RoleRow(
                name,
                category,
                language,
                text,
                want,
                roles(asdict(regex)),
                None if model is None else roles(asdict(model)),
                roles(asdict(merged)),
                round(took, 2),
            )
        )
    return rows


def role_summary(rows: list[RoleRow]) -> dict[str, Any]:
    """Per role field, how many of the rows that name it each reading gets right; per set and
    category, how many rows each gets wholly right; the rows the merge gets wrong."""
    fields = {}
    for f in ROLE_FIELDS:
        named = [r for r in rows if f in r.want]
        if not named:
            continue
        fields[f] = {"rows": len(named)} | {
            reading: sum(
                getattr(r, reading) is not None
                and role_agrees(f, getattr(r, reading)[f], r.want[f])
                for r in named
            )
            for reading in ("model", "regex", "merged")
        }
    groups: dict[str, dict[str, int]] = {}
    for r in rows:
        for key in (
            r.set,
            f"{r.set}/{r.category}",
            f"{r.set}/{'en' if r.language == 'en' else 'other'}",
        ):
            group = groups.setdefault(key, {"rows": 0, "model": 0, "regex": 0, "merged": 0})
            group["rows"] += 1
            for reading in ("model", "regex", "merged"):
                group[reading] += r.right(reading)
    return {
        "fields": fields,
        "groups": groups,
        "wrong": [
            {
                "text": r.text,
                "fields": [f for f, w in r.want.items() if not role_agrees(f, r.merged[f], w)],
            }
            for r in rows
            if not r.right("merged")
        ],
    }


def print_roles(name: str, data: dict[str, Any]) -> None:
    print(f"\n{name}, roles:")
    print(f"  {'field':<15} {'rows':>5} {'model':>6} {'regex':>6} {'merged':>7}")
    for f, s in data["fields"].items():
        print(f"  {f:<15} {s['rows']:>5} {s['model']:>6} {s['regex']:>6} {s['merged']:>7}")
    print(f"  {'rows right':<15} {'rows':>5} {'model':>6} {'regex':>6} {'merged':>7}")
    for key, g in sorted(data["groups"].items()):
        print(f"  {key:<15} {g['rows']:>5} {g['model']:>6} {g['regex']:>6} {g['merged']:>7}")
    for w in data["wrong"]:
        print(f"  merge wrong: {w['text']!r}: {', '.join(w['fields'])}")


# -- the replay of recorded readings (no model call) ------------------------------------------
REPLAYED = ("regex", "model", "recorded", "merged")


def _tuple(value: Any) -> Any:
    """``value`` with a JSON list made a tuple again, as :data:`ROLE_CASES` writes spans."""
    return tuple(value) if isinstance(value, list) else value


def reply_of(read: dict[str, Any]) -> dict[str, Any]:
    """A reader reply that parses back to the recorded model reading ``read`` (in the words of
    :data:`ROLE_FIELDS`), for :func:`replay`. It names no subject: the recorded flags already
    hold what a subject changed. A reading recorded before ``adds``, ``keeps`` and ``settings``
    (#1855) leaves ``clips`` and ``settings`` out, so they are unread, as from a provider that
    drops a field: the regexes' stand there. A recorded reading holds setting names only, so
    each named one is replayed with its first value: the replay scores which settings were
    named, not their values."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    window, span, bound = read["window"], read["range"], read["bound"]
    named = set(read.get("settings") or ())
    none = intent_reader.NOT_NAMED
    clips = "kept" if read.get("keeps") else "add" if read.get("adds") else "none"
    reply = {
        "v": intent_reader.INTENT_VERSION,
        **intent_reader.EMPTY,
        "target_seconds": window[0] if window else read["target"],
        "max_seconds": window[1] if window else None,
        "length_bound": bound if bound in intent_reader.CHOICES["length_bound"] else "about",
        "change_seconds": read["change"],
        "change_from": read["change_from"],
        "change_factor": read["factor"],
        "clip_seconds": read["clip"],
        "range_action": span[0] if span else "none",
        "range_from": span[1] if span else None,
        "range_to": span[2] if span else None,
        "pauses": read["pauses"],
        "length_direction": read["direction"],
        **{flag: read[flag] for flag in intent_reader.FLAGS},
        "clips": clips,
        "settings": {
            k: next(v for v in values if v != none) if k in named else none
            for k, values in intent_reader.SETTING_VALUES.items()
        },
    }
    if "adds" not in read:
        del reply["clips"]
    if "settings" not in read:
        del reply["settings"]
    return reply


def replay(recorded: list[dict[str, Any]]) -> dict[str, Any]:
    """The role rows of ``--json`` runs (``role_rows``) scored again with this checkout, no model
    called: the regexes on the text, the recorded model reading through the reader's
    :func:`~cutpoint.assistant.intent_reader.parse` (:func:`reply_of`) and the
    :func:`~cutpoint.assistant.intent.merge` of the two. A row is scored on the fields of its
    :data:`ROLE_CASES` row (the recorded ones for a message no longer there).

    Per reading of :data:`REPLAYED` (``recorded``: the merge as the run recorded it; ``merged``:
    this checkout's), the rows it gets wholly right (a recorded reading on the roles it has);
    the messages this merge gets wrong, with how many rows; ``rebuilt_differs``, the rows whose model reading does not parse back as recorded
    (each one makes the replay less exact)."""
    from cutpoint.assistant import intent, intent_reader  # noqa: PLC0415

    wants = {c[3]: c[4] for c in ROLE_CASES}
    right: dict[str, int] = dict.fromkeys(REPLAYED, 0)
    wrong: dict[str, int] = {}
    differs = 0
    for row in recorded:
        want = wants.get(row["text"]) or {f: _tuple(w) for f, w in row["want"].items()}
        regex = intent.Intent.from_regex(row["text"])
        model = None
        if row["model"] is not None:
            model = intent_reader.parse(reply_of(row["model"]))
            back = None if model is None else roles(asdict(model))
            if back is None or any(
                back[f] != _tuple(v) for f, v in row["model"].items() if f in back
            ):
                differs += 1
        reads = {
            "regex": roles(asdict(regex)),
            "model": row["model"],
            "recorded": row["merged"],
            "merged": roles(asdict(intent.merge(regex, model))),
        }
        for name, got in reads.items():
            # a run recorded before a role was scored (adds, keeps, settings: #1855) is not
            # scored on it; this checkout's readings always are
            ok = got is not None and all(
                role_agrees(f, _tuple(got.get(f)), w)
                for f, w in want.items()
                if f in got or name in ("regex", "merged")
            )
            right[name] += ok
            if name == "merged" and not ok:
                wrong[row["text"]] = wrong.get(row["text"], 0) + 1
    return {
        "rows": len(recorded),
        "right": right,
        "wrong": dict(sorted(wrong.items(), key=lambda kv: -kv[1])),
        "rebuilt_differs": differs,
    }


def print_replay(name: str, data: dict[str, Any]) -> None:
    n = data["rows"] or 1
    print(f"\n{name}, replayed: {data['rows']} recorded rows")
    labels = {
        "regex": "regexes alone",
        "model": "model alone",
        "recorded": "merge as recorded",
        "merged": "merge (this checkout)",
    }
    for key, label in labels.items():
        got = data["right"][key]
        print(f"  {label:<22} {got:>4}/{data['rows']} ({got / n:.1%})")
    print(f"  model readings not rebuilt exactly: {data['rebuilt_differs']}")
    for text, runs in data["wrong"].items():
        print(f"  merge wrong ({runs}x): {text!r}")


def load_recorded(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    """The role rows of ``--json`` files, per model, all files together."""
    rows: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        for name, data in json.loads(path.read_text("utf-8")).items():
            rows.setdefault(name, []).extend(data["role_rows"])
    return rows


def expected(fields: dict[str, Any]) -> dict[str, Any]:
    """Every field of a case: null and false where it names none."""
    out: dict[str, Any] = {
        "target_seconds": None,
        "length_bound": "about",
        **dict.fromkeys(FIELDS[2:], False),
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
    ap.add_argument(
        "--replay", nargs="+", type=Path, metavar="JSON", help="score recorded runs, no model"
    )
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
    if args.replay:
        for name, recorded in load_recorded(args.replay).items():
            print_replay(name, replay(recorded))
        return 0
    if not (args.local or args.chat):
        ap.error("give --local, --chat, both, or --replay")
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
        reader = IntentReader(provider)
        rows = read_all(reader)
        data = summary(rows)
        print_summary(name, data)
        role_rows = read_roles(reader)
        role_data = role_summary(role_rows)
        print_roles(name, role_data)
        out[name] = {
            "summary": data,
            "rows": [asdict(r) for r in rows],
            "roles": role_data,
            "role_rows": [asdict(r) for r in role_rows],
        }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", "utf-8")
        logger.info("Wrote %s", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
