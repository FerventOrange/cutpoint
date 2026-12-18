"""AI Chat's English-only intent readers (:mod:`cutpoint.assistant.intent`), one table per
function: the length a message asks for, the lengths a proposal's summary claims or names, a
reply that promises a lookup, and a message that asks for a mix of kinds or for dialogue.

Tests that read them through a turn stay with that behaviour (``test_assistant_length``,
``test_assistant_promise``, ``test_assistant_pacing``, ``test_assistant_routes``).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from assistant_helpers import CLAIMS, TURN
from cutpoint.assistant import intent, session
from cutpoint.assistant.amounts import tolerance

# -- the length the user asks for ---------------------------------------------------------------


# One row per branch of ``intent.target_seconds``: each cue before or after a length, a clock
# time, minutes with seconds, a count word, and each way a length is a clip's, a change or a place.
TARGETS = [
    # a cue before the length
    ("get it to 4 minutes", 240),
    ("cut it to 90 s", 90),
    ("aim for 2 minutes", 120),
    ("target of 150 s", 150),
    ("total of 240 s", 240),
    ("~4 min of beauty shots", 240),
    ("about two minutes of skiing", 120),
    ("make it a minute and 4 s", 64),
    ("about 2 minutes and 15 seconds", 135),
    ("make it 4 min 30 s", 270),
    ("the video should be 2.5 minutes", 150),
    ("extend m3 to 60 s, make the video 4 minutes", 240),
    ("clips around 2 minutes", 120),
    ("make it about 4 minutes more or less", 240),
    ("cut it down to 2 minutes", 120),
    ("cut down to 90 s", 90),
    ("trim it down to 100 seconds", 100),
    ("trim to 3 min", 180),
    ("bring it down to two minutes", 120),
    ("shorten it to 45 seconds", 45),
    ("shorten to 1 min", 60),
    # a cue after the length
    ("a 90 second reel", 90),
    ("a 4 minute long montage", 240),
    ("one minute overall", 60),
    ("remove m3, about 2 min total", 120),
    # a clock time
    ("make it 1:30", 90),
    ("keep it to 1:30", 90),
    ("make the video 3:30", 210),
    ("1:30 total", 90),
    ("cut it down to 1:30", 90),
    ("trim it to 1:30", 90),
    ("shorten to 1:30", 90),
    ("bring it down to 2:15", 135),
    # a length per clip first, then the sequence's
    ("tighten every clip and aim for a 2 minute montage", 120),
    ("shorten every clip so the video is about 2 min", 120),
    ("trim each clip, the whole thing under 2 minutes", 120),
    ("tighten every clip, total around 3 min", 180),
    ("cut each clip down and keep it under 90 seconds", 90),
    ("every moment about 6 s, cut to 90 s", 90),
    ("every clip around 5 s overall 2 min", 120),
    ("shorten each clip. under 2 minutes", 120),
    ("tighten each clip! around 3 min", 180),
    ("tighten each clip; around 3 min", 180),
    # a length per clip is none
    ("each of the highlights about 5 s", None),
    ("each edit about 4 s", None),
    ("make each highlight about 5 seconds", None),
    ("clip about 5 s", None),
    ("per clip: about 1 min", None),
    ("about 5 s each", None),
    ("about 1 min per clip", None),
    ("around 1 minute a clip", None),
    ("I want 10s clips", None),
    ("I want clips of about 5 seconds", None),
    ("make the clips about 5 s long", None),
    # nor is a change, a place, a moment's length or "as"
    ("need 30 s more", None),
    ("make it 5 min longer", None),
    ("extend the jump by about 10 s", None),
    ("extend m3 by 2 minutes", None),
    ("m3, make it 8 seconds", None),
    ("m3, cut it down to 8 s", None),
    ("cut m3 down to 8 s", None),
    ("shorten each clip to 5 s", None),
    ("cut it down by 2 minutes", None),
    ("remove the clip at 3 minutes", None),
    ("move the 2 minute clip", None),
    ("what happens at 1:30?", None),
    ("around 4:20", None),
    ("then cut to 4:20 where he falls", None),
    ("start at 1:30 then cut to 2:45", None),
    ("cut to 1:30", None),
    ("m3, trim it to 0:08", None),
    ("make it as short as possible", None),
]


@pytest.mark.parametrize(("text", "seconds"), TARGETS, ids=[text for text, _ in TARGETS])
def test_the_length_the_user_asks_for_is_read_from_the_message(
    text: str, seconds: float | None
) -> None:
    assert intent.target_seconds(text) == seconds


CLIP_LENGTHS = [  # #1369: a length of one named clip, or of each clip, is no target
    ("shorten the first clip to about 30 seconds", None, 30.0),
    ("make the second clip 10 seconds", None, 10.0),
    ("make clip 2 about 20 s long", None, 20.0),
    ("make each clip 3 seconds", None, 3.0),
    ("8 seconds per clip", None, 8.0),
    ("cut it to 2 minutes", 120.0, None),
    ("remove the last clip and make it 2 minutes", 120.0, None),
    ("trim the first clip and cut it to 90 s", 90.0, None),
    ("trim 2 s from each clip", None, None),
    ("make each clip 2 s longer", None, None),
    ("remove the 10 s clip", None, None),
    # a length in another clause, or with a word of the whole edit, is the video's, as on main
    ("add the next clip, target 3 minutes", 180.0, None),
    ("drop the last moment and trim to 60 s", 60.0, None),
    ("cut the opening clip, I want 90 s", 90.0, None),
    ("remove clip 3, then I need about 2 minutes", 120.0, None),
    ("start with the first moment, around 90 seconds overall", 90.0, None),
    ("remove the last clip, about 2 minutes total", 120.0, None),
    ("shorten the first clip to 30 s", None, 30.0),
    ("take out every pause, max 90 seconds", None, None),  # "every pause" names no clip
    ("trim every pause to 1 s", None, None),
]


@pytest.mark.parametrize(
    ("text", "target", "clip"), CLIP_LENGTHS, ids=[t for t, *_ in CLIP_LENGTHS]
)
def test_a_clip_length_is_read_apart_from_the_length_of_the_edit(
    text: str, target: float | None, clip: float | None
) -> None:
    read = intent.Intent.from_regex(text)
    assert (read.target_seconds, read.clip_seconds) == (target, clip)
    if clip is not None and "each" not in text and "per" not in text:
        assert intent.excludes_length(text)  # set aside for cut_seconds
    if target is not None:
        assert not intent.excludes_length(text)


def test_the_model_reading_of_a_clip_length_stands() -> None:
    """The model reads a clip's length as one (#1787); the regexes' is the fallback."""
    read = intent.Intent.from_regex("make the second clip 10 seconds")
    merged = intent.merge(read, intent.Intent(clip_seconds=10.0))
    assert (merged.target_seconds, merged.clip_seconds) == (None, 10.0)
    assert intent.merge(read, None).clip_seconds == 10.0
    both = intent.merge(read, intent.Intent(target_seconds=90.0, clip_seconds=10.0))
    assert (both.target_seconds, both.clip_seconds) == (90.0, 10.0)


def test_a_long_message_with_many_lengths_is_parsed_fast() -> None:
    text = "each clip about 5 s " * 1000 + "make it 2 min"
    # this thread's CPU time: other processes on a loaded machine do not count, a scan per
    # match over the whole message does
    start = time.thread_time()
    assert intent.target_seconds(text) == 120
    assert intent.target_seconds("about 5 s, " * 2000) == 5
    assert time.thread_time() - start < 2.0


def _fill(unit: str) -> str:
    """``unit`` repeated to the longest message the chat accepts."""
    return (unit * (session.MAX_TEXT // len(unit) + 1))[: session.MAX_TEXT]


# The slowest kinds of message for the regexes, at the longest the chat accepts (#1408)
WORST_MESSAGES = {
    "many lengths, then pauses": _fill("1 s ")[:-6] + "pauses",
    "a number, spaces, a unit": "3" + " " * (session.MAX_TEXT - 2) + "s",
    "a number and spaces": "3" + " " * (session.MAX_TEXT - 1),
    "a cue and spaces": "about" + " " * (session.MAX_TEXT - 6) + "x",
    "lengths on lines": _fill("5 s\n"),
    "lengths of a moment": _fill("trim m3 by 5 s, "),
    "lengths of each clip": _fill("each clip about 5 s "),
    "clips and cues": _fill("clips about 5 s "),
    "clips and clock times": _fill("clip 3 at 1:30 "),
    "moment ids": _fill("m3 "),
    "digits": "1" * session.MAX_TEXT,
    "no numbers": _fill("please remove the long pauses from the funny clips and tighten it "),
}


@pytest.mark.parametrize("text", WORST_MESSAGES.values(), ids=WORST_MESSAGES)
def test_the_longest_message_is_read_in_well_under_a_second(text: str) -> None:
    assert len(text) == session.MAX_TEXT
    # A read takes up to ~45 ms here and ~110 ms on a Windows runner, where ``thread_time`` also
    # ticks in 15.6 ms steps. The bound is a quarter second: runaway backtracking takes seconds
    # and more. Time a batch of reads (each from a cleared cache, as the reads of one message
    # share it) and divide, so the tick is small next to the bound.
    reads = 10
    took = []
    for _ in range(3):  # the best of three: this thread's CPU time, as above
        start = time.thread_time()
        for _ in range(reads):
            intent._set_aside.cache_clear()
            intent.Intent.from_regex(text)
        took.append((time.thread_time() - start) / reads)
    assert min(took) < 0.25


# -- the length a proposal's summary claims -----------------------------------------------------


@pytest.mark.parametrize(
    ("summary", "claimed"),
    [(summary, claimed) for summary, claimed, _ in CLAIMS],
    ids=[summary for summary, *_ in CLAIMS],
)
def test_a_length_claim_in_a_summary_is_read(summary: str, claimed: float | None) -> None:
    assert intent.claimed_seconds(summary) == claimed


# One row per kind of length ``intent.named_seconds`` reads: lengths tied to a cue or not, a clock
# time, the length before a change (left out) and a summary with none.
NAMED = [
    ("Added the laugh; now 90 s, after 24 s.", [90.0, 24.0]),
    ("It now runs 1:30.", [90.0]),
    ("Took it from 34 s to 60 s.", [60.0]),
    ("Now 4 min 30 s overall.", [270.0]),
    ("Moved the laugh to the start.", []),
]


@pytest.mark.parametrize(("summary", "seconds"), NAMED, ids=[summary for summary, _ in NAMED])
def test_every_length_a_summary_names_is_read(summary: str, seconds: list[float]) -> None:
    assert intent.named_seconds(summary) == seconds


# -- a reply that promises a lookup -------------------------------------------------------------


# One row per branch of ``intent.promises``: each lookup verb form, a gerund, a moment asked
# for, a trailing colon; and each way a reply that looks like one answers, offers or asks instead.
PROMISES = [
    ("Searching now.", True),
    ("Checking the transcript...", True),
    ("Looking for the rest…", True),
    ("Let's search for each one.", True),
    ("I need to search for each.", True),
    ("Let me do that.", True),
    ("Okay, I'm going to check the transcript", True),
    ("I'm gonna look at the jump again", True),
    ("I'll look for the other words next.", True),
    ("Done with the first. I\N{RIGHT SINGLE QUOTATION MARK}ll search for the rest.", True),
    ("Let me check the moment at 12:30.", True),
    ("Let me check if she says it.", True),
    ("Let me check for the other terms: grifter, loser, and curse words.", True),
    ("Here are the hits:", True),
    ("Give me a moment.", True),
    ("Just a sec.", True),
    ("One moment.", True),
    # an answer, an offer, a question or another verb is none
    ("Looking at the transcript, she never says 'grifter'.", False),
    ("A moment later, she laughs.", False),
    ("Let's look at it another way: the jump is the best part.", False),
    ("Let me check: nothing there.", False),
    ("Let me check: no hits.", False),
    ("I'll try to keep it under 60 s next time.", False),
    ("I'll find a better transition if the fade feels off.", False),
    ("I'll check later.", False),
    ("Let me know if you want more.", False),
    ("Should I search for more?", False),
    ("Let's call it a draw.", False),
    ("I'll get back to you", False),
]


@pytest.mark.parametrize(("text", "promise"), PROMISES, ids=[text for text, _ in PROMISES])
def test_a_reply_is_a_promise_only_when_it_ends_on_a_lookup_still_to_make(
    text: str, promise: bool
) -> None:
    assert intent.promises(text) is promise


# -- a mix of kinds and dialogue ----------------------------------------------------------------


# A mix of kinds is the intent reader's alone (#1478): no English wording sets it, so "the
# occasional stutter" or "occasionally the audio cuts out" never spreads the sequence, and a mix
# the model reads ("mix in some quiet moments") does.
NO_REGEX_MIX = [
    TURN,
    "a good mix of skiing and views",
    "mix in some quiet moments",
    "the audio occasionally cuts out",
    "the occasional stutter in clip 4",
]


@pytest.mark.parametrize("text", NO_REGEX_MIX)
def test_only_the_model_reads_a_mix(text: str) -> None:
    regex = intent.Intent.from_regex(text)
    assert regex.mix is False
    assert intent.merge(regex, None).mix is False
    assert intent.merge(regex, intent.Intent(mix=False)).mix is False
    assert intent.merge(regex, intent.Intent(mix=True)).mix is True


# One row per branch of ``intent.names_dialogue``: each dialogue word, a negation before it, and
# "talk" or "chat" that is not a kind of moment.
DIALOGUE = [
    (TURN, True),
    ("some banter", True),
    ("add talking moments", True),
    ("some talk between the runs", True),
    ("not too long, with dialogue to break up the runs", True),
    ("the commentary", True),
    ("a conversation", True),
    ("chat clips", True),
    ("no music. add some dialogue", True),
    ("a funny moment", False),
    ("no dialogue, break up the skiing", False),
    ("why no dialogue?", True),  # a "why" question asks for it (#1750)
    ("never add banter", False),
    ("without any commentary", False),
    ("the talker is wrong", False),
    ("let's talk about the order", False),
]


@pytest.mark.parametrize(("text", "named"), DIALOGUE, ids=[text for text, _ in DIALOGUE])
def test_dialogue_is_named_by_its_words(text: str, named: bool) -> None:
    assert intent.names_dialogue(text) is named


# -- the whole intent of a message ----------------------------------------------------------------

ALL_SETTINGS = ("captions", "loudnorm", "smart_tail", "speech_aware", "transition", "vertical")
INTENTS = [
    ("make it 4 minutes", {"target_seconds": 240, "edit": True}),
    (
        "make each clip 10 s",
        {
            "edit": True,
            "trim_excluded": True,
            "clip_seconds": 10.0,
        },
    ),  # a clip's, not the video's
    (
        "what would you trim?",
        {
            "advice": True,
            "asks": True,
            "edit": True,
            "question": True,
            "trim_excluded": True,
            "trims_time": True,
        },
    ),
    ("remove the intro", {"edit": True, "remove": True}),
    ("start over", {"remove": True, "clear": True}),
    # mix: the model's
    ("add an occasional funny moment to break up the action", {"edit": True, "adds": True}),
    ("add some banter", {"edit": True, "dialogue": True, "adds": True}),
    ("hello there", {}),
    (
        "ok like that?",
        {
            "advice": True,
            "advice_default": True,
            "question": True,
            "asks": True,
            # "ok" leaves any export setting to the model: every one named (#1855)
            "settings": ALL_SETTINGS,
        },
    ),  # only the question mark
    # an export setting is an edit (#1385)
    ("turn on captions", {"edit": True, "output": True, "settings": ("captions",)}),
]


# -- a clear said not to be wanted (#1368) -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "clear"),
    [
        ("start over", True),
        ("clear the sequence", True),
        ("start over with only the dialogue bits", True),
        ("I said no to the crash, so start over", True),  # the "no" is in another clause
        ("don't start over, which clip is the best one", False),
        ("I do not want to start over. Is clip 2 too long", False),
        ("please do not remove all clips", False),
        ("no need to start over", False),
        ("never clear the timeline", False),
        ("why don't we start over?", True),  # a suggestion, not a refusal
    ],
)
def test_a_negated_clear_reads_no_clear(text: str, clear: bool) -> None:
    assert intent.wants_clear(text) is clear
    assert intent.Intent.from_regex(text).clear is clear


@pytest.mark.parametrize(
    ("text", "remove"),
    [
        ("begin again", True),
        ("empty the sequence", True),
        ("no need to begin again", False),  # only the clear pattern matches: negated
        ("don't empty the sequence", False),
        ("I do not want to start fresh", False),
        ("don't remove the intro", False),  # #1750
        ("please do not remove all clips", False),
        ("never clear the timeline", False),
        ("don't start over", False),
        ("I do not want to start over", False),
        ("don't remove the intro, remove the outro", True),  # the "don't" is in another clause
        ("remove the intro", True),
        ("why not remove the last clip", True),  # a suggestion, not a refusal
        ("why don't you remove clip 2", True),
        ("why don't we remove the intro?", True),
    ],
)
def test_a_negated_clear_unlocks_no_removal(text: str, remove: bool) -> None:
    assert intent.wants_removal(text) is remove
    assert intent.Intent.from_regex(text).remove is remove


# -- an export setting of the set_output op (#1385) -------------------------------------------------

OUTPUTS = [
    ("make it a vertical reel with captions", True),
    ("turn on captions", True),
    ("no subtitles please", True),  # negated: captions off is a setting too
    ("don't normalize the loudness", True),
    ("normalize the audio", True),
    ("use fade transitions between the clips", True),
    ("crossfades please", True),
    ("fade between the clips", True),
    ("export it 9:16 for TikTok", True),
    ("portrait for shorts", True),
    ("export it in portrait mode", True),
    ("turn off smart tails", True),
    ("turn off smart tail and cut it to 60 s", True),
    ("no speech-aware cuts", True),
    ("a 90 second reel", False),  # "reel" alone: a length rule reads it
    ("fade out at the end", False),
    ("the clip at 3:00", False),
    ("add the laugh", False),
    ("normalize the order", False),
    # footage words, not the export (review of #1414)
    ("add the clips with the big vertical drop", False),
    ("keep the vertical drop at the start", False),
    ("portrait of the dog", False),
    ("add the jump where he's in shorts", False),
    ("the transition between clip 2 and 3 is awkward, remove clip 3", False),
    ("smooth the transition into the crash", False),
    ("use cut transitions", True),
    ("no transitions, just hard cuts", True),
    ("crossfade between the clips", True),
    ("transitions between the clips as fades", True),
    ("make the transitions fades", True),
    ("add transitions", True),
    ("remove the transitions", True),
    ("drop all transitions", True),
    ("removed the transitions", True),
    ("dropped all transitions", True),
    ("the transitions to fades please", True),
    ("remove the transition between clip 2 and 3", False),
    ("drop the transition after the crash", False),
    ("the transition fades out too early", False),
    ("the transitions fade in nicely", False),
    ("keep the transitions as they are", False),
]


@pytest.mark.parametrize(("text", "named"), OUTPUTS, ids=[text for text, _ in OUTPUTS])
def test_an_export_setting_is_found_by_its_words(text: str, named: bool) -> None:
    assert intent.outputs(text) is named
    read = intent.Intent.from_regex(text)
    assert read.output is named and (read.edit or not named)


def test_either_reading_of_the_output_flag_sets_it() -> None:
    """An export ask in any language reaches the export rule (#1787); the model's false, or a
    reply that left the flag out, keeps the regexes'."""
    regex = intent.Intent.from_regex("turn on captions")
    assert intent.merge(regex, intent.Intent()).output is True
    assert intent.merge(regex, intent.Intent(unread=("output",))).output is True
    plain = intent.Intent.from_regex("maak het verticaal met ondertitels")  # invented
    assert plain.output is False
    assert intent.merge(plain, intent.Intent(output=True, edit=True)).output is True


def test_the_model_advice_does_not_count_against_a_setting_the_regexes_read() -> None:
    model = intent.Intent(advice=True, unread=("output",))
    for regex in (
        intent.Intent(output=True, edit=True),
        intent.Intent(color=True, edit=True),
    ):
        merged = intent.merge(regex, model)
        assert merged.advice is False
        assert merged.output is regex.output and merged.color is regex.color
    # a question the regexes read as advice stays advice, and so does a message with no setting
    asked = intent.Intent(output=True, advice=True)
    assert intent.merge(asked, model).advice is True
    assert intent.merge(intent.Intent(), model).advice is True
    # a color or export question in another language, or without an advice word, is the model's
    for msg in (
        "Ist die Farbe ok?",
        "would the colors look better graded?",
        "the footage looks washed out, thoughts?",
    ):
        assert intent.merge(intent.Intent.from_regex(msg), model).advice is True, msg
    plain = intent.Intent.from_regex("don't normalize the loudness")
    assert intent.merge(plain, model).advice is False


# -- a color change of the color op (#1410) --------------------------------------------------------

COLORS = [
    ("fix the colours", True),
    ("color grade it", True),
    ("colour-grade the clips", True),
    ("auto color at 70% strength", True),
    ("no colour correction", True),  # negated: color off is a change too
    ("turn the color off", True),
    ("the footage looks washed out", True),
    ("fix the washed-out look", True),
    ("boost the saturation", True),
    ("it's oversaturated", True),
    ("remove the green tint", True),
    ("fix the white balance", True),
    ("use underwater mode", True),
    ("grade the footage", True),
    ("regrade it", True),
    ("the footage looks dull", True),
    ("the footage is dull", True),
    ("the footage looks flat", True),
    ("the video looks dull", True),
    ("the colours look faded", True),
    ("can it look less washed out?", True),
    ("flat footage", True),
    ("the image is a bit faded", True),
    ("fix the grade", True),
    ("fix the blue cast", True),
    ("remove the colour cast", True),
    ("it's too blue", True),
    ("could you colour correct it?", True),
    ("could you boost the saturation?", True),
    # no color change of the op's
    ("add the colour commentary bit", False),
    ("keep the color-commentator part", False),
    ("the red team wins at 3:00", False),
    ("a colorful montage", False),
    ("add the clip with the coloured smoke", False),
    ("remove the dull moments", False),
    ("add the underwater clips", False),
    ("the climb with the steep grade", False),
    ("a top-grade montage", False),
    ("the distinct moment after the jump", False),
    ("make it brighter", False),
    ("apply my LUT", False),
    # a dull or flat edit is about its pace, not its color
    ("too flat, add more action", False),
    ("it's a bit flat in the middle, cut some", False),
    ("this edit looks flat", False),
    ("this edit looks dull", False),
    ("the montage is so dull", False),
    ("this clip looks dull, drop it", False),
    ("h004 looks dull, remove it", False),
    ("the intro looks dull", False),
    ("the highlights look dull", False),
    ("the reel looks a bit dull", False),
    ("the middle looks so dull, trim it", False),
    ("it looks a bit dull", False),  # no picture noun: the intent reader's color (#1478)
    ("the cast of the show", False),
    ("it's too warm", False),
    # the color nouns of other languages (#1410)
    ("Die Farben sind ausgewaschen, korrigier das bitte", True),
    ("bitte die Farbkorrektur ausschalten", True),
    ("der Farbton ist zu blau", True),
    ("les couleurs sont ternes, corrige-les", True),
    ("corrige la couleur", True),
    ("los colores están apagados", True),
    ("as cores estão desbotadas", True),
    ("de kleuren zijn vlak, herstel ze", True),
    ("de kleur is vlak", True),
    ("i colori sono spenti", True),
    ("動画の色がくすんでいるので直して", True),
    ("動画の色を明るくして", True),
    ("カラーを直して", True),
    ("色味を戻して", True),
    ("ein farbenfrohes Video", False),
    ("ein farbiges Intro", False),
    ("景色がきれい", False),
    ("景色を見せて", False),
    ("色々入れて", False),
    ("ajoute le commentaire", False),
    ("la couleur commentaire", False),
    ("add the core moment", False),
    ("the corner shot", False),
    ("the decor", False),
]


@pytest.mark.parametrize(("text", "asked"), COLORS, ids=[text for text, _ in COLORS])
def test_a_color_change_is_found_by_its_words(text: str, asked: bool) -> None:
    assert intent.colors(text) is asked
    read = intent.Intent.from_regex(text)
    assert read.color is asked and (read.edit or not asked)


COLOR_QUESTIONS = [
    ("could you colour correct it?", False),
    ("can you turn the colour off?", False),
    ("could you boost the saturation?", False),
    ("can it look less washed out?", False),
    # an advice word opens them: advice, so no color rule
    ("why are the colors off?", True),
    ("what does auto color do?", True),
]


@pytest.mark.parametrize(
    ("text", "advice"), COLOR_QUESTIONS, ids=[text for text, _ in COLOR_QUESTIONS]
)
def test_a_question_that_asks_for_a_color_change_is_no_advice(text: str, advice: bool) -> None:
    assert intent.asks_advice(text) is advice
    read = intent.Intent.from_regex(text)
    assert read.color and read.advice is advice


def test_a_color_ask_in_german_or_french_is_an_edit_with_no_advice() -> None:
    for text in (
        "Die Farben sind ausgewaschen, korrigier das bitte",
        "les couleurs sont ternes, corrige-les",
    ):
        read = intent.Intent.from_regex(text)
        assert read.color and read.edit and not read.advice
        assert intent.advice_by_default(text) is False


def test_full_width_and_arabic_sentence_ends_split_advice_and_promise_checks() -> None:
    """Full-width and Arabic sentence ends (U+3002, U+FF01, U+FF1F, U+061F) end a sentence as
    ``.!?`` do (#1554): the advice word of the last sentence and the lookup promise of the reply's
    last sentence are read from it, not from the whole message."""
    seps = ("\u3002", "\uff01", "\uff1f", "\u061f")  # full-width and Arabic sentence ends
    # _LAST_SENTENCE: the last sentence opens with an advice word, as in the ASCII form
    for sep in seps:
        assert intent.asks_advice(f"Let's start with the basics{sep}What is a style?") is True
    assert intent.asks_advice("Let's start with the basics: what is a style?") is True
    # _SENTENCES: the reply's last sentence is "Ok" (no lookup promised) or the lookup (promised)
    for sep in seps:
        assert intent.promises(f"Let me check the transcript{sep}Ok") is False
        assert intent.promises(f"Ok{sep}Let me check the transcript") is True
    # _CLAUSE, _SENTENCE and _PART: a length after a sentence end is the sequence's, not the
    # subject or change of the sentence before it
    for sep in seps:
        assert intent.claimed_seconds(f"The laugh is shorter{sep}Now 30 s") == 30.0  # _CLAUSE
        assert intent.claimed_seconds(f"Trimmed the jump{sep}Now 8 s") == 8.0  # _SENTENCE
        assert intent.claimed_seconds(f"Extended the jump{sep}Total 40 s") == 40.0  # _PART


def test_a_color_question_is_no_advice_by_default() -> None:
    assert intent.advice_by_default("can it look less washed out?") is False


def test_the_model_reading_sets_the_color_flag_and_never_clears_it() -> None:
    regex = intent.Intent.from_regex("fix the colours")
    assert intent.merge(regex, intent.Intent()).color is True
    vague = intent.Intent.from_regex("it looks a bit dull")  # no picture noun (#1478)
    assert vague.color is False
    assert intent.merge(vague, intent.Intent(edit=True, color=True)).color is True


# -- a request to take time off (#1354) ------------------------------------------------------------

TRIMS_TIME = [
    ("trim the first 5 minutes", True),
    ("shorten m3", True),
    ("shave a bit off the ending", True),
    ("tighten the middle", True),
    ("trim 30 seconds", True),
    ("cut 2 minutes from the intro", True),  # a bare cut, but a length taken off
    ("cut the first 2 minutes", True),
    ("cut the crash", False),  # a bare cut removes
    ("remove m3", False),
    ("make it 2 minutes", False),  # the video's length
    ("make it 30 s longer", False),  # a length set aside, but no cut verb
    ("make it 30 s shorter", True),
    ("take 30 seconds off the end", True),
    ("lose 2 minutes from the intro", True),
    ("skip the first 5 minutes", True),
    ("add 20 s to m3", False),
    ("start with the clip at 2:15", False),  # a moment's place
    # negated: no time off (#1839)
    ("please don't trim the first 4 minutes", False),
    ("never shorten it", False),
    ("do not cut the first 3 minutes", False),
    # a removal right before an edge of the video takes time off it (#1839)
    ("delete the opening 40 seconds", True),
    ("drop the last minute", True),
    ("don't delete the opening 40 seconds", False),
    # another removal besides the edge's: a removal, no time off (#1839)
    ("remove the first 5 minutes and drop the crowd shot", False),
    ("drop the last minute and delete the blurry shot", False),
    ("remove the first 2 minutes then remove the crowd shot", False),
    # any negating word before the verb: no time off, the model decides (#1839)
    ("I don't want to trim 30 s", False),
    ("I don't want to cut 30 s", False),
    ("no need to trim 30 s", False),
    ("don't trim or cut 30 s", False),
    ("don't trim or shorten it by 30 s", False),
    ("don\u2019t trim 30 s", False),
    ("dont trim 30 s", False),
    ("please do not just cut 30 s", False),
    ("you shouldn't trim the first 5 minutes", False),
    ("I wouldn't trim the first 5 minutes", False),
    ("I'd rather you didn't trim the first 5 minutes", False),
    ("I don't want you to ever trim the first 5 minutes", False),
    ("do not, under any circumstances, trim the first 5 minutes", False),
    ("no trimming the first 5 minutes", False),
    ("stop trimming the first 5 minutes", False),
    ("avoid trimming the first 5 minutes", False),
    ("without trimming the first 5 minutes", False),
    ("I don't want to remove the first 5 minutes", False),
    ("don't really want to drop the last minute", False),
    ("don\u2019t trim the first 5 minutes", False),
    ("don't trim the crowd shot, trim 20 s", False),
    ("don't move clips and trim 30 s", False),
    ("no transitions and trim 30 s", False),
    ("it's not great so trim 30 s", False),
    ("not too much - trim 30 s", False),
    ("don't change anything just trim 30 s", False),
    ("don't move clips just trim 30 s", False),
    ("I do not care just trim 30 s", False),
    ("don't fade instead trim 30 s", False),
    ("never mind trim 30 s", False),
    ("I don't mind if you trim 30 s", False),
    ("don't mind me trim 30 s", False),
    ("don't only trim 30 s", False),
    ("not only trim 30 s but tighten too", False),
    ("I wouldnt trim the first 5 minutes", False),
    ("I shouldnt trim 30 s", False),
    ("you didnt need to trim 30 s", False),
    ("we wont trim 30 s", False),
    ("I wouldnt remove the first 5 minutes", False),
    ("don`t trim 30 s", False),
    ("trim 30 s but don't touch the intro", True),  # a negation after the verb
]


@pytest.mark.parametrize(("text", "trims"), TRIMS_TIME, ids=[text for text, _ in TRIMS_TIME])
def test_a_request_to_take_time_off_is_read_and_a_bare_cut_is_not(text: str, trims: bool) -> None:
    assert intent.trims_time(text) is trims
    assert intent.Intent.from_regex(text).trims_time is trims


SHORTER = [
    ("a bit shorter", True),
    ("make it tighter", True),
    ("make the video a little shorter", True),
    ("make it slightly shorter", True),
    ("make it a little bit shorter", True),
    ("make it a tad shorter", True),
    ("it should be shorter", True),
    ("it needs to be shorter", True),
    ("can it be shorter", True),
    ("shorten it", True),
    ("trim it down", True),
    ("cut this down a little", True),
    ("make the intro shorter", False),  # a part, not the whole edit
    ("make it 30 s shorter", False),  # an amount: the change makes a target
    ("make it longer", False),
    ("don't make it shorter", False),  # negated
    ("no need to make it shorter", False),
    ("no need for it to be shorter", False),
    ("remove clips shorter than 2 s", False),  # a comparison
    ("no shorter than 2 minutes", False),
    ("shorter intro, longer outro", False),  # no direction for the whole edit
    ("use shorter clips", False),
    ("the shorter one", False),
    ("a tighter crop", False),
    ("tighter framing", False),  # opens the message, but a crop
    ("why is it shorter?", False),
    ('add the clip labelled "shorter version"', False),
]


@pytest.mark.parametrize(("text", "shorter"), SHORTER, ids=[text for text, _ in SHORTER])
def test_a_shorter_edit_asked_is_read_not_a_comparison_or_a_negated_one(
    text: str, shorter: bool
) -> None:
    """#1815: a turn that asks for a shorter edit may not get a longer one."""
    assert intent.asks_shorter(text) is shorter
    assert intent.Intent.from_regex(text).shorter is shorter
    # either sets it: a model's none never undoes the regexes' (#1833)
    assert intent.merge(intent.Intent.from_regex(text), intent.Intent()).shorter is shorter


CUT_SECONDS = [
    ("trim 30 seconds", 30),
    ("cut 2 minutes from the intro", 120),
    ("trim the first 5 minutes", 300),
    ("shorten it by 20 seconds", 20),
    ("trim 10 s off the end", 10),
    ("Shave 15 secs off", 15),
    ("trim each clip to 5 s", None),  # a clip's length
    ("trim 5 s from every clip", None),
    ("trim the 10 s clips", None),
    ("trim m3 by 10 s", None),  # one clip named
    ("shorten clip 3 by 4 seconds", None),
    ("trim 4 seconds off the second clip", None),
    ("cut 10 seconds from m3", None),
    ("trim the last clip by 5 seconds", None),
    ("trim the first clip by 5 seconds", None),
    ("trim 5 s off the end of m2", None),
    ("trim 2 seconds off the second clip", None),
    ("trim the clip at 3 minutes", None),  # a moment's place
    ("trim the clip at 3 minutes by 10 s", None),  # two lengths
    ("trim the jump at 1:30", None),  # a clock time
    ("trim it", None),  # no amount
    ("cut the crash", None),
    ("remove 30 seconds from the end", None),  # a removal
    ("cut it to 2 minutes", None),  # the video's length: a target
    ("make it 30 s longer", None),  # lengthens
    ("trim the intro and add 20 s of the jump", None),
    ("trim 30 seconds, don't remove any clips", 30.0),  # #1750: a negated removal
    # a negated trim takes nothing off (#1839)
    ("please don't trim 45 seconds", None),
    ("never cut 3 minutes from the opener", None),
    # any negating word before the verb: no cut, the model decides (#1839)
    ("I don't want to trim 30 s", None),
    ("I don't want to cut 30 s", None),
    ("no need to trim 30 s", None),
    ("don't trim or cut 30 s", None),
    ("don't trim or shorten it by 30 s", None),
    ("don\u2019t trim 30 s", None),
    ("dont trim 30 s", None),
    ("please do not just cut 30 s", None),
    ("don't trim the crowd shot, trim 20 s", None),
    ("don't move clips and trim 30 s", None),
    ("no transitions and trim 30 s", None),
    ("it's not great so trim 30 s", None),
    ("not too much - trim 30 s", None),
    ("don't change anything just trim 30 s", None),
    ("don't move clips just trim 30 s", None),
    ("I do not care just trim 30 s", None),
    ("don't fade instead trim 30 s", None),
    ("never mind trim 30 s", None),
    ("I don't mind if you trim 30 s", None),
    ("don't mind me trim 30 s", None),
    ("don't only trim 30 s", None),
    ("not only trim 30 s but tighten too", None),
    ("I shouldnt trim 30 s", None),
    ("you didnt need to trim 30 s", None),
    ("we wont trim 30 s", None),
    ("don`t trim 30 s", None),
    ("trim 30 s but don't touch the intro", 30.0),  # a negation after the verb
]


@pytest.mark.parametrize(("text", "want"), CUT_SECONDS, ids=[text for text, _ in CUT_SECONDS])
def test_the_time_a_message_asks_to_cut_is_read_only_from_one_plain_amount(
    text: str, want: float | None
) -> None:
    assert intent.cut_seconds(text) == want
    read = intent.Intent.from_regex(text)
    assert read.cut_seconds == want
    if want is not None:  # the model's cut stands; its removal does not count on a trim
        model = intent.Intent(cut_seconds=want, trims_time=True, edit=True, remove=True)
        merged = intent.merge(read, model)
        assert merged.cut_seconds == want
        assert merged.target_seconds is None and not merged.remove


# Where the regexes' cut comes off the edit, as the model reads change_from (#1830): the first or
# last N, or one minute or second with no number
CUT_EDGES = [
    ("trim the first 5 minutes", 300.0, "start"),
    ("cut the first 2 minutes", 120.0, "start"),
    # an edge after "shorten" or "tighten" is a part to shorten, no time off (#1839)
    ("shorten the opening 90 s", None, None),
    ("shorten the last minute", None, None),
    ("tighten the first 4 minutes", None, None),
    ("Trim the first minute", 60.0, "start"),
    ("trim the last 30 seconds", 30.0, "end"),
    ("trim just the last minute", 60.0, "end"),
    ("trim just the first 5 minutes", 300.0, "start"),
    ("shave the final 10 s", 10.0, "end"),
    ("trim the closing 20 seconds", 20.0, "end"),
    ("trim the last minute", 60.0, "end"),
    ("cut the last second", 1.0, "end"),
    ("don't cut anything else, trim the last minute", None, None),  # a negation before (#1839)
    ("trim 30 seconds", 30.0, None),  # no edge
    # an edge after the length (#1839); not of a part
    ("trim 10 s off the end", 10.0, "end"),
    ("cut 40 seconds off the beginning", 40.0, "start"),
    ("shave 12 s from the start", 12.0, "start"),
    ("trim 8 s off the end of the video", 8.0, "end"),
    ("trim 8 s off the end of the warmup", 8.0, None),
    ("cut 2 minutes from the intro", 120.0, None),
    ("trim 20 s from the start and the end", 20.0, None),  # both edges (#1839)
    ("trim 20 s from the start and from the end", 20.0, None),
    ("trim 20 s off the start and off the end", 20.0, None),
    ("trim 20 s from the start, and the end", 20.0, None),
    # an edge named after the first one: both (#1839)
    ("trim 20 s from the start and then also the end", 20.0, None),
    ("trim 20 s from the start as well as the end", 20.0, None),
    ("trim 20 s from the start and at the end", 20.0, None),
    ("trim 20 s from the start and the ending", 20.0, None),
    ("trim 20 s from the start and the very end", 20.0, None),
    ("trim 20 s off the start. Same for the end", 20.0, None),
    ("trim 30 s off the end? no, the start", 30.0, None),  # a correction
    ("trim the intro, not 30 s off the end", 30.0, None),  # the edge is refused
    ("I wouldnt trim the first 5 minutes", None, None),
    ("I wouldnt remove the first 5 minutes", None, None),
    ("trim 20 s from the start and then the end", 20.0, None),
    ("trim 20 s from the start, then from the end", 20.0, None),
    ("trim 20 s off the start and also the end", 20.0, None),
    # any negating word before the verb: no cut, no edge (#1839)
    ("you shouldn't trim the first 5 minutes", None, None),
    ("I wouldn't trim the first 5 minutes", None, None),
    ("I'd rather you didn't trim the first 5 minutes", None, None),
    ("I don't want you to ever trim the first 5 minutes", None, None),
    ("do not, under any circumstances, trim the first 5 minutes", None, None),
    ("no trimming the first 5 minutes", None, None),
    ("stop trimming the first 5 minutes", None, None),
    ("avoid trimming the first 5 minutes", None, None),
    ("without trimming the first 5 minutes", None, None),
    ("I don't want to remove the first 5 minutes", None, None),
    ("don't really want to drop the last minute", None, None),
    ("don\u2019t trim the first 5 minutes", None, None),
    ("the end is not good so trim 10 s off the end", None, None),
    ("don't move clips and trim the first 5 minutes", None, None),
    ("don't remove the first 5 minutes", None, None),
    ("trim the next 5 minutes", 300.0, None),  # no edge of the video
    ("trim the first 5 minutes and the last minute", 300.0, None),  # two edges
    ("don't trim the first 5 minutes", None, None),  # negated: no cut (#1839)
    ("please do not cut the last 40 seconds", None, None),
    ("don't trim the last minute", None, None),
    ("trim the last minutes", None, None),  # no number, no one minute
    ("trim the next minute", None, None),
    ("trim 30 s from the first 5 minutes", None, None),  # two lengths
    ("trim the first 5 minutes of each clip", None, None),  # each clip's
    ("trim the last minute of m3", None, None),  # one clip's
    ("trim the first clip by 5 s", None, None),
    ("move the last clip first", None, None),  # no trim
    ("make the first 5 minutes faster", None, None),
    ("make the last minute brighter", None, None),
    # a removal right before an edge of the video: time off that edge (#1839)
    ("remove the first 5 minutes", 300.0, "start"),
    ("drop the last minute", 60.0, "end"),
    ("delete the closing 45 seconds", 45.0, "end"),
    ("remove the first 4 minutes of the warmup", None, None),  # a part: a removal
    ("don't remove the first 4 minutes", None, None),
    ("remove the crowd shot and the last 30 seconds", None, None),  # no edge right after it
    # another removal besides the edge's: no cut (#1839)
    ("remove the first 5 minutes and drop the crowd shot", None, None),
    ("drop the last minute and delete the blurry shot", None, None),
    ("remove the first 2 minutes then remove the crowd shot", None, None),
    # a part of the video after the length: not the whole edit's edge; of the video is
    ("trim the last minute of the intro", None, None),
    ("trim the first 5 minutes of the interview", 300.0, None),
    ("trim the first 5 minutes of the second half", 300.0, None),
    ("cut the first 5 minutes out of the middle part", 300.0, None),
    ("trim the first 5 minutes of the video", 300.0, "start"),
    ("trim the last minute of my edit", 60.0, "end"),
    # the edge of another clause, a keep's ("and", "then" break the clause)
    ("keep the last minute, trim the rest", None, None),
    ("keep the first 5 minutes and trim the rest", 300.0, None),
    ("trim the first minute, then tighten the rest", None, None),  # the pauses' rule stands
    ("trim it down, the last 30 seconds drag", 30.0, None),  # no trim verb in its clause
    ("trim everything to keep the last 30 seconds", 30.0, None),  # a keep in its clause
    ("trim the intro and the last 30 seconds", 30.0, None),
    ("shorten the intro then the last 30 seconds", None, None),  # shorten's part (#1839)
    # more than one minute
    ("trim the last minute and a half", None, None),
    ("trim the first minute or two", None, None),
]


@pytest.mark.parametrize(("text", "seconds", "side"), CUT_EDGES, ids=[t for t, *_ in CUT_EDGES])
def test_the_edge_a_cut_comes_off_is_read_as_the_model_reads_change_from(
    text: str, seconds: float | None, side: str | None
) -> None:
    assert (intent.cut_seconds(text), intent.cut_edge(text)) == (seconds, side)
    read = intent.Intent.from_regex(text)
    assert (read.cut_seconds, read.cut_from) == (seconds, side)
    assert intent.merge(read, None) == read  # no reading: the regexes' stands


@pytest.mark.parametrize(
    ("model", "want"),
    [
        # the model read the change: its edge wins, also none ("any")
        (intent.Intent(cut_seconds=300.0, trims_time=True, edit=True), (300.0, None)),
        (
            intent.Intent(cut_seconds=60.0, cut_from="end", trims_time=True, edit=True),
            (60.0, "end"),
        ),
        # a reply that left the change out, or gave it as null: the regexes' cut and edge
        (intent.Intent(edit=True, unread=("change_from", "change_seconds")), (300.0, "start")),
    ],
)
def test_the_models_reading_of_the_cut_wins_over_the_regexes_edge(
    model: intent.Intent, want: tuple[float | None, str | None]
) -> None:
    merged = intent.merge(intent.Intent.from_regex("trim the first 5 minutes"), model)
    assert (merged.cut_seconds, merged.cut_from) == want


# The rule a turn gets from the regexes' reading alone, or with a model reply that gives no number
# (its change unread: the regexes' cut stands), #1839
CUT_TURNS = [
    ("don't trim the first 4 minutes", ""),  # negated: no cut and no cut rule
    ("tighten the first 4 minutes", "remove pauses"),  # the pause rule, no length
    ("shorten the first 4 minutes", "cut time:"),  # no amount
    ("remove the first 4 minutes", '"seconds": 240, "from": "start"'),
    ("trim 12 s off the end", '"seconds": 12, "from": "end"'),
]


@pytest.mark.parametrize(("text", "rule"), CUT_TURNS, ids=[t for t, _ in CUT_TURNS])
@pytest.mark.parametrize("numberless", [False, True], ids=["regex", "numberless-model"])
def test_a_negated_or_part_edge_gives_no_cut_and_an_edge_after_the_length_is_read(
    text: str, rule: str, numberless: bool
) -> None:
    from cutpoint.assistant import prompting  # noqa: PLC0415

    read = intent.Intent.from_regex(text)
    if numberless:  # a reply with no number and no pauses: the regexes' cut and pauses stand
        model = intent.Intent(edit=True, unread=("change_from", "change_seconds", "pauses"))
        read = intent.merge(read, model)
    got = prompting.cut_rule(read)
    assert rule in got if rule else got == ""
    # a removal of an edge stays a removal (#1839); tighten's edge is the pauses' part
    assert read.remove is text.startswith("remove")
    assert read.tightens is text.startswith("tighten")


@pytest.mark.parametrize(("msg", "want"), INTENTS)
def test_intent_from_regex(msg, want):
    assert intent.Intent.from_regex(msg) == intent.Intent(**want)


# -- a full-width or Arabic question mark ends a question too (#1549) --------------------------------


@pytest.mark.parametrize(
    ("text", "advice"),
    [
        ("can you keep only 0:30 to 1:00?", False),
        ("could you keep only 2:00 to 3:00?", False),
        ("should I keep only 0:30 to 1:00?", True),  # an advice word opens it
    ],
)
def test_a_question_that_asks_to_keep_a_range_is_no_advice(text: str, advice: bool) -> None:
    assert intent.asks_advice(text) is advice
    assert intent.Intent.from_regex(text).advice is advice


QUESTION_ENDS = ["\uff1f", "\u061f", "\uff1f  ", "\u061f\n"]


@pytest.mark.parametrize("end", QUESTION_ENDS)
def test_a_full_width_or_arabic_question_mark_ends_a_question(end: str) -> None:
    assert intent.ends_question("what would you trim" + end)
    assert not intent.ends_question("what would you trim.")
    assert intent.asks_advice("what would you trim" + end)
    assert intent.advice_by_default("ok like that" + end)
    read = intent.Intent.from_regex("ok like that" + end)
    assert read.question and read.advice and read.advice_default
    assert (
        session.Turn._asks_edit(
            SimpleNamespace(
                text="what would you trim" + end,
                intent=intent.Intent.from_regex("what would you trim" + end),
            )
        )
        is False
    )
    assert intent.promises("Now let me search for more beauty shots" + end) is False


@pytest.mark.parametrize(
    ("text", "asks"),
    [
        ("do any clips have a jump in them? and reorder it so it flows better", True),
        ("is m2 too long?", True),
        ("is m2 too long\uff1f", True),
        ("\u0647\u0644 \u0647\u0630\u0627 \u0637\u0648\u064a\u0644\u061f", True),
        ("trim the intro. is it too long?", True),
        ("m2\u6709\u8df3\u8dc3\u5417\uff1f\u628a\u5b83\u91cd\u65b0\u6392\u5e8f", True),
        (
            "m2 \u306b\u30b8\u30e3\u30f3\u30d7\u306f\u3042\u308b\uff1f\u4e26\u3079\u66ff\u3048\u3066",
            True,
        ),
        ("can you trim the intro?", False),
        ("Hey, could we move m2 to the end?", False),
        ("add the laugh, ok?", False),
        ("add the laugh, right?", False),
        ("reorder it so it flows better", False),
        ("is m2 too long", False),
    ],
)
def test_asks_reads_a_question_sentence_not_a_polite_request(text: str, asks: bool) -> None:
    assert intent.Intent.from_regex(text).asks is asks
    assert intent.merge(intent.Intent.from_regex(text), intent.Intent()).asks is asks


@pytest.mark.parametrize(
    "text",
    [
        "m3",
        "clip #3",
        "clip 3",
        *(
            f"the {word} clip"
            for word in (
                "first",
                "second",
                "third",
                "fourth",
                "fifth",
                "sixth",
                "seventh",
                "eighth",
                "ninth",
                "tenth",
                "last",
                "final",
                "opening",
                "closing",
                "next",
                "previous",
            )
        ),
        "the 1st moment",
        "the 22nd shot",
        "the 3rd segment",
        "the 4th clip",
    ],
)
def test_the_one_clip_hint_matches_every_clip_named(text: str) -> None:
    """_ONE_CLIP_HINT is a quick pre-check of _ONE_CLIP: every text it names a clip in has the
    hint too, so no length of one clip is read as the video's."""
    assert intent._ONE_CLIP.search(text)
    assert intent._ONE_CLIP_HINT.search(text)


# -- a change to the whole edit's length (#1787) -------------------------------------------------

LENGTH_CHANGES = [
    ("make it 30 s longer", 30),
    ("a minute shorter", -60),
    ("make it a minute shorter please", -60),
    ("half a minute longer", 30),
    ("half a minute shorter", -30),
    ("make it 1 minute and 30 seconds longer", 90),
    ("can you make the video 45 seconds longer?", 45),
    ("Make it 2 min shorter.", -120),
    ("I want the whole thing 20 s longer", 20),
    ("add 30 seconds", 30),
    ("add 30 s more", 30),
    ("add a minute to the end", 60),
    ("add 30 seconds of talk", 30),
    ("give it another 30 s", 30),
    ("extend it by 1 min and 30 s", 90),
    ("lengthen the video by 2 minutes", 120),
    ("make it 30 s longer, and remove m3", 30),  # the clip is in another clause
    ("make it longer by 30 s", 30),
    ("make it shorter by 30 s", -30),
    ("make it 30 seconds more", 30),
    ("add 30 more seconds", 30),
    ("30 extra seconds please", 30),
    ("add 30 s to the end of the video", 30),
    ("not 30 s longer, 30 s shorter", -30),  # the negated one is not read
    ("don't make it 30 s longer", None),
    ("make it 2 minutes more interesting", None),
    ("make it about 4 minutes more or less", None),  # a length
    ("make the laugh longer by 5 s", None),
    ("add 10 s more clips", None),
    # a change tied to a part of the video: about that part, no whole-edit change
    ("30 more seconds of clip 2", None),
    ("10 s more of the second clip", None),
    ("5 s longer for m3", None),
    ("make it 5 s longer at the end of each clip", None),
    ("10 more seconds before the crash", None),
    ("give me 30 more seconds of the crash", None),
    ("spend 30 more seconds on the crash", None),
    ("show 30 s more of the intro", None),
    ("add 30 s of the intro", None),
    ("make it 30 s longer than before", 30),  # the edit as it is: no place
    ("make it a minute shorter than it is now", -60),
    # how or when to make a whole-edit change: still one
    ("make it 30 s longer by adding more clips", 30),
    ("make it 30 s longer before posting", 30),
    ("make it 30 s longer with the best clips", 30),
    ("make it 30 s longer using the best moments", 30),
    ("add another minute", 60),
    ("add another 30 s", 30),
    # an added length at a clip or at a place by one
    ("add 5 s at the end of each clip", None),
    ("add 5 s before each clip", None),
    ("add 5 s to the end of m3", None),
    ("add 10 s to the start of the jump", None),
    ("add 3 s before the crash", None),
    ("add 2 seconds after the laugh", None),
    # one clip's or each clip's change
    ("make each clip 5 s longer", None),
    ("make m3 5 s longer", None),
    ("make clip 2 10 seconds longer", None),
    ("make the first clip 5 s longer", None),
    ("make the clips 5 s longer", None),
    ("the laugh should be 5 s longer", None),
    ("make this one 5 s longer", None),
    ("5 s longer each", None),
    ("remove m3 and make it 30 s longer", None),  # "it" may be m3
    ("add 5 s to each clip", None),
    ("add 5 s to m3", None),
    ("add 10 s to the laugh", None),
    ("add a minute-long clip", None),
    ("add 30 s clips", None),
    ("add a 30 s clip", None),
    ("extend m3 by 5 s", None),
    # a cut is cut_seconds', a length is the video's
    ("trim 30 seconds", None),
    ("shorten it by 20 s", None),
    ("make it 4 minutes", None),
    ("make it shorter", None),
]


@pytest.mark.parametrize(("text", "want"), LENGTH_CHANGES, ids=[text for text, _ in LENGTH_CHANGES])
def test_a_change_to_the_whole_edits_length_is_read_signed(text: str, want: float | None) -> None:
    assert intent.length_change(text) == want
    read = intent.Intent.from_regex(text)
    assert read.length_change == want
    if want is not None:
        assert read.target_seconds is None  # the turn sets it from the planned length


def test_a_length_of_the_video_wins_over_a_change() -> None:
    read = intent.Intent.from_regex("make it 4 minutes, so about 30 s longer")
    assert read.target_seconds == 240 and read.length_change is None


@pytest.mark.parametrize(
    ("change", "length", "target"),
    [(30, 249.5, 279.5), (-60, 249.5, 189.5), (30, 0.0, 30.0), (-60, 40.0, None)],
)
def test_a_change_becomes_about_the_planned_length_plus_it(
    change: float, length: float, target: float | None
) -> None:
    read = intent.Intent(edit=True, length_change=change).with_length(length)
    assert read.target_seconds == target
    assert read.length_bound == intent.ABOUT
    assert read.length_change == change  # kept for the window


def test_with_length_leaves_a_target_and_no_change_as_they_are() -> None:
    asked = intent.Intent(target_seconds=120, length_change=30)
    assert asked.with_length(249.5) is asked
    plain = intent.Intent(edit=True)
    assert plain.with_length(249.5) is plain


@pytest.mark.parametrize(
    ("change", "target", "low", "high"),
    [
        # longer: at least 85 % of the change, as long as about allows
        (30, 279.5, 275.0, 279.5 * 1.15),
        # shorter: at most 85 % of it taken off, as short as about allows
        (-60, 189.5, 189.5 * 0.85, 198.5),
        (None, 279.5, 279.5 * 0.85, 279.5 * 1.15),  # a length asked: about it
    ],
)
def test_the_window_of_a_change_holds_the_near_side_to_the_change(
    change: float | None, target: float, low: float, high: float
) -> None:
    from cutpoint.assistant.proposing import Proposing  # noqa: PLC0415

    host = SimpleNamespace(intent=intent.Intent(target_seconds=target, length_change=change))
    host._window = lambda: Proposing._window(host)  # type: ignore[arg-type]
    got = Proposing._window(host)  # type: ignore[arg-type]
    assert got == (pytest.approx(low), pytest.approx(high))
    assert Proposing._short(host, 270.0) is (low > 270.0)  # type: ignore[arg-type]


# -- the roles of schema 5 in the rules and the window (#1787) ----------------------------------


@pytest.mark.parametrize(
    ("factor", "length", "target"), [(0.5, 240.0, 120.0), (2, 45.0, 90.0), (0.5, 0.0, None)]
)
def test_a_share_becomes_about_the_planned_length_times_it(
    factor: float, length: float, target: float | None
) -> None:
    """ "half that": the model copies the share, code works out the length (#1787)."""
    read = intent.Intent(edit=True, change_factor=factor).with_length(length)
    assert read.target_seconds == target and read.length_bound == intent.ABOUT
    assert intent.Intent(target_seconds=60, change_factor=0.5).with_length(240).target_seconds == 60


WINDOW = intent.Intent(120.0, max_seconds=180.0, length_bound=intent.BETWEEN)


@pytest.mark.parametrize(
    ("length", "fit"), [(60.0, 120.0), (116.0, 120.0), (117.0, None), (150.0, None), (240.0, 180.0)]
)
def test_a_window_fits_to_its_nearer_end_only_outside_it(length: float, fit: float | None) -> None:
    from cutpoint.assistant import prompting  # noqa: PLC0415

    assert WINDOW.fit_seconds(length) == fit
    rule = prompting.fit_rule(WINDOW, length)
    if fit is None:
        assert rule == ""
    else:
        assert rule == prompting.FIT_BETWEEN_RULE.format(low=120, high=180, seconds=fit)
        assert f'{{"op": "fit_to", "seconds": {fit:g}}}' in rule and "120 to 180 s" in rule
    assert intent.Intent(90.0).fit_seconds(length) == 90.0
    assert intent.Intent().fit_seconds(length) is None


@pytest.mark.parametrize(
    ("length", "short", "over", "less"),
    [
        (100.0, True, False, False),
        (117.0, False, False, False),
        (150.0, False, False, False),
        (200.0, False, True, True),
    ],
)
def test_a_window_is_its_two_ends_for_the_checks(
    length: float, short: bool, over: bool, less: bool
) -> None:
    from cutpoint.assistant.proposing import Proposing  # noqa: PLC0415

    host = SimpleNamespace(intent=WINDOW)
    host._window = lambda: Proposing._window(host)  # type: ignore[arg-type]
    # the shorter end within fit_to's tolerance (#1787)
    assert Proposing._window(host) == (120.0 - tolerance(120.0), 180.0)  # type: ignore[arg-type]
    assert Proposing._short(host, length) is short  # type: ignore[arg-type]
    assert Proposing._over(host, length) is over  # type: ignore[arg-type]
    assert Proposing._asks_less(host, length) is less  # type: ignore[arg-type]


def test_exactly_is_checked_as_about_and_said_in_the_rule() -> None:
    from cutpoint.assistant import prompting  # noqa: PLC0415
    from cutpoint.assistant.proposing import Proposing  # noqa: PLC0415

    exact = intent.Intent(90.0, length_bound=intent.EXACTLY)
    assert prompting.fit_rule(exact, 60.0).startswith("\nThe user asks for exactly 90 s:")
    host = SimpleNamespace(intent=exact)
    about = SimpleNamespace(intent=intent.Intent(90.0))
    assert Proposing._window(host) == Proposing._window(about)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("read", "seconds", "bound"),
    [
        (intent.Intent(90.0, length_bound=intent.EXACTLY), 90, "about"),
        (WINDOW, 120, "at_least"),  # the shorter end: from it, inside the window
        (WINDOW, 180, "at_most"),  # the longer end: up to it
        (WINDOW, 150, None),  # neither end
        (intent.Intent(60.0, max_seconds=61.0, length_bound=intent.BETWEEN), 60, "at_most"),
        # a narrow window: at_least could land past the longer end
        (intent.Intent(120.0, length_bound=intent.BETWEEN), 120, "about"),  # no longer end
        (intent.Intent(90.0, length_bound=intent.AT_MOST), 90, "at_most"),
    ],
)
def test_a_fit_to_takes_a_bound_fit_to_knows(
    read: intent.Intent, seconds: float, bound: str | None
) -> None:
    """fit_to has no exactly or between bound: exactly is about, a window its nearer end
    (#1787)."""
    from cutpoint.assistant import amounts  # noqa: PLC0415
    from cutpoint.assistant.proposing import Proposing  # noqa: PLC0415

    host = SimpleNamespace(intent=read)
    fit = {"op": "fit_to", "seconds": seconds}
    got = Proposing._bounded(host, [fit])  # type: ignore[arg-type]
    assert got == [fit if bound is None else {**fit, "bound": bound}]
    assert bound is None or bound in amounts.FIT_BOUNDS


@pytest.mark.parametrize(
    ("read", "rule"),
    [
        (
            intent.Intent(cut_seconds=30.0, cut_from="start", trims_time=True),
            '\nThe user asks to cut 30 s off the start: use {"op": "shorten", "seconds": 30, '
            '"from": "start"}, not trim or remove; code picks the edges.',
        ),
        (
            intent.Intent(cut_seconds=10.0, cut_from="end", trims_time=True, tightens=True),
            '\nThe user asks to cut 10 s off the end: use {"op": "shorten", "seconds": 10, '
            '"from": "end"}, not trim or remove; code picks the edges.',
        ),
        (
            intent.Intent(cut_range=(60.0, 90.5), trims_time=True, tightens=True),
            '\nThe user asks to cut 60 s to 90.5 s of the video: use {"op": "cut_range", '
            '"edit_from": 60, "edit_to": 90.5}, not trim or remove.',
        ),
        (intent.Intent(cut_range=(60.0, 90.0), advice=True), ""),
    ],
)
def test_a_cut_at_an_end_or_of_a_range_names_its_op(read: intent.Intent, rule: str) -> None:
    from cutpoint.assistant import prompting  # noqa: PLC0415

    assert prompting.cut_rule(read) == rule
