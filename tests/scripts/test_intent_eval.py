"""``scripts/intent_eval.py``, the check of AI Chat's model reading of a message (#1167): the
per-field agreement of the model, the regexes and the merge, with a scripted reader."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from conftest import load_script
from cutpoint.assistant import intent_reader
from cutpoint.assistant.intent import Intent

pytestmark = pytest.mark.script
ie = load_script("intent_eval")


class Reader:
    """Reads every message as ``answers`` give it (None: no usable reply)."""

    def __init__(self, answers: dict[str, Intent | None]) -> None:
        self.answers = answers

    def read(self, text: str) -> Intent | None:
        return self.answers.get(text)


def test_each_reading_is_scored_per_field() -> None:
    cases = [
        ("mach daraus ein 90-Sekunden-Video", {"target_seconds": 90, "edit": True}),
        ("make it about 2 minutes", {"target_seconds": 120, "edit": True}),
    ]
    reader = Reader({cases[0][0]: Intent(target_seconds=89.0, edit=True)})  # within 2%
    data = ie.summary(ie.read_all(reader, cases))
    assert data["usable"] == 1 and data["messages"] == 2
    target = data["fields"]["target_seconds"]
    assert target == {"model": 0.5, "regex": 0.5, "merged": 1.0}
    assert data["wrong"] == []


def test_every_case_names_only_known_fields() -> None:
    assert len(ie.CASES) >= 20
    for _text, fields in ie.CASES:
        assert set(fields) <= set(ie.FIELDS)


def test_bound_and_color_cases_are_read_against_the_merge() -> None:
    from cutpoint.assistant.intent import AT_MOST, BOUNDS, EXACTLY  # noqa: PLC0415

    # "exactly" is scored with the roles (ROLE_CASES)
    assert {f.get("length_bound", "about") for _t, f in ie.CASES} == set(BOUNDS) - {EXACTLY}
    assert any(f.get("color") for _t, f in ie.CASES)
    cases = [
        ("keep it under 90 seconds", {"target_seconds": 90, "length_bound": AT_MOST, "edit": True})
    ]
    reader = Reader({cases[0][0]: Intent(90.0, edit=True, length_bound=AT_MOST)})
    data = ie.summary(ie.read_all(reader, cases))
    assert data["fields"]["length_bound"]["merged"] == 1.0 and data["wrong"] == []


# -- the roles of schema 5 (#1787) --------------------------------------------------------------


def test_no_prompt_example_is_an_eval_message() -> None:
    """The reader's examples stay outside the eval, so the eval measures reading, not copying."""
    examples = {
        line[1:].split('" -> {', 1)[0].casefold()
        for line in intent_reader.PROMPT.splitlines()
        if line.startswith('"') and '" -> {' in line
    }
    assert len(examples) >= 10
    evaluated = {c[0].casefold() for c in ie.CASES} | {c[3].casefold() for c in ie.ROLE_CASES}
    assert not examples & evaluated


def test_every_role_case_names_only_known_roles_and_sets() -> None:
    assert {c[0] for c in ie.ROLE_CASES} == {"B", "H", "D3", "D4", "F", "A"}
    assert sum(c[0] == "B" for c in ie.ROLE_CASES) == 72
    assert sum(c[0] == "H" for c in ie.ROLE_CASES) == 44
    texts = [c[3] for c in ie.ROLE_CASES if c[0] == "D3"]
    assert texts == ["make it 30 s longer", "mach es eine Minute kürzer"]  # kept from before
    for _set, _cat, _lang, _text, want in ie.ROLE_CASES:
        assert set(want) <= set(ie.ROLE_FIELDS)
    # the owner's rulings: a share and a window, read as such, no middle
    rows = {c[3]: c[4] for c in ie.ROLE_CASES}
    assert rows["it's 4 minutes right now, can it be half that?"]["factor"] == 0.5
    assert rows["keep it between 2 and 3 minutes"]["window"] == (120, 180)
    # every span ("2-3 min") is a window: no row scores a middle as right
    assert not [c[3] for c in ie.ROLE_CASES if isinstance(c[4].get("target"), tuple)]


def test_each_role_reading_is_scored_on_the_fields_its_row_names() -> None:
    cases = [
        ("B", "scope", "en", "keep it between 2 and 3 minutes", {"window": (120, 180)}),
        (
            "B",
            "numbers",
            "es",
            "quita los 20 segundos finales",
            {"change": -20, "change_from": "end"},
        ),
        ("H", "ops", "nl", "zet het rechtop", {"output": True}),
        ("H", "scope", "it", "dimezzalo", {"factor": 0.5, "target": None}),
        ("H", "scope", "de", "nur 1:00 bis 1:30", {"range": ("keep", 60, 90)}),
    ]
    from cutpoint.assistant.intent import BETWEEN  # noqa: PLC0415

    reader = Reader(
        {
            cases[0][3]: Intent(120.0, max_seconds=180.0, length_bound=BETWEEN, edit=True),
            cases[1][3]: Intent(cut_seconds=20.0, cut_from="end", trims_time=True),
            cases[2][3]: Intent(output=True, edit=True),
            cases[3][3]: Intent(change_factor=0.5, edit=True),
            cases[4][3]: Intent(keep_range=(60.4, 90.0), names_part=True),  # within 1 s
        }
    )
    rows = ie.read_roles(reader, cases)
    data = ie.role_summary(rows)
    assert all(r.right("model") and r.right("merged") for r in rows)
    assert data["fields"]["window"] == {"rows": 1, "model": 1, "regex": 0, "merged": 1}
    assert data["fields"]["output"]["regex"] == 0
    assert data["groups"]["B"] == {"rows": 2, "model": 2, "regex": 0, "merged": 2}
    assert data["groups"]["H/other"]["rows"] == 3 and data["wrong"] == []
    # no reading: the regexes' alone, and the misses are listed
    data = ie.role_summary(ie.read_roles(Reader({}), cases))
    assert data["fields"]["factor"]["model"] == 0 and len(data["wrong"]) == 5


def test_the_direction_cases_cover_each_value_in_three_languages() -> None:
    """#1833: shorter, longer and none in en, de and es; a row that names an amount takes none
    or its own direction (the owner's ruling), never the opposite."""
    rows = [c for c in ie.ROLE_CASES if c[0] == "D4"]
    plain = [c for c in rows if isinstance(c[4]["direction"], str)]
    assert {c[2] for c in rows} == {"en", "de", "es"}
    for lang in ("en", "de", "es"):
        named = {c[4]["direction"] for c in plain if c[2] == lang}
        assert named == {"none", "shorter", "longer"}
    amounts = [c[4] for c in rows if c[4].get("change")]
    assert len(amounts) == 3 and all(not isinstance(c["direction"], str) for c in amounts)
    for want in amounts:
        own = "shorter" if want["change"] < 0 else "longer"
        assert want["direction"] == ("none", own)


@pytest.mark.parametrize(("got", "right"), [("none", True), ("shorter", True), ("longer", False)])
def test_an_amount_given_takes_none_or_its_own_direction(got: str, right: bool) -> None:
    """The owner's ruling (#1833): "20 s shorter" reads right as none or shorter, not longer."""
    rows = {c[3]: c[4] for c in ie.ROLE_CASES}
    want = rows["make it 20 s shorter"]["direction"]
    assert ie.role_agrees("direction", got, want) is right
    flipped = {"shorter": "longer", "longer": "shorter", "none": "none"}[got]
    longer = rows["hazlo 15 segundos más largo"]["direction"]
    assert ie.role_agrees("direction", flipped, longer) is right


def test_an_amount_given_is_scored_with_either_direction() -> None:
    cases = [
        ("D4", "direction", "en", "make it 20 s shorter", {"direction": ("none", "shorter")}),
        ("D4", "direction", "de", "mach es 30 Sekunden kürzer", {"direction": ("none", "shorter")}),
        ("D4", "direction", "es", "hazlo 15 segundos más largo", {"direction": ("none", "longer")}),
    ]
    reader = Reader(
        {
            cases[0][3]: Intent(cut_seconds=20.0, trims_time=True, edit=True),  # none
            cases[1][3]: Intent(shorter=True, edit=True),  # its own
            cases[2][3]: Intent(shorter=True, edit=True),  # the opposite
        }
    )
    rows = ie.read_roles(reader, cases)
    assert [r.right("model") for r in rows] == [True, True, False]
    data = ie.role_summary(rows)
    assert data["fields"]["direction"]["model"] == 2


def test_the_direction_is_scored_from_the_reading() -> None:
    cases = [
        ("D4", "direction", "de", "mach es etwas kürzer", {"direction": "shorter"}),
        ("D4", "direction", "es", "hazlo un poco más largo", {"direction": "longer"}),
        ("D4", "direction", "en", "make it a bit shorter", {"direction": "shorter"}),
    ]
    reader = Reader(
        {
            cases[0][3]: Intent(shorter=True, edit=True),
            cases[1][3]: Intent(longer=True, edit=True),
            cases[2][3]: None,  # no reading: the regexes' "shorter"
        }
    )
    rows = ie.read_roles(reader, cases)
    assert [r.right("merged") for r in rows] == [True, True, True]
    data = ie.role_summary(rows)
    assert data["fields"]["direction"] == {"rows": 3, "model": 2, "regex": 1, "merged": 3}


@pytest.mark.parametrize(
    ("field", "got", "want", "right"),
    [
        ("target", 150.0, (120, 180), True),
        ("target", 100.0, (120, 180), False),
        ("target", None, (120, 180), False),
        ("change", -59.0, -60, True),
        ("change", 60.0, -60, False),
        ("range", ("cut", 60.5, 89.5), ("cut", 60, 90), True),
        ("range", ("keep", 60.0, 90.0), ("cut", 60, 90), False),
        ("window", (120.0, 180.0), (120, 180), True),
        ("pauses", "dead_air", "none", False),
        ("direction", "none", ("none", "shorter"), True),
        ("direction", "shorter", ("none", "shorter"), True),
        ("direction", "longer", ("none", "shorter"), False),
        ("direction", "shorter", "none", False),
    ],
)
def test_a_role_agrees_within_its_tolerance(
    field: str, got: object, want: object, right: bool
) -> None:
    assert ie.role_agrees(field, got, want) is right


# -- the frozen fallback (#1749): the issues' examples, and the replay of recorded readings -----


def test_the_fallback_issues_each_have_a_row() -> None:
    """Each issue closed as "fallback, frozen" has its example as a row: #1749 (a length
    stated), #1740, #1827, #1839, #1807, the "cut out X to Y" half of #1462; #1756's three
    messages were rows already."""
    texts = {c[3] for c in ie.ROLE_CASES}
    for text in (
        "the video is 2 minutes long, make the first clip 30 s",  # 1749
        "make the first clip 30 seconds and the whole video 2 minutes",  # 1740
        "make it 30 seconds less",  # 1827
        "don't trim the first 5 minutes",  # 1839
        "make it exactly 90 seconds",  # 1756
        "genau 45 Sekunden bitte",
        "1分にして",
        "make it only 2 to 3 minutes",  # 1807
        "keep it only 2-3 minutes",
        "cut out 1:00 to 1:30",  # 1462
    ):
        assert text in texts, text
    rows = {c[3]: c[4] for c in ie.ROLE_CASES}
    assert rows["keep it only 2-3 minutes"]["part"] is False
    assert rows["don't trim the first 5 minutes"]["trims"] is False


def test_part_and_trims_are_scored_from_the_reading() -> None:
    cases = [("F", "scope", "en", "keep it only 2-3 minutes", {"part": False, "trims": False})]
    from cutpoint.assistant.intent import BETWEEN  # noqa: PLC0415

    reader = Reader({cases[0][3]: Intent(120.0, max_seconds=180.0, length_bound=BETWEEN)})
    (row,) = ie.read_roles(reader, cases)
    assert row.regex["part"] is True and not row.right("regex")  # #1807
    assert row.right("model") and row.right("merged")


def recorded(text: str, model: Intent | None, merged: Intent, want: dict) -> dict:
    """A role row as ``--json`` writes it (spans as lists)."""

    def words(read: Intent | None) -> dict | None:
        if read is None:
            return None
        return {
            k: list(v) if isinstance(v, tuple) else v for k, v in ie.roles(asdict(read)).items()
        }

    return {"text": text, "want": want, "model": words(model), "merged": words(merged)}


def test_the_replay_scores_recorded_readings_with_this_merge() -> None:
    """The recorded merge kept the regexes' 120 beside the model's clip length (#1749); the
    replay parses the recorded reading again and merges it with this checkout's rule."""
    text = "the video is 2 minutes long, make the first clip 30 s"
    model = Intent(clip_seconds=30.0, edit=True)
    rows = [
        recorded(text, model, Intent(120.0, clip_seconds=30.0, edit=True), {"target": None}),
        # no reading: the regexes alone, as in a turn
        recorded("start over", None, Intent(clear=True, edit=True), {"clear": True}),
    ]
    data = ie.replay(rows)
    assert data["rows"] == 2 and data["rebuilt_differs"] == 0
    assert data["right"] == {"regex": 1, "model": 1, "recorded": 1, "merged": 2}
    assert data["wrong"] == {}


def test_a_recorded_reading_parses_back_as_it_was() -> None:
    """The rebuilt reply gives the recorded reading back: a window, a range, a cut from the end."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415
    from cutpoint.assistant.intent import BETWEEN  # noqa: PLC0415

    for read in (
        Intent(120.0, max_seconds=180.0, length_bound=BETWEEN, edit=True),
        Intent(cut_range=(60.0, 90.0), trims_time=True, names_part=True, edit=True),
        Intent(cut_seconds=10.0, cut_from="end", trims_time=True, names_part=True),
        Intent(change_factor=0.5, shorter=True, tightens=True, renames=True),
    ):
        words = ie.roles(asdict(read))
        back = intent_reader.parse(ie.reply_of(words))
        assert back is not None and ie.roles(asdict(back)) == words


def test_the_add_rows_of_1855_1857_and_pr_1856_are_rows() -> None:
    rows = {c[3]: c[4] for c in ie.ROLE_CASES}
    for text, adds in (
        ("make it shorter, I didn't ask you to add clips", False),  # 1855
        ("make it shorter, you shouldn't add more clips", False),  # PR 1856
        ("make it shorter, why didn't you add the goal", True),
        ("make it shorter, why you didn't add the goal", True),
        ("you did not add the goal", True),  # 1857
        ("the goal did not show so add it", True),
        ("why did you not add the goal", True),
        ("I wasn't asking you to add clips", False),
        ("I haven't asked you to add clips", False),
        ("I didn't ask you to add or insert clips", False),
    ):
        assert rows[text]["adds"] is adds, text


def test_a_reading_with_clips_and_settings_parses_back_as_it_was() -> None:
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    for read in (
        Intent(edit=True, adds=True),
        Intent(edit=True, keeps=True),
        Intent(edit=True, output=True, settings=("captions", "vertical")),
        Intent(edit=True, output=True, settings=("transition",)),
    ):
        words = ie.roles(asdict(read))
        back = intent_reader.parse(ie.reply_of(words))
        assert back is not None and ie.roles(asdict(back)) == words


def test_a_reading_recorded_before_the_clips_roles_is_scored_without_them() -> None:
    """A run recorded before #1855 has no adds, keeps or settings: the rebuilt reply leaves
    clips and settings out (the regexes' stand), and the recorded readings are not scored on
    them."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    text = "make it vertical with captions"
    old = recorded(text, Intent(edit=True, output=True), Intent(edit=True, output=True), {})
    for reading in ("model", "merged"):
        for role in ("adds", "keeps", "settings"):
            del old[reading][role]
    back = intent_reader.parse(ie.reply_of(old["model"]))
    assert back is not None and {"clips", "settings"} <= set(back.unread)
    data = ie.replay([old])
    assert data["right"] == {"regex": 1, "model": 1, "recorded": 1, "merged": 1}
