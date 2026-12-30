"""What the parts of a chat turn need of the turn they are mixed into.

:class:`~cutpoint.assistant.session.Turn` is made of :class:`~cutpoint.assistant.prompting.Prompting`,
:class:`~cutpoint.assistant.toolcalls.ToolCalls` and
:class:`~cutpoint.assistant.proposing.Proposing`; each derives from :class:`TurnHost`, which
names the turn's state they read and write (set in ``Turn.__init__``) and the methods one part
calls of another. It is only a declaration: the turn and its parts hold the values and the code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from cutpoint.assistant import best_talk, context, intent, lookfor, watch
    from cutpoint.assistant.intent_reader import IntentReader
    from cutpoint.assistant.providers import Provider
    from cutpoint.assistant.session import Project


class TurnHost(Protocol):
    """The turn's state and methods its parts share (see ``Turn.__init__`` for each)."""

    id: str
    provider: Provider
    project: Project
    text: str  # the user's message
    table: context.MomentTable
    earlier: list[dict[str, Any]]  # the earlier turns the model may be shown
    earlier_left_out: int
    intent: intent.Intent
    viewer: watch.Viewer | None
    found: list[dict[str, Any]]  # look_for's new moments
    _word_edges: list[tuple[str, float]]  # (source, s): both edges of each find_words hit
    _earlier_words: int  # how many of _word_edges the earlier turns gave
    _found_words: bool
    _read_talk: bool  # best_talk was called in this turn
    _model_read: intent.Intent | None  # the reader's own reading (None: no reader or none)
    reader: IntentReader | None  # the turn's intent reader, for its follow-up questions
    _read_settings: tuple[str, ...] | None  # the export settings the message names, if read
    _picked: best_talk.Picked | None  # its picks, until they are proposed
    _unpicked: bool  # it picked nothing and the turn went on
    _splice: str | None
    _kinds: dict[str, str]
    _proposals: int
    _sent_back: set[str]
    _searches: list[list[str]]
    _closing: bool
    _unanswered: tuple[str, dict[str, Any], dict[str, Any] | None] | None
    _left_out_pending: dict[str, Any] | None
    _length_backs: int
    _candidates: list[tuple[str, dict[str, Any], bool]]
    _results: list[dict[str, Any]]
    _watch: bool
    _viewed: set[str]
    _sheets: list[dict[str, Any]]
    _finder: lookfor.Finder
    _unsure: set[str]
    _styles: list[tuple[str, str]]
    _current: str
    _talks: bool  # best_talk is offered
    progress: dict[str, Any] | None  # how far a long tool is, for the page
    status: str

    def _emit(self, event: dict[str, Any]) -> bool:
        """Add ``event`` to the turn (``Turn._emit``)."""
        ...

    def _checked_real(self, mapped: Any, clears: bool = False) -> tuple[dict[str, Any] | None, str]:
        """Ops with real ids applied to the sequence (``Proposing._checked_real``)."""
        ...

    def _asked_output(self, ops: Any) -> tuple[Any, list[str]]:
        """Ops without the export settings nobody asked for (``Proposing._asked_output``)."""
        ...

    def _planner_for(self, ops: Any) -> Any:
        """The planner ``ops`` are exported with (``Proposing._planner_for``)."""
        ...

    def _rest(self, args: dict[str, Any]) -> tuple[str, bool]:
        """A proposal for the rest of the message (``ToolCalls._rest``)."""
        ...

    def _offer_picked(self) -> bool:
        """Propose what ``best_talk`` picked (``ToolCalls._offer_picked``)."""
        ...

    def _rejected(self, reason: str, result: str) -> tuple[str, bool]:
        """Tell the model ``result`` and the page ``reason`` (``Proposing._rejected``)."""
        ...

    def _numbered(self, kind: str, summary: str, checked: dict[str, Any]) -> dict[str, Any]:
        """A checked proposal with its id (``Proposing._numbered``)."""
        ...

    def _rank(self, main: dict[str, Any]) -> tuple[bool, bool, float]:
        """Sort key of a proposal against the asked length (``Proposing._rank``)."""
        ...

    def _short(self, seconds: float) -> bool:
        """Whether ``seconds`` is under the length asked (``Proposing._short``)."""
        ...

    def _over(self, seconds: float) -> bool:
        """Whether ``seconds`` is over the length asked (``Proposing._over``)."""
        ...

    def _as_is(self, main: dict[str, Any]) -> bool:
        """Whether ``main`` is the rest of a message best_talk found nothing for
        (``Proposing._as_is``)."""
        ...

    def _window(self) -> tuple[float | None, float | None]:
        """The lengths a proposal may have for the length asked (``Proposing._window``)."""
        ...

    def _asked(self, spec: str = ".0f") -> str:
        """The length asked, for a line (``Proposing._asked``)."""
        ...

    def _now_seconds(self) -> float:
        """The sequence's planned length as the turn began (``Proposing._now_seconds``)."""
        ...

    def _filled(
        self, summary: str, main: dict[str, Any], why: str = ""
    ) -> tuple[str, dict[str, Any]]:
        """A proposal topped up by code (``Proposing._filled``)."""
        ...

    def _paced(self, summary: str, main: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """A proposal with the kinds spread by code (``Proposing._paced``)."""
        ...

    def _finished(
        self, summary: str, main: dict[str, Any], changed: bool
    ) -> tuple[str, dict[str, Any]]:
        """A proposal and its summary as shown (``Proposing._finished``)."""
        ...

    def _closest(self) -> tuple[str, dict[str, Any], bool] | None:
        """The sent-back proposal closest to the asked length (``Proposing._closest``)."""
        ...

    @staticmethod
    def _edge_note(main: dict[str, Any], room: int) -> str:
        """The user's note on a proposal's edges (``Proposing._edge_note``)."""
        ...

    @staticmethod
    def _noted(main: dict[str, Any]) -> None:
        """A proposal without its notes (``Proposing._noted``)."""
        ...

    def _built_fires(self, key: str, main: dict[str, Any]) -> bool:
        """Whether code's proposal of the key is on (``Proposing._built_fires``)."""
        ...

    def _outside_edge(self, main: dict[str, Any]) -> bool:
        """Whether ``main`` shortens a clip outside the edge named
        (``Proposing._outside_edge``)."""
        ...

    def _outside_range(self, main: dict[str, Any]) -> bool:
        """Whether ``main`` shortens a clip outside the range cut
        (``Proposing._outside_range``)."""
        ...

    def _missed_cut(self, main: dict[str, Any]) -> bool:
        """Whether ``main``'s cuts miss what the message cuts (``Proposing._missed_cut``)."""
        ...

    def _names(self) -> list[str]:
        """The names of the tools offered (``Prompting._names``)."""
        ...

    def _leads(self) -> bool:
        """Whether the first rounds offer ``best_talk`` alone (``Prompting._leads``)."""
        ...

    def _extra(self) -> list[str]:
        """The per-turn tools offered (``Prompting._extra``)."""
        ...
