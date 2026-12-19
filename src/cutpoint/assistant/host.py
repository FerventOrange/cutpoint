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
    _found_words: bool
    _read_talk: bool  # best_talk was called in this turn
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

    def _names(self) -> list[str]:
        """The names of the tools offered (``Prompting._names``)."""
        ...

    def _leads(self) -> bool:
        """Whether the first rounds offer ``best_talk`` alone (``Prompting._leads``)."""
        ...

    def _extra(self) -> list[str]:
        """The per-turn tools offered (``Prompting._extra``)."""
        ...
