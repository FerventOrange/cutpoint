"""HUD region discovery of one :func:`cutpoint.events.pipeline.run_events` OCR layer: per game
where needed, with the HUD fit check of first-guess keys and the vision HUD map top-up
(:class:`DiscoverRun`, run by :func:`cutpoint.events.pipeline._discover`).

Its lines are logged under the pipeline's logger, as before the move (#1085 A161).
"""

from __future__ import annotations

import contextlib
import functools
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from cutpoint import cache, jsonout, memguard, progress
from cutpoint import paths as cutpoint_paths
from cutpoint.errors import LowMemoryError
from cutpoint.events import discover, feed_labels, game_fit
from cutpoint.events import hud_map as vision_map
from cutpoint.events import regions as hud
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_engine import SharedOcr
from cutpoint.events.picture import FULL, Picture
from cutpoint.events.pipeline import (
    DISCOVERY_PCT,
    USER_PRESET_KEYS,
    _mark_ocr_failure,
    check_game_key,
    game_key_reason,
    logger,
    ocr_failure,
)


class DiscoverRun:
    """One discovery run over ``sources`` (the arguments of
    :func:`cutpoint.events.pipeline._discover`, which documents it).

    ``load_preset`` and ``game_key_for_path`` are the pipeline's (tests patch them there).
    :meth:`run` returns ``out``: ``{game: record}``.
    """

    def __init__(
        self,
        project: Path,
        sources: list[Any],
        ocr: OcrParams,
        force: bool | None,
        bursts: int,
        scope: str,
        hint: str,
        labeler: Callable[..., dict[str, Any]] | None,
        hud_mapper: Any,
        before_top_up: Callable[[], None] | None,
        *,
        load_preset: Callable[..., Any],
        game_key_for_path: Callable[..., str],
        warned_timeout: set[str] | None = None,
    ) -> None:
        self.project = project
        self.sources = sources
        self.ocr = ocr
        self.force = force
        self.scope = scope
        self.hint = hint
        self.labeler = labeler
        self.hud_mapper = hud_mapper
        self.before_top_up = before_top_up
        self.load_preset = load_preset
        self.game_key_for_path = game_key_for_path
        self.params = discover.DiscoverParams(bursts=bursts)
        # one OCR engine for the run's discoveries and fit samples (#1085 A707), freed
        # before a vision top-up and at the end
        self.make_ocr = SharedOcr(lanes=1, rec_batch=1)
        self.by_game: dict[str, list[Any]] = {}
        self.guesses: dict[str, str] = {}  # path -> first guess, for the sources the check decides
        self.before: dict[
            str, str
        ] = {}  # path -> the key recorded before (stale, or checked again)
        self.decided: dict[str, tuple[str, Any]] = {}  # path -> (key, Fit or None)
        # path -> (key, how, moved_from) last written to the footage's record (#1587), and the
        # paths whose write failed (warned once)
        self.recorded: dict[str, tuple[str, str, str | None]] = {}
        self.unrecorded: set[str] = set()
        self.started = 0  # discoveries started
        self.total = 1  # discoveries planned (a misfit adds one)
        self.shown = 0.0  # the discovery part's pct never goes back
        self.keep_pct = False  # a discovery inside the OCR step (#1491): its detail only
        self.out: dict[str, Any] = {}
        # games whose vision timeout was warned (#1086), shared with the pipeline's reminder
        # (:func:`cutpoint.events.pipeline._cut_short`, #1759); the steps of those to warn yet
        self.warned_timeout: set[str] = set() if warned_timeout is None else warned_timeout
        self.timed_out: dict[str, list[str]] = {}

    def run(self) -> dict[str, Any]:
        """Group the sources per game, then discover and check each game in turn."""
        self._group()
        planned = sum(self.force or self.load_preset(g, self.project) is None for g in self.by_game)
        self.total = max(1, planned)
        try:
            for game, srcs in self.by_game.items():
                existing = self.load_preset(game, self.project)
                tested = [s for s in srcs if str(s.path) in self.guesses]
                if existing is None:
                    self._new_game(game, srcs, tested)
                else:
                    self._known_game(game, srcs, tested, existing)
        finally:
            self.make_ocr.release()
            self._flush_timeouts()
        return self.out

    def rediscover_feed(self, game: str) -> str | None:
        """Give the one source of this run (``sources``), read with the preset ``game`` whose
        feed region read almost nothing while kill-game events read elsewhere
        (:func:`cutpoint.selfcheck.feed_misplaced`, #1491), a key and a discovery of its own, as
        a misfit of the HUD fit check gets (:meth:`_place_misfits`): recorded in
        ``game_keys.json`` with ``feed_from`` (the key it had), so later runs read it with that
        preset and it is not moved again. The preset ``game`` stays as it is. A discovery that
        fails or makes no preset restores the source's entry (the attempt does not count); Ctrl+C
        and too little memory keep it, as for a misfit. Returns the new key; None when the
        source is not moved: its key comes from ``--game`` or a preset ``match`` hint (the fit
        check does not decide it either), it was moved so before, ``game`` was discovered from
        it alone (the same frames give the same regions), or the discovery made no preset."""
        (s,) = self.sources
        path = str(s.path)
        named = bool(self.ocr.game and self.ocr.game != "auto")
        if named or hud.preset_for_path(path, None, self.project) is not None:
            logger.debug("%s: its HUD preset %r is named, not discovered again", s.name, game)
            return None
        entries = hud.load_game_keys(self.project)
        if (entries.get(hud.source_id(path)) or {}).get("feed_from"):
            return None
        if self._made_only_from(game, s):
            logger.debug("%s: the HUD preset %r was discovered from it alone", s.name, game)
            return None
        new = hud.misfit_key(
            path,
            lambda k: (
                k == game
                or (self.load_preset(k, self.project) is not None and not self._made_from(k, s))
            ),
        )
        logger.info(
            "%s: the kill feed region of the HUD preset '%s' reads almost nothing while kill "
            "events read elsewhere on screen; discovering the HUD of this source alone as '%s'",
            s.name,
            game,
            new,
        )
        sid = hud.source_id(path)
        prior = entries.get(sid)
        prior_record = hud.footage_key(path)
        entries[sid] = {
            "tag": hud.source_tag(path),
            "guess": hud.first_guess(path, self.project),
            "key": new,
            "fit": None,
            "feed_from": game,
        }
        # before its discovery, as for a misfit: an interrupted one (Ctrl+C, too little
        # memory) keeps the key and the attempt
        hud.save_game_keys(self.project, entries)
        self._record_footage(path, new, "feed", game)
        self.keep_pct = True
        try:
            if self.load_preset(new, self.project) is None:
                self._discover(new, [s], None)
        except LowMemoryError:
            raise
        except Exception:
            self._undo_move(path, sid, prior, prior_record, game)
            raise
        finally:
            self.make_ocr.release()
            self._flush_timeouts()
        if self.load_preset(new, self.project) is None:
            logger.info("%s: the discovery made no HUD preset; it keeps '%s'", s.name, game)
            self._undo_move(path, sid, prior, prior_record, game)
            return None
        return new

    def _undo_move(
        self,
        path: str,
        sid: str,
        prior: dict[str, Any] | None,
        record: hud.FootageKey | None,
        game: str,
    ) -> None:
        """A failed :meth:`rediscover_feed`: the source's entry in ``game_keys.json`` and its
        footage record as they were (no entry: removed; no record: ``game``). The attempt does
        not count; a later run may try again."""
        entries = hud.load_game_keys(self.project)
        if prior is None:
            entries.pop(sid, None)
        else:
            entries[sid] = prior
        hud.save_game_keys(self.project, entries)
        was = record or hud.FootageKey(game, "fit")
        self._record_footage(path, *was)

    def _made_only_from(self, key: str, s: Any) -> bool:
        """Whether this project's discovery of ``key`` read frames of source ``s`` only
        (:meth:`_made_from`); False when that is not known."""
        ids = discover.proposal_frames(hud.discovery_dir(self.project, key) / "proposal.json")
        prefix = f"{discover.src_key(s)}@"
        return bool(ids) and all(str(i).startswith(prefix) for i in ids)

    # ---- grouping

    def _group(self) -> None:
        """Fill ``by_game`` (and ``guesses``, ``before`` for the sources the check decides)."""
        named = bool(self.ocr.game and self.ocr.game != "auto")
        for s in self.sources:
            path = str(s.path)
            key = self.game_key_for_path(path, self.ocr.game, self.project)
            used: dict[str, Any] | None = None  # this project's decision, when it is used
            if not named and hud.preset_for_path(path, None, self.project) is None:
                entry = hud.decided_entry(path, self.project)
                if entry is None and not self.force:
                    key = self._footage_key(s, path, key)
                    entry = hud.decided_entry(path, self.project)
                if entry is None or self.force:
                    key = self.guesses[path] = str(entry["guess"]) if entry else key
                    raw = hud.load_game_keys(self.project).get(hud.source_id(path)) or {}
                    if isinstance(raw.get("key"), str):
                        self.before[path] = raw["key"]
                else:
                    used = entry
            try:
                check_game_key(key)
            except jsonout.ArgumentError:
                if named:
                    raise
                got = self._unplain_key(key, path)
                if got is None:
                    continue
                key = got
            else:
                if used is not None:
                    self._record_old_decision(path, key, used)
            if named:  # --game decides the footage too
                if problem := hud.game_key_clash(key, self.project):  # before any discovery
                    raise jsonout.ArgumentError(problem)
                self._record_footage(path, key, "game")
            else:  # a detected key: the existing spelling of it, never an error
                got = self._adopt(key, path)
                if got is None:
                    continue
                key = got
            self.by_game.setdefault(key, []).append(s)

    def _adopt(self, key: str, path: str) -> str | None:
        """The detected ``key``, already spelt as an existing HUD preset or discovery folder
        spells it when they differ only in case or Unicode form (:func:`hud.adopt_key`, which
        :func:`hud.game_key_for_path` applies): one INFO line says so, and that preset is used,
        no second file or folder made. Applied again here for the key of a decision or a
        record, which may be spelt otherwise. None when the existing ones
        spell it in more than one way: a WARNING naming them, the source gets no discovery and
        no preset here (it is read as one whose preset does not load)."""
        got, twins = hud.adopt_key(key, self.project)
        if twins:
            logger.warning(
                "%s: its detected game %r matches several HUD presets or folders that differ "
                "only in case (%s); using none of them",
                path,
                key,
                ", ".join(str(p) for p in twins),
            )
            return None
        detected = hud.first_guess(path, self.project)
        if got != detected and hud._fold(got) == hud._fold(detected):
            logger.info(
                "using the HUD preset %r for the detected game %r (the names differ only in "
                "case or Unicode form)",
                got,
                detected,
            )
        if path in self.guesses:
            self.guesses[path] = got
        return got

    def _record_footage(self, path: str, key: str, how: str, moved_from: str | None = None) -> None:
        """Write the footage's record (:func:`hud.save_footage_key`) when it is not what this
        run or the disk already has; a failed write is warned once per source."""
        want = (key, how, moved_from)
        if self.recorded.get(path) == want:
            return
        self.recorded[path] = want
        if hud.footage_key(path) == hud.FootageKey(*want):
            return
        err = hud.save_footage_key(path, key, how, moved_from)
        if err is None:
            return
        if path not in self.unrecorded:
            self.unrecorded.add(path)
            logger.warning(
                "%s: could not record its HUD preset '%s' (%s); a new project checks it again",
                Path(path).name,
                key,
                err,
            )
        else:
            logger.debug("%s: could not record its HUD preset %r: %s", path, key, err)

    def _record_old_decision(self, path: str, key: str, entry: dict[str, Any]) -> None:
        """A project decided before the footage's record existed (#1587): write the record from
        its decision (``entry``, a plain key whose preset loads), never over an existing one."""
        if hud.footage_key(path) is not None or self.load_preset(key, self.project) is None:
            return
        fit = entry.get("fit")
        score = fit.get("score") if isinstance(fit, dict) else None
        misfit = isinstance(score, (int, float)) and score < game_fit.TAU_GRID
        moved = entry.get("feed_from")
        self._record_footage(
            path, key, "misfit" if misfit else "fit", moved if isinstance(moved, str) else None
        )

    def _footage_key(self, s: Any, path: str, key: str) -> str:
        """The key an earlier project decided for this footage (:func:`hud.footage_key`), when
        its preset still loads: recorded as this project's decision, so the fit check is
        skipped. Else ``key`` (the first guess)."""
        record = hud.footage_key(path)
        if record is None or self.load_preset(record.key, self.project) is None:
            return key
        got = record.key
        try:
            check_game_key(got)
        except jsonout.ArgumentError:
            return key
        logger.info("%s: HUD preset '%s' from an earlier run over this footage", s.name, got)
        entries, groups = hud.load_game_keys(self.project), hud.load_game_groups(self.project)
        entries[hud.source_id(path)] = {
            "tag": hud.source_tag(path),
            "guess": hud.first_guess(path, self.project),
            "key": got,
            "fit": None,
        }
        if record.moved_from:  # the move happened once: never again (#1491)
            entries[hud.source_id(path)]["feed_from"] = record.moved_from
        folder, stem = hud.date_group(path, self.project)
        if stem is not None:
            groups[folder] = stem
        hud.save_game_keys(self.project, entries, groups)
        self.recorded[path] = (record.key, record.how, record.moved_from)
        return got

    def _unplain_key(self, key: str, path: str) -> str | None:
        """A preset's ``game`` that is no plain name ("Rainbow Six: Siege"): no path is made
        from it. A preset that loads is still read with (OCR finds it by that key) but is not
        refitted, topped up or discovered again (None); else the source's first guess."""
        preset = next(
            (
                p
                for p in hud.preset_files(self.project)
                if str((hud._read_json(p) or {}).get("game")) == key
            ),
            None,
        )
        loads = self.load_preset(key, self.project) is not None
        guess = hud.first_guess(path, self.project)
        logger.warning(
            "HUD preset %s names its game %r, which is no usable name (%s); %s",
            preset or "(unknown file)",
            key,
            game_key_reason(key) or "",
            f"{path} is read with it but it is not refitted or discovered again"
            if loads
            else f"using {guess!r} for {path}",
        )
        return None if loads else guess

    # ---- per game

    def _new_game(self, game: str, srcs: list[Any], tested: list[Any]) -> None:
        """A game without a preset: discovered; first-guess sources are checked against each
        other, and the preset is installed only after the check when there are several (an
        interrupted run leaves no preset of two games mixed)."""
        split = len(srcs) > 1 and bool(tested)
        proposal = self._discover(game, srcs, None, install=not split)
        if not tested:
            return
        if len(srcs) == 1:  # nothing to compare with
            self.decided[str(tested[0].path)] = (game, None)
            self._persist()
            return
        with self._fit_check(game):
            got = self._fit_frames(game, proposal, srcs, tested)
            fits, _ = self._split(srcs, got)
            misfits = self._decide(game, tested, fits)
        # several sources, some tested: split. The preset from the sources that fit only, or
        # as discovered
        if misfits:
            keep = {discover.src_key(s) for s in srcs if s not in misfits}
            proposal = self._discover(game, srcs, None, keep=keep, install=False)
        self._install_marked(game, proposal)
        self._persist()
        self._place_misfits(game, misfits, fits, got)

    def _known_game(self, game: str, srcs: list[Any], tested: list[Any], existing: Any) -> None:
        """A game with a preset: discovered again for the labels of a newer version once
        (:meth:`_maybe_relabel`) or for the px limits on the picture once
        (:meth:`_maybe_regeometry`), else only with ``force``, and topped up with the vision HUD
        map once; first-guess sources are checked against it."""
        tried = self._maybe_relabel(game, srcs, existing)
        if tried is False:
            tried = self._maybe_regeometry(game, srcs, existing)
        proposal = tried if isinstance(tried, dict) else None
        if proposal is not None:  # as a forced discovery, whose preset replaced the old one
            existing = self.load_preset(game, self.project) or existing
        else:
            proposal = self._discover(game, srcs, existing) if self.force else None
            if not tried:  # a re-label that gave nothing: no top-up of the same model now
                self._maybe_top_up(game, srcs, existing, proposal)
        # a forced discovery over an existing preset: the sources are checked against its grid
        # fit_ref, or, without one, against each other like a new discovery; the preset gets
        # the fit_ref of the sources that fit (its regions stay)
        if not tested:
            if proposal is not None:  # every source is the game (--game, a match hint): all of
                # them are the group
                ref = (proposal.get("discovery") or {}).get("fit_ref")
                self._add_fit_ref(game, existing.path, ref)
            return
        with self._fit_check(game):
            got = self._fit_frames(game, proposal, srcs, tested)
            if proposal is not None:
                fits = self._refit(game, srcs, tested, existing, got)
            else:  # against the preset found
                ref, old = self._preset_ref(game, existing)  # none, or an earlier version's: no
                # decision; one made before fit_refs kept their picture: in reference cells
                own = _in_reference(got) if old else got
                fits = {
                    str(s.path): game_fit.against_ref(
                        game_fit.profile(own.get(str(s.path), []), self.params.min_score), ref
                    )
                    for s in tested
                }
            misfits = self._decide(game, tested, fits)
        self._persist()
        self._place_misfits(game, misfits, fits, got)

    def _refit(
        self,
        game: str,
        srcs: list[Any],
        tested: list[Any],
        existing: Any,
        got: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """A forced discovery over ``existing``: the fits of ``tested``, and the preset's new
        ``fit_ref`` from the sources that fit."""
        old_ref, old = self._preset_ref(game, existing)
        if game_fit.valid_ref(old_ref) and bool(old_ref["grid"]):
            # the preset's grid decides; those that fit make the new one (on their picture; a
            # ref made before fit_refs kept their picture decides in reference cells)
            profs = self._profiles(srcs, got)
            checks = self._profiles(srcs, _in_reference(got)) if old else profs
            fits = {str(s.path): game_fit.against_ref(checks[str(s.path)], old_ref) for s in tested}
            ok = [k for k, f in fits.items() if f is not None and f.ok]
            if ok:  # else the old ref stays
                # decided before, inconclusive, or fits; of one picture only (#1591): the
                # ref's, or for a ref in reference cells that of the sources that fit
                keep = [k for k in profs if (f := fits.get(k)) is None or f.ok]
                pic = _lead_picture(profs, ok) if old else game_fit.ref_picture(old_ref)
                self._add_fit_ref(game, existing.path, _pooled(profs, keep, pic).ref())
            return fits
        # the sources against each other; the leader's group: the decided sources and those
        # that fit, of the picture of those that fit (else of most of the decided ones' frames)
        fits, profs = self._split(srcs, got)
        ok = [k for k, f in fits.items() if f is not None and f.ok]
        keep = [k for k in profs if k not in fits or k in ok]
        pic = _lead_picture(profs, ok or keep)
        self._add_fit_ref(game, existing.path, _pooled(profs, keep, pic).ref())
        return fits

    def _profiles(self, srcs: list[Any], got: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        return {
            str(s.path): game_fit.profile(got.get(str(s.path), []), self.params.min_score)
            for s in srcs
        }

    def _split(
        self, srcs: list[Any], got: dict[str, list[dict[str, Any]]]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The sources of one discovery checked against each other: (fits, profiles)."""
        profs = self._profiles(srcs, got)
        fits = game_fit.split_group(
            profs,
            {str(s.path): float(s.duration) for s in srcs},
            frozenset(p for p in profs if p not in self.guesses),
        )
        return fits, profs

    def _decide(self, game: str, tested: list[Any], fits: dict[str, Any]) -> list[Any]:
        """Record ``game`` for the tested sources that fit (or are inconclusive); returns
        the misfits."""
        misfits = []
        for s in tested:
            fit = fits.get(str(s.path))
            if fit is None:
                logger.debug("%s: HUD fit check for %r inconclusive; keeping it", s.name, game)
            if fit is not None and not fit.ok:
                misfits.append(s)
            else:
                self.decided[str(s.path)] = (game, fit)
        return misfits

    def _place_misfits(
        self,
        game: str,
        misfits: list[Any],
        fits: dict[str, Any],
        got: dict[str, list[dict[str, Any]]],
    ) -> None:
        """Give each misfit the preset discovered for an earlier misfit it fits, else a key
        and a discovery of its own."""
        # presets made for earlier misfits: (key, that misfit's profile, its name)
        made: list[tuple[str, Any, str]] = []
        for s in misfits:
            path, fit = str(s.path), fits[str(s.path)]
            prof = game_fit.profile(got.get(path, []), self.params.min_score)
            for key, other_prof, other in made:
                again = game_fit.against_run(prof, other_prof)
                if again is not None and again.ok:
                    logger.info("%s fits the HUD preset '%s' discovered for %s", s.name, key, other)
                    self.decided[path] = (key, again)
                    self._persist()
                    break
            else:
                new = self._misfit_key(s, path)
                logger.info(
                    "%s does not fit the HUD preset '%s' (%s); discovering it as '%s'",
                    s.name,
                    game,
                    "its picture differs from the preset's (size or place in the frame)"
                    if fit.other_picture
                    else f"score {fit.score:.2f}",
                    new,
                )
                self.decided[path] = (new, fit)
                self._persist()  # before its discovery: an interrupted one keeps the key
                own = self.load_preset(new, self.project)
                if own is None or self.force:
                    prop = self._discover(new, [s], own)
                    if own is not None:  # one source: it is the group
                        ref = (prop.get("discovery") or {}).get("fit_ref")
                        self._add_fit_ref(new, own.path, ref)
                made.append((new, prof, s.name))

    def _misfit_key(self, s: Any, path: str) -> str:
        """A key of its own for the misfit ``s``: the key it had before (also a stale decision)
        or whose preset was discovered from it is its own, not another game's."""
        taken = set(self.by_game) | {k for k, _ in self.decided.values()}
        # this project's earlier key, else the misfit key the footage's record keeps from an
        # earlier project (a fit's record is the shared key, not its own)
        rec = hud.footage_key(path)
        mine = self.before.get(path) or (
            rec.key if rec is not None and rec.how == "misfit" else None
        )
        return hud.misfit_key(
            path,
            lambda k: (
                k != mine
                and (
                    k in taken
                    or (self.load_preset(k, self.project) is not None and not self._made_from(k, s))
                )
            ),
        )

    # ---- discovery, top-up and presets

    def _discover(
        self,
        game: str,
        srcs: list[Any],
        existing: Any,
        keep: set[str] | None = None,
        install: bool = True,
        topping: bool = False,
        relabel: bool = False,
        regeometry: bool = False,
        retry: bool = False,
    ) -> dict[str, Any]:
        """Discovery for ``game`` on ``srcs`` and its install, as a record in ``out``;
        ``keep``: cluster again from these sources' records only (no OCR, no "No HUD
        preset matches" line);
        ``install`` False: no preset written yet (:meth:`_install_preset` does it once the
        fit check has split off other games); ``topping``: for the HUD map top-up of the
        existing preset only (no feed labels: the preset's regions stay); ``relabel``: a
        discovery of a game with a preset, made anew for its labels (:meth:`_maybe_relabel`);
        ``regeometry``: one made anew for the px limits on the picture
        (:meth:`_maybe_regeometry`); ``retry``: with ``relabel``, the preset's discovery was left
        incomplete by a vision timeout (#1086). A discovery whose vision calls timed out is a
        ``discovery_timed_out`` warning (once per game) and ``vision_incomplete`` in its
        record."""
        gi = self.started
        if keep is None:
            self.started += 1
            self.total = max(self.total, self.started)
        name = "this game" if game == "game" else game
        first = "" if existing is not None or relabel or regeometry else f"first run for {name}: "
        if topping:
            progress.update(detail="mapping the HUD with the vision model")
            logger.info(
                "The HUD preset for %r has no vision HUD map yet; making one from %s "
                "(once per game)",
                game,
                srcs[0].path,
            )
        elif relabel and retry:
            progress.update(detail="discovering HUD regions again for the vision labels")
            logger.info(
                "The HUD preset for %r was discovered while the vision model timed out; "
                "discovering it again from %s for the vision model's answers",
                game,
                srcs[0].path,
            )
        elif relabel:
            progress.update(detail="discovering HUD regions again for the vision labels")
            logger.info(
                "The HUD preset for %r was labelled by an older version; discovering it again "
                "from %s for the vision model's labels (once per game)",
                game,
                srcs[0].path,
            )
        elif regeometry:
            progress.update(detail="discovering HUD regions again on the picture")
            logger.info(
                "The HUD preset for %r was discovered before discovery measured footage that is "
                "not 16:9 on its picture; discovering it again from %s (once per game)",
                game,
                srcs[0].path,
            )
        elif existing is None and keep is None:
            progress.update(detail=f"{first}discovering HUD regions")
            logger.info(
                "No HUD preset matches %s; discovering regions as %r (a few minutes). "
                "Put a preset in %s %s",
                srcs[0].path,
                game,
                cutpoint_paths.presets_dir(),
                self.hint,
            )
        t0 = time.perf_counter()
        try:
            proposal = discover.discover_regions(
                srcs,
                hud.discovery_dir(self.project, game),
                game,
                self.params,
                on_frame=functools.partial(self._on_frame, gi, first) if keep is None else None,
                **self._covered(existing),
                **({"labeler": self.labeler} if self.labeler and not topping else {}),
                **({"keep_src_keys": keep} if keep is not None else {}),
                **({"hud_mapper": self.hud_mapper} if self.hud_mapper is not None else {}),
                make_engine=self.make_ocr,
            )
        except LowMemoryError:
            raise
        except Exception as err:  # the games before it have their presets
            memguard.raise_if_out_of_memory(err, "HUD region discovery", game)
            _mark_ocr_failure(err, self.sources, discovery=True, games=self.total)
            raise
        rec = self._record(game, proposal, t0, keep is not None)
        steps = feed_labels.incomplete(proposal)
        if steps:
            rec["vision_incomplete"] = steps
            self._warn_timeout(game, steps)
        if existing is None:
            if install:
                self._install_marked(game, proposal)
        else:
            rec["preset"] = str(existing.path)
        if existing is not None and not topping:
            self._suggest(game, rec, proposal)
        return proposal

    def _on_frame(self, gi: int, first: str, done: int, total: int) -> None:
        """The first DISCOVERY_PCT of the step, an equal part per discovery (``gi``: its
        index)."""
        detail = f"{first}discovering HUD: {done}/{total} frames"
        if self.keep_pct:
            progress.update(detail=detail)
            return
        share = (gi + progress.fraction(done, total) / 100) / self.total
        self.shown = max(self.shown, DISCOVERY_PCT * share)
        progress.update(self.shown, detail)

    @staticmethod
    def _covered(existing: Any) -> dict[str, Any]:
        """An existing preset's regions (and big-text check) are the covered ones: extra notice
        regions outside them are only suggested, the preset's regions stay as they are; the
        outside regions it already has count against the extra-notice cap."""
        if existing is None:
            return {}
        data = cache.load_json(existing.path) if existing.path else None
        regs = data.get("regions") if isinstance(data, dict) else None
        outside = sum(isinstance(r, dict) and r.get("origin") == "outside" for r in regs or [])
        return {"covered": existing.all_regions(), "outside": outside}

    def _record(
        self, game: str, proposal: dict[str, Any], t0: float, again: bool
    ) -> dict[str, Any]:
        """The record of a discovery of ``game`` in ``out`` (``again``: a re-cluster, whose
        time adds to the first's)."""
        folder = hud.discovery_dir(self.project, game)
        rec: dict[str, Any] = {
            "proposal": str(folder / "proposal.json"),
            "overlay": str(folder / "overlay.jpg"),
            "regions": proposal["regions"],
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "installed": False,
        }
        if again and game in self.out:
            rec["elapsed_s"] = round(self.out[game]["elapsed_s"] + rec["elapsed_s"], 1)
        self.out[game] = rec
        return rec

    def _warn_timeout(self, game: str, steps: list[str]) -> None:
        """The ``discovery_timed_out`` warning of ``game``, once per run: given at the end of
        the discovery (:meth:`_flush_timeouts`), once the attempt is counted."""
        if game in self.warned_timeout:
            return
        self.warned_timeout.add(game)
        self.timed_out[game] = steps

    def _flush_timeouts(self) -> None:
        """The ``discovery_timed_out`` warnings of :meth:`_warn_timeout`. Of a game whose preset
        a timeout left incomplete it ends with how that preset is discovered again
        (:func:`cutpoint.events.hud_map.cut_short_hint`, #1759)."""
        for game, steps in self.timed_out.items():
            preset = self.load_preset(game, self.project)
            path = getattr(preset, "path", None)
            hint = "The next run with a vision model that answers asks again"
            if path is not None and feed_labels.incomplete(cache.load_json(path)):
                # this run's model is the one the next discovery uses
                model = getattr(self.hud_mapper, "model", None)
                hint = vision_map.cut_short_hint(
                    vision_map.cut_short_state(game, path, model),
                    path,
                    model_known=model is not None,
                )
            jsonout.log_warn(
                "discovery_timed_out",
                f"The vision model timed out in the HUD discovery for {game!r} "
                f"({', '.join(steps)}): its kill feed and other HUD regions may be missing or "
                f"wrong, so this run may read no kills. {hint}",
                logger=logger,
            )
        self.timed_out = {}

    def _timed_out(self, proposal: dict[str, Any] | None) -> bool:
        """Whether a vision attempt gave nothing because of a timeout (the discovery's calls, or
        a model that did not load in time), not because the model found nothing: such an
        attempt is not recorded with :func:`cutpoint.events.hud_map.mark_tried` (#1086)."""
        return bool(feed_labels.incomplete(proposal)) or (
            getattr(self.hud_mapper, "load_timed_out", False) is True
        )

    def _not_tried(self, game: str, tried_as: str, path: Any, why: str, done: str) -> None:
        """Record a vision attempt for ``game`` that gave nothing (``why``) for another reason
        than a timeout (:meth:`_timed_out`), so it is not tried again while the preset file and
        the model stay the same; ``done``: the INFO line's start."""
        vision_map.mark_tried(game, tried_as, path, why)
        logger.info(
            "%s (%s); not tried again until the preset or the vision model changes", done, why
        )

    @staticmethod
    def _retry_later(
        game: str, tried_as: str, path: Any, why: str, proposal: dict[str, Any] | None, done: str
    ) -> None:
        """A vision attempt for ``game`` that a timeout cut short: asked again on the next run,
        but a discovery cut short :data:`~cutpoint.events.hud_map.TIMEOUT_TRIES` times for the
        same preset file is not run again until the preset or the model changes
        (:func:`cutpoint.events.hud_map.mark_timed_out`); a model that did not load in time ran
        no discovery and is not counted."""
        if not feed_labels.incomplete(proposal):
            logger.info("%s (%s); asked again on the next run", done, why)
            return
        n = vision_map.mark_timed_out(game, tried_as, path, why)
        if n >= vision_map.TIMEOUT_TRIES:
            logger.info(
                "%s (%s, %d times); not tried again until the preset or the vision model changes",
                done,
                why,
                n,
            )
        else:
            logger.info("%s (%s); asked again on the next run", done, why)

    @staticmethod
    def _suggest(game: str, rec: dict[str, Any], proposal: dict[str, Any]) -> None:
        """The INFO lines of a discovery over a kept preset, and its suggested regions."""
        rec["suggested_regions"] = list(proposal.get("suggested_regions") or [])
        logger.info(
            "Kept existing HUD preset for %r (%s); discovery proposal: %s",
            game,
            rec["preset"],
            rec["proposal"],
        )
        if rec["suggested_regions"]:
            logger.info(
                "Discovery suggests %d extra region(s) for %r the preset does not have "
                "(%s: notices where text shows outside its regions, a score readout); to OCR "
                'them, copy the "suggested_regions" entries of %s into the "regions" of %s',
                len(rec["suggested_regions"]),
                game,
                ", ".join(r["name"] for r in rec["suggested_regions"]),
                rec["proposal"],
                rec["preset"],
            )

    def _maybe_relabel(self, game: str, srcs: list[Any], existing: Any) -> dict[str, Any] | bool:
        """An installed discovered preset labelled by an older version
        (:func:`~cutpoint.events.feed_labels.wants_relabel`) is discovered again, once, when the
        vision model answers (#1534): a new discovery (the OCR of the earlier one is cached),
        whose preset replaces it, keeping what the user set (:data:`USER_PRESET_KEYS` and the
        ``feed`` keys) and the old file as ``<game>.json.before-label<LABEL_VERSION>``
        (``before-feedparts<FEED_PARTS_VERSION>`` when only its kill feed is older,
        :func:`~cutpoint.events.hud_map.stale_feed_parts`, #1706). A run
        without the model leaves the preset alone, so its labels are not lost. Attempts that give
        no labels or cannot write the relabelled preset are recorded
        (:func:`cutpoint.events.hud_map.mark_tried`) and not tried again while the preset file
        and the model stay the same. Returns the new discovery's proposal; else whether it was
        tried (the preset stays)."""
        mapper = self.hud_mapper
        if not (
            self.labeler is not None
            and mapper is not None
            and feed_labels.wants_relabel(
                existing, cutpoint_paths.presets_dir(), self.project / "hud_presets"
            )
            and mapper.usable(top_up=True)
        ):
            return False
        stamp = _relabel_stamp(cache.load_json(existing.path))
        tried_as = f"{mapper.model}|{stamp}"
        if vision_map.tried(game, tried_as, existing.path):
            if feed_labels.incomplete(cache.load_json(existing.path)):
                # the reason it is skipped: the timeouts, or an attempt that gave nothing (#1759)
                why = vision_map.tried_why(game, tried_as, existing.path)
                logger.info(
                    "The HUD preset '%s' (%s) was discovered while the vision model timed out, "
                    "and is not discovered again with this model (%s); delete it to discover it "
                    "again",
                    game,
                    existing.path,
                    why,
                )
            return False
        retry = bool(feed_labels.incomplete(cache.load_json(existing.path)))
        self.make_ocr.release()
        if self.before_top_up is not None:
            self.before_top_up()
        proposal: dict[str, Any] | None = None
        try:
            # the model is loaded (on a GPU) before the minutes of discovery it is for
            why = mapper.ready()
            if why is None:
                proposal = self._discover(
                    game, srcs, None, install=False, relabel=True, retry=retry
                )
                why = _no_labels(proposal)
        finally:
            mapper.release()
        if (
            why is None
            and proposal is not None
            and self._install_relabelled(game, existing, proposal, tried_as, stamp)
        ):
            return proposal
        if why is not None and self._timed_out(proposal):
            if retry:  # still incomplete: this run reads with it again (#1086)
                old = feed_labels.incomplete(cache.load_json(existing.path))
                self._warn_timeout(game, old or ["vision calls"])
            self._retry_later(
                game,
                tried_as,
                existing.path,
                why,
                proposal,
                f"The HUD preset '{game}' stays as it is",
            )
        elif why is not None:
            self._not_tried(
                game, tried_as, existing.path, why, f"The HUD preset '{game}' keeps its labels"
            )
        return True

    def _install_relabelled(
        self, game: str, existing: Any, proposal: dict[str, Any], tried_as: str, stamp: str
    ) -> bool:
        """Write the preset of a discovery for the labels (:meth:`_maybe_relabel`) over the
        installed one at ``existing.path``, with what the user set in it, and keep the old file
        beside it. False when the old one cannot be read (it stays) or was labelled meanwhile,
        or a file cannot be written (WARNING, recorded as ``tried_as``); a replaced preset is a
        WARNING too, naming the old file."""
        path = Path(existing.path)
        old = cache.load_json(path)
        if not isinstance(old, dict):
            return False
        if (
            (old.get("discovery") or {}).get("label_v") == feed_labels.LABEL_VERSION
            and not feed_labels.incomplete(old)
            and not vision_map.stale_feed_parts(old)
        ):
            return False  # another run labelled it meanwhile
        backup = path.with_name(f"{path.name}.before-{stamp}")
        try:
            cache.save_json(backup, old)
            cache.save_json(path, discover.installable(_refs_of(old, _user_keys(old, proposal))))
        except OSError as err:
            logger.warning(
                "Could not write the HUD preset '%s' discovered again (%s): %s", game, path, err
            )
            vision_map.mark_tried(game, tried_as, path, str(err))
            return False
        self.out[game].update(installed=True, preset=str(path), relabelled=True)
        # the first discovery's vision calls timed out: now complete
        if feed_labels.incomplete(old):
            logger.info(
                "Discovered the HUD preset for %r again now that the vision model answers (the "
                "discovery before timed out): %s; the file before is kept as %s",
                game,
                path,
                backup,
            )
            return True
        jsonout.log_warn(
            "preset_relabelled",
            f"Replaced the HUD preset for {game!r} with one labelled by the vision model (your "
            "player_tags, phrases and feed keys kept); regions you edited by hand are in the old "
            f"file, kept as {backup}",
            [path, backup],
            logger=logger,
        )
        return True

    def _maybe_regeometry(self, game: str, srcs: list[Any], existing: Any) -> dict[str, Any] | bool:
        """An installed discovered preset of footage that is not 16:9 made before discovery's px
        limits followed the picture (:func:`~cutpoint.events.discover.stale_geometry`, #1571) is
        discovered again, once, in place: the new preset keeps what the user set
        (:func:`_user_keys`) and the old file stays as
        ``<game>.json.before-geometry<GEOMETRY_VERSION>``. A preset the vision model labelled is
        only discovered again when the model answers and labels the new one (else its labels
        would be lost); one that gives none is recorded
        (:func:`cutpoint.events.hud_map.mark_tried`) and not tried again while the preset file
        and the model stay the same. Returns the new discovery's proposal; else whether it was
        tried (the preset stays)."""
        path = getattr(existing, "path", None)
        if path is None or getattr(existing, "source", "") != "discovered":
            return False
        try:
            folder = Path(path).resolve().parent
            ours = {
                cutpoint_paths.presets_dir().resolve(),
                (self.project / "hud_presets").resolve(),
            }
        except OSError:
            return False
        old = cache.load_json(path)
        if folder not in ours or not discover.stale_geometry(old):
            return False
        info = discover.probe(srcs[0].io_path) if srcs else None
        if info is None or hud.is_ref_aspect(info.width, info.height):
            return False  # this run's picture is not the one the preset was made on
        if not _model_labelled(old):
            tried_as = f"none|geometry{discover.GEOMETRY_VERSION}"
            if vision_map.tried(game, tried_as, path):
                return False
            proposal = self._discover(game, srcs, None, install=False, regeometry=True)
            return (
                proposal if self._install_regeometry(game, existing, proposal, tried_as) else True
            )
        mapper = self.hud_mapper
        if self.labeler is None or mapper is None or not mapper.usable(top_up=True):
            return False
        tried_as = f"{mapper.model}|geometry{discover.GEOMETRY_VERSION}"
        if vision_map.tried(game, tried_as, path):
            return False
        self.make_ocr.release()
        if self.before_top_up is not None:
            self.before_top_up()
        proposal: dict[str, Any] | None = None
        try:
            why = mapper.ready()
            if why is None:
                proposal = self._discover(game, srcs, None, install=False, regeometry=True)
                why = _no_labels(proposal)
        finally:
            mapper.release()
        if why is None and proposal is not None:
            return (
                proposal if self._install_regeometry(game, existing, proposal, tried_as) else True
            )
        if why is not None and self._timed_out(proposal):
            self._retry_later(
                game,
                tried_as,
                path,
                why,
                proposal,
                f"The HUD preset '{game}' stays as it was discovered",
            )
        elif why is not None:
            self._not_tried(
                game, tried_as, path, why, f"The HUD preset '{game}' stays as it was discovered"
            )
        return True

    def _install_regeometry(
        self, game: str, existing: Any, proposal: dict[str, Any], tried_as: str
    ) -> bool:
        """Write the preset of a discovery on the picture (:meth:`_maybe_regeometry`) over the
        installed one at ``existing.path``, with what the user set in it, and keep the old file
        beside it (WARNING ``preset_rediscovered``). False when the old one cannot be read, was
        discovered again meanwhile, or a file cannot be written (WARNING, once: recorded as
        ``tried_as`` with :func:`cutpoint.events.hud_map.mark_tried`, so later runs skip it while
        the preset file stays the same)."""
        path = Path(existing.path)
        old = cache.load_json(path)
        if not isinstance(old, dict) or not discover.stale_geometry(old):
            return False  # unreadable, or another run discovered it again meanwhile
        backup = path.with_name(f"{path.name}.before-geometry{discover.GEOMETRY_VERSION}")
        try:
            cache.save_json(backup, old)
            cache.save_json(path, discover.installable(_refs_of(old, _user_keys(old, proposal))))
        except OSError as err:
            logger.warning(
                "Could not write the HUD preset '%s' discovered again (%s): %s; it is not "
                "discovered again until the preset file changes",
                game,
                path,
                err,
            )
            vision_map.mark_tried(game, tried_as, path, str(err))
            return False
        self.out[game].update(installed=True, preset=str(path), rediscovered=True)
        jsonout.log_warn(
            "preset_rediscovered",
            f"Replaced the HUD preset for {game!r} with one discovered again on the picture "
            "inside the black bars (your player_tags, phrases and feed keys kept); regions you "
            f"edited by hand are in the old file, kept as {backup}",
            [path, backup],
            logger=logger,
        )
        return True

    def _maybe_top_up(
        self, game: str, srcs: list[Any], existing: Any, proposal: dict[str, Any] | None
    ) -> None:
        """An installed discovered preset without a vision HUD map gets one, once (#1069). A
        preset a vision timeout left incomplete is not topped up: it is discovered again whole
        (:meth:`_maybe_relabel`, #1086)."""
        mapper = self.hud_mapper
        if existing.path is not None and feed_labels.incomplete(cache.load_json(existing.path)):
            return
        if mapper is None or not vision_map.wants_top_up(existing, cutpoint_paths.presets_dir()):
            return
        if getattr(mapper, "maps", True) is False:
            # hud_map off (#1485): no model check, no call, nothing recorded as tried
            mapper.say_off()
            return
        if not (
            mapper.usable(top_up=True) and not vision_map.tried(game, mapper.model, existing.path)
        ):
            return
        self.make_ocr.release()
        if self.before_top_up is not None:
            self.before_top_up()
        got = proposal
        try:
            # the model is loaded (on a GPU) before the minutes of discovery it is for
            why = None if proposal is not None else mapper.ready()
            if why is None:
                got = proposal or self._discover(game, srcs, existing, topping=True)
                # a map from answers a timeout cut short is not added: asked again (#1086)
                why = (
                    "the vision model timed out"
                    if feed_labels.incomplete(got)
                    else self._top_up(game, srcs, existing, got)
                )
        finally:
            mapper.release()
        if why is not None and self._timed_out(got):
            self._retry_later(
                game,
                mapper.model,
                existing.path,
                why,
                got,
                f"No vision HUD map for the preset '{game}'",
            )
        elif why is not None:
            self._not_tried(
                game, mapper.model, existing.path, why, f"No vision HUD map for the preset '{game}'"
            )

    def _top_up(
        self, game: str, srcs: list[Any], existing: Any, proposal: dict[str, Any] | None
    ) -> str | None:
        """Add the vision HUD map of ``proposal`` (a discovery over the existing preset) to the
        installed discovered preset ``existing`` (:func:`cutpoint.events.hud_map.top_up`),
        written atomically. Returns why there was no map to add (the model answered for no
        frame, or the discovery had none); None when it was added, or the preset was topped up
        meanwhile or cannot be read or written (WARNING)."""
        disc = (proposal or {}).get("discovery") or {}
        got = disc.get("hud_map")
        if not got:
            return "the vision model gave no HUD map"
        if existing.path is None:
            return None
        data = cache.load_json(existing.path)
        if not isinstance(data, dict):
            return None
        mapped = (data.get("discovery") or {}).get("hud_map")
        if mapped is not None and not vision_map.stale_empty_map(mapped):
            return None  # another run topped it up meanwhile
        ids = set(disc.get("frames") or [])
        folder = hud.discovery_dir(self.project, game)
        recs = discover.read_ocr_samples(folder / "ocr.jsonl")
        # the records carry no picture: give a letterboxed source's its own, as the main pass does
        picked = discover._add_pictures(
            [f for f in recs if f["id"] in ids], srcs, folder / "frames"
        )
        frames = discover.gameplay_frames(picked, self.params)
        new, changes = vision_map.top_up(data, got, frames)
        try:
            cache.save_json(existing.path, new)
        except OSError as err:
            logger.warning(
                "Could not add the vision HUD map to the preset '%s' (%s): %s",
                game,
                existing.path,
                err,
            )
            return None
        if game in self.out:
            self.out[game]["topped_up"] = changes
        done = "; ".join(f"{k} {', '.join(v)}" for k, v in changes.items() if v)
        logger.info(
            "Topped up the HUD preset '%s' with the vision HUD map (%s): %s",
            game,
            done or "no region changed",
            existing.path,
        )
        return None

    @staticmethod
    def _add_fit_ref(game: str, path: Path | None, ref: Any) -> None:
        """Give an existing preset the fresh grid ``fit_ref`` of a forced discovery (the HUD
        fit check); every other key stays as it is. A ref of too little evidence is not
        written; a preset that cannot be written is left as it is (WARNING)."""
        if path is None or not _ref_enough(ref):
            return
        data = cache.load_json(path)
        if not isinstance(data, dict):
            return
        disc = data.get("discovery", {})
        if not isinstance(disc, dict) or disc.get("fit_ref") == ref:
            return
        data["discovery"] = disc | {"fit_ref": ref}
        try:
            cache.save_json(path, data)
        except OSError as err:
            logger.warning(
                "Could not add the HUD fit check to the preset '%s' (%s): %s", game, path, err
            )
            return
        logger.info(
            "Added the HUD fit check to the preset '%s' (its regions are unchanged): %s", game, path
        )

    def _install_marked(self, game: str, proposal: dict[str, Any]) -> None:
        """:meth:`_install_preset`, an error of which is noted as an install failure (not a
        discovery one: the discovery itself succeeded), re-raised unchanged."""
        try:
            self._install_preset(game, proposal)
        except LowMemoryError:
            raise
        except Exception as err:
            _mark_ocr_failure(err, self.sources, discovery=False, install=True)
            raise

    def _install_preset(self, game: str, proposal: dict[str, Any]) -> None:
        """Write a discovered preset (its record in ``out`` says where)."""
        if self.scope == "project":
            folder = self.project / "hud_presets"
        else:
            folder = cutpoint_paths.presets_dir()
        folder.mkdir(parents=True, exist_ok=True)
        # only a preset in another spelling counts (one that appeared meanwhile, or a misfit
        # key's): the run has used its discovery folder already, a twin of it is no obstacle
        if twins := hud._twins(check_game_key(game), self.project, ("HUD preset",)):
            _, other, path = twins[0]
            logger.warning(
                "Not installing the discovered HUD preset for %r: a HUD preset named %r exists "
                "(%s), which differs only in case or Unicode form; the discovery is kept in %s; "
                "remove or rename that preset and run the discovery again",
                game,
                other,
                path,
                hud.discovery_dir(self.project, game),
            )
            return
        target = hud.key_path(folder, game, ".json")
        old = cache.load_json(target) if target.is_file() else None
        if isinstance(old, dict) and hud.stale_mapping(old):
            # a preset made with an older frame mapping: keep it aside and carry over what
            # the user set in it; the new regions replace the old ones
            # named after the mapping it replaces, so an earlier backup is never overwritten
            mapping = (old.get("discovery") or {}).get("mapping") or 1
            backup = target.with_suffix(f".json.mapping{mapping}")
            target.replace(backup)
            proposal = _user_keys(old, proposal)
            logger.warning(
                "Replaced the HUD preset for %r (made with an older frame mapping); the old "
                "file is kept as %s",
                game,
                backup,
            )
        cache.save_json(target, discover.installable(proposal))
        self.out[game].update(installed=True, preset=str(target))
        logger.info(
            "Installed discovered HUD preset for %r: %s (edit it to calibrate)", game, target
        )

    # ---- the HUD fit check

    def _per_source(
        self, recs: list[dict[str, Any]], srcs: list[Any]
    ) -> dict[str, list[dict[str, Any]]]:
        """The gameplay frames among OCR records, per source path."""
        paths = {discover.src_key(s): str(s.path) for s in srcs}
        got: dict[str, list[dict[str, Any]]] = {}
        for f in discover.gameplay_frames(recs, self.params):
            if discover._src(f) in paths:
                got.setdefault(paths[discover._src(f)], []).append(f)
        return got

    @contextlib.contextmanager
    def _fit_check(self, game: str) -> Iterator[None]:
        """The HUD fit check's steps: an error (not out of memory) is noted as a fit-check
        failure, not a discovery one, so the run's WARNING names the right step. The fit check
        runs before any source is read by the OCR layer, so every source is not read."""
        try:
            yield
        except LowMemoryError:
            raise
        except Exception as err:
            name = "this game" if game == "game" else game
            memguard.raise_if_out_of_memory(err, "the HUD fit check", name)
            if ocr_failure(err) is None:
                _mark_ocr_failure(err, self.sources, discovery=False, fit=True)
            raise

    def _fit_frames(
        self, game: str, proposal: dict[str, Any] | None, srcs: list[Any], tested: list[Any]
    ) -> dict[str, list[dict[str, Any]]]:
        """Gameplay frames per source: this run's discovery records, and a sample of their own
        for ``tested`` sources with too few; each with its picture when it is not 16:9
        (:func:`~cutpoint.events.discover._add_pictures`, #1591)."""
        got: dict[str, list[dict[str, Any]]] = {}
        ids = set(((proposal or {}).get("discovery") or {}).get("frames") or [])
        if ids:
            folder = hud.discovery_dir(self.project, game)
            recs = [f for f in discover.read_ocr_samples(folder / "ocr.jsonl") if f["id"] in ids]
            got = self._per_source(discover._add_pictures(recs, srcs, folder / "frames"), srcs)
        need = [s for s in tested if len(got.get(str(s.path), [])) < game_fit.TOP_UP_FRAMES]
        if need:
            logger.debug("HUD fit check for %r: sampling %d source(s)", game, len(need))
            folder = hud.key_path(self.project / "discovery" / "_fit", game)
            try:
                recs = game_fit.sample_frames(need, folder, self.params, make_engine=self.make_ocr)
                recs = discover._add_pictures(recs, need, folder / "frames")
            except LowMemoryError:
                raise
            except Exception as err:
                memguard.raise_if_out_of_memory(
                    err, "the HUD fit check", f"{game}: {', '.join(s.name for s in need)}"
                )
                raise
            for path, frames in self._per_source(recs, need).items():
                got.setdefault(path, []).extend(frames)
        return got

    def _preset_ref(self, game: str, preset: Any) -> tuple[Any, bool]:
        """The ``fit_ref`` of ``preset`` and whether it is compared in reference cells.

        A ref without ``picture`` of a preset not known to be of 16:9 footage
        (``discovery.source_resolution``) was made before fit_refs kept their picture (#1591):
        it is made again once from this project's discovery records of that preset
        (:meth:`_refreshed_ref`, no OCR; written as :meth:`_add_fit_ref` does, its regions
        unchanged). Without them it stays and is compared in reference cells, as before (True):
        it never makes a misfit of a source for its picture."""
        data = cache.load_json(preset.path) if preset.path else None
        disc = data.get("discovery") if isinstance(data, dict) else None
        disc = disc if isinstance(disc, dict) else {}
        ref = disc.get("fit_ref")
        if not game_fit.valid_ref(ref) or "picture" in ref or _made_on_16_9(disc):
            return ref, False
        fresh = self._refreshed_ref(game, ref)
        if fresh is None:
            return ref, True
        self._add_fit_ref(game, preset.path, fresh)
        return fresh, False

    def _refreshed_ref(self, game: str, ref: dict[str, Any]) -> dict[str, Any] | None:
        """``ref`` (a preset's ``fit_ref`` without ``picture``) made again on the pictures of
        the OCR records it was made from: this project's ``discovery/<game>`` when its
        ``proposal.json`` has that ref, every record and saved frame is still there, of this
        frame mapping, and of a source of this run. None otherwise, or with too little
        evidence."""
        folder = hud.discovery_dir(self.project, game)
        prop = cache.load_json(folder / "proposal.json")
        disc = prop.get("discovery") if isinstance(prop, dict) else None
        if not isinstance(disc, dict) or disc.get("fit_ref") != ref:
            return None
        ids = {str(i) for i in disc.get("frames") or []}
        recs = [f for f in discover.read_ocr_samples(folder / "ocr.jsonl") if f["id"] in ids]
        if not ids or {f["id"] for f in recs} != ids:
            return None
        frames = folder / "frames"
        srcs = {discover.src_key(s): s for s in self.sources}
        keys = {discover._src(f) for f in recs}
        if not keys <= srcs.keys() or any(
            f.get("ref_v") != hud.REF_VERSION
            or not isinstance(f.get("frame"), str)
            or not (frames / f["frame"]).is_file()
            for f in recs
        ):
            return None
        recs = discover._add_pictures(recs, [srcs[k] for k in sorted(keys)], frames)
        fresh = game_fit.profile(
            discover.gameplay_frames(recs, self.params), self.params.min_score
        ).ref()
        return fresh if _ref_enough(fresh) else None

    def _persist(self) -> None:
        """Save the decisions made so far (each as soon as it is made: an interrupted run
        keeps them), with the date groups of their folders. A source's ``feed_from`` mark
        (:meth:`rediscover_feed`) is kept."""
        entries, groups = hud.load_game_keys(self.project), hud.load_game_groups(self.project)
        for path, (key, fit) in self.decided.items():
            old = entries.get(hud.source_id(path)) or {}
            entries[hud.source_id(path)] = {
                "tag": hud.source_tag(path),
                "guess": self.guesses[path],
                "key": key,
                "fit": fit.record() if fit is not None else None,
            }
            if old.get("feed_from"):  # moved once for a misplaced feed: never again (#1491)
                entries[hud.source_id(path)]["feed_from"] = old["feed_from"]
            self._record_footage(
                path,
                key,
                "misfit" if fit is not None and not fit.ok else "fit",
                old.get("feed_from") or None,
            )
            folder, stem = hud.date_group(path, self.project)
            if stem is not None:
                groups[folder] = stem
        hud.save_game_keys(self.project, entries, groups)

    def _made_from(self, key: str, s: Any) -> bool:
        """Whether the preset ``key`` was discovered from source ``s``: the OCR records of
        this project's ``discovery/<key>/proposal.json`` (an installed preset keeps none,
        A647); False when that file is missing or unreadable."""
        ids = discover.proposal_frames(hud.discovery_dir(self.project, key) / "proposal.json")
        prefix = f"{discover.src_key(s)}@"
        return isinstance(ids, list) and any(str(i).startswith(prefix) for i in ids)


def _ref_enough(ref: Any) -> bool:
    """Whether ``ref`` is a grid ``fit_ref`` of enough evidence to be written into a preset."""
    return (
        game_fit.valid_ref(ref)
        and bool(ref["grid"])
        and isinstance(ref.get("frames"), int)
        and isinstance(ref.get("boxes"), int)
        and ref["frames"] >= game_fit.MIN_FRAMES
        and ref["boxes"] >= game_fit.MIN_BOXES
    )


def _lead_picture(profs: dict[str, Any], keys: list[str]) -> Picture:
    """The picture most gameplay frames of the profiles ``keys`` show (FULL without frames)."""
    pics: Counter[Picture] = Counter()
    for k in keys:
        pics[profs[k].pic] += profs[k].frames
    return max(pics, key=lambda p: pics[p]) if +pics else FULL


def _pooled(profs: dict[str, Any], keys: list[str], pic: Picture) -> game_fit.Profile:
    """The sum of the profiles ``keys`` of picture ``pic`` (and those without frames): a
    ``fit_ref`` never pools two pictures (#1591)."""
    group = game_fit.Profile()
    for k in keys:
        if not profs[k].frames or game_fit.same_picture(profs[k].pic, pic):
            group += profs[k]
    return group


def _made_on_16_9(disc: dict[str, Any]) -> bool:
    """Whether a preset's ``discovery`` says it was made from 16:9 footage
    (``source_resolution``)."""
    res = disc.get("source_resolution")
    return (
        isinstance(res, list)
        and len(res) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in res)
        and hud.is_ref_aspect(res[0], res[1])
    )


def _in_reference(got: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """``got`` without the records' pictures: their boxes counted in reference cells, as
    before fit_refs kept their picture (#1591)."""
    return {
        path: [{k: v for k, v in f.items() if k != "picture"} for f in frames]
        for path, frames in got.items()
    }


def _relabel_stamp(data: Any) -> str:
    """What a preset is discovered again for (:meth:`DiscoverRun._maybe_relabel`), as its attempt
    record and backup name say it: ``feedparts<FEED_PARTS_VERSION>`` when only its kill feed is
    older (:func:`~cutpoint.events.hud_map.stale_feed_parts`, #1706), else
    ``label<LABEL_VERSION>``."""
    disc = data.get("discovery") if isinstance(data, dict) else None
    current = (
        isinstance(disc, dict)
        and disc.get("label_v") == feed_labels.LABEL_VERSION
        and not feed_labels.incomplete(data)
    )
    if current and vision_map.stale_feed_parts(data):
        return f"feedparts{vision_map.FEED_PARTS_VERSION}"
    return f"label{feed_labels.LABEL_VERSION}"


def _no_labels(proposal: dict[str, Any]) -> str | None:
    """Why a discovery made anew for the vision model's labels cannot replace a preset: a vision
    timeout (:func:`~cutpoint.events.feed_labels.incomplete`), or no labels; None when it can."""
    if feed_labels.incomplete(proposal):
        return "the vision model timed out"
    if (proposal.get("discovery") or {}).get("label_v") != feed_labels.LABEL_VERSION:
        return "the vision model gave no labels"
    return None


def _model_labelled(data: Any) -> bool:
    """Whether the preset ``data`` has what the vision model gave: labels, a HUD map or regions
    of its own."""
    disc = data.get("discovery") if isinstance(data, dict) else None
    if not isinstance(disc, dict):
        return False
    if disc.get("labels") or disc.get("hud_map") or disc.get("label_v") is not None:
        return True
    return any(
        isinstance(r, dict) and r.get("origin") == "vision" for r in data.get("regions") or []
    )


def _refs_of(old: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    """``proposal`` with the ``fit_ref`` of the preset ``old`` it replaces (#1603). The fit
    check of the run that discovers it tests its sources against the old reference: the new
    ``fit_ref`` (made from this run's own frames) would score every source 1.0. Without an old
    one, the new discovery's is dropped, so the sources are checked against each other."""
    disc = proposal.get("discovery")
    if not isinstance(disc, dict):
        return proposal
    old_disc = old.get("discovery")
    if not isinstance(old_disc, dict):
        old_disc = {}
    disc = {k: v for k, v in disc.items() if k != "fit_ref"}
    ref = old_disc.get("fit_ref")
    # Only a reference the fit check can use: not the per-region ``occ`` of an earlier version,
    # and no picture-less ref of a preset not made on 16:9 (it would be read as 16:9).
    if game_fit.valid_ref(ref) and ("picture" in ref or _made_on_16_9(old_disc)):
        disc["fit_ref"] = ref
    return proposal | {"discovery": disc}


def _user_keys(old: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    """A discovery's ``proposal`` with what the user set in the preset ``old`` it replaces:
    :data:`USER_PRESET_KEYS` and the ``feed`` keys (``row_notices`` is discovery's, so only the
    new discovery sets it)."""
    proposal = proposal | {k: old[k] for k in USER_PRESET_KEYS if k in old}
    if isinstance(old.get("feed"), dict):
        kept = {k: v for k, v in old["feed"].items() if k != "row_notices"}
        proposal["feed"] = kept | (proposal.get("feed") or {})
    return proposal
