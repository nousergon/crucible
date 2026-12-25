"""Three readings that no longer gate phase 2 but are still measured.

`live_saturdays_first_attempt_ok`, `zero_human_mutating_calls` and `pages_within_ceiling` could
only turn green by waiting. The gate keeps exactly the other seven clauses, the three still
render as board rows, and the autonomy clause keeps its protections.
"""

from __future__ import annotations

import datetime as dt

import pytest

import crucible.board as board_module
import crucible.gate as gate_module
from crucible.board import (
    RED_STATES,
    SOURCES,
    STANDING_SLO_DECLARATIONS,
    HumanTouchReading,
    _check_standing_declarations,
    _standing_rows,
    build_board,
)
from crucible.gate import (
    CLAUSE_FUNCTION_PREFIX,
    GATE_DELIVERABLES,
    GATES,
    STANDING_SLOS,
    evaluate,
    standing_slo_clauses,
)
from crucible.store import LocalStore

#: A Friday, so `weekly_anchor` resolves without a holiday walk-back.
FRIDAY = dt.date(2026, 9, 11)

#: Phase 2's clauses in registration order, written out because a derived set would prove nothing.
PHASE2_CLAUSES_AFTER_THE_RULING: tuple[str, ...] = (
    "replays_ok",
    "pages_commissioned",
    "two_page_conditions_on_real_channel",
    "transient_retry_class_in_runner",
    "fault_injection_against_scheduled_path",
    "runbook_in_readme",
    "aws_cost_within_ceiling",
)

#: The three readings the ruling took off the gate.
REMOVED_FROM_THE_GATE: tuple[str, ...] = (
    "live_saturdays_first_attempt_ok",
    "zero_human_mutating_calls",
    "pages_within_ceiling",
)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path)


def _touch(count: int = 0, *, measured: bool = True) -> HumanTouchReading:
    return HumanTouchReading(
        month="2026-09",
        count=count,
        actions=(),
        detail=f"{count} human mutating call(s) over 2026-09-01..2026-09-11",
        measured=measured,
    )


class TestThePhase2ClauseSetIsExactlyTheSeven:
    def test_the_gate_grades_the_seven_and_nothing_else(self, store, monkeypatch) -> None:
        monkeypatch.setattr(gate_module, "_ce_client", _raising)
        monkeypatch.setattr(gate_module, "_s3_client", _raising)
        result = evaluate(store, gate="phase2", trading_day=FRIDAY)
        assert tuple(c.name for c in result.clauses) == PHASE2_CLAUSES_AFTER_THE_RULING

    @pytest.mark.parametrize("name", REMOVED_FROM_THE_GATE)
    def test_no_registered_gate_grades_a_removed_clause(self, name, store, monkeypatch) -> None:
        """Removed from phase 2, and not quietly re-homed on another rung."""
        monkeypatch.setattr(gate_module, "_ce_client", _raising)
        monkeypatch.setattr(gate_module, "_s3_client", _raising)
        for gate in GATES:
            result = evaluate(store, gate=gate, trading_day=FRIDAY)
            assert name not in {c.name for c in result.clauses}

    def test_the_clause_functions_still_exist(self) -> None:
        """Removed from the gate, never deleted: the ruling kept the readings,
        and a deletion is the change that stops measuring."""
        for name in REMOVED_FROM_THE_GATE:
            assert callable(getattr(gate_module, f"{CLAUSE_FUNCTION_PREFIX}{name}"))

    def test_coverage_still_grades_all_six_deliverables(self, store, monkeypatch) -> None:
        """None of the three graded a declared deliverable, so removing them leaves coverage
        unchanged.
        """
        monkeypatch.setattr(gate_module, "_ce_client", _raising)
        monkeypatch.setattr(gate_module, "_s3_client", _raising)
        result = evaluate(store, gate="phase2", trading_day=FRIDAY)
        total = len(GATE_DELIVERABLES["phase2"])
        # Derived from `gate.PHASES`: `tests/test_no_stale_tracker_literals.py` forbids a literal
        # here.
        tracker = next(p.tracker for p in gate_module.PHASES if p.gate == "phase2")
        assert result.coverage == f"grades all {total} of {total} {tracker} deliverables"


class TestTheStandingReader:
    def test_it_returns_exactly_the_declared_slos(self, store) -> None:
        names = tuple(c.name for c in standing_slo_clauses(store, trading_day=FRIDAY))
        assert names == STANDING_SLOS

    def test_it_reads_the_same_window_width_the_gate_does(self, store, monkeypatch) -> None:
        """The page ceiling is defined over phase 2's window; another span would be a different
        claim.
        """
        seen: list[list[dt.date]] = []
        original = gate_module._window

        def _record(trading_day, weeks):
            window = original(trading_day, weeks)
            seen.append(window)
            return window

        monkeypatch.setattr(gate_module, "_window", _record)
        standing_slo_clauses(store, trading_day=FRIDAY)
        assert seen and all(len(w) == gate_module.PHASE2_WINDOW_WEEKS for w in seen)

    def test_a_reader_returning_the_wrong_set_is_refused(self, store, monkeypatch) -> None:
        """Shows the guard firing."""
        monkeypatch.setattr(gate_module, "STANDING_SLOS", ("something_else",))
        with pytest.raises(gate_module.ClauseMisconfiguredError):
            standing_slo_clauses(store, trading_day=FRIDAY)


class TestTheThreeRowsRender:
    def test_standing_is_a_declared_source(self) -> None:
        assert "standing" in SOURCES

    def test_all_three_rows_are_on_a_built_board(self, store) -> None:
        board = build_board(store, trading_day=FRIDAY, human_touch=_touch())
        ids = {row.id for row in board.rows}
        assert "standing:human_touch_count" in ids
        for name in STANDING_SLOS:
            assert f"standing:{name}" in ids

    def test_every_standing_row_names_an_artifact_and_says_what_red_means(self, store) -> None:
        rows = _standing_rows(store, FRIDAY.isoformat(), _touch())
        assert len(rows) == 4
        for row in rows:
            assert row.source == "standing"
            assert row.artifact.strip()
            assert row.means_when_red.strip()

    def test_an_unmet_standing_row_is_red_and_gates_no_phase(self, store) -> None:
        """The whole point of the ruling: the number still reads RED, and the
        phase row beside it is unaffected by it."""
        rows = {r.id: r for r in _standing_rows(store, FRIDAY.isoformat(), _touch(count=3))}
        assert rows["standing:human_touch_count"].state == "UNMET"
        assert rows["standing:human_touch_count"].red
        # An empty store has never run a live Saturday, so the live row is red too.
        assert rows["standing:live_saturdays_first_attempt_ok"].state in RED_STATES

    def test_a_count_nobody_could_take_is_never_green(self, store) -> None:
        """`measured=False` is "we could not check", and a zero we could not
        verify must never render as a clean month."""
        row = next(
            r
            for r in _standing_rows(store, FRIDAY.isoformat(), _touch(measured=False))
            if r.id == "standing:human_touch_count"
        )
        assert row.state == "UNMEASURABLE"
        assert row.red

    def test_the_autonomy_row_never_names_the_archive_uri(self, store, monkeypatch) -> None:
        """The board is published; the archive bucket is an infrastructure
        identifier this tree does not carry."""
        monkeypatch.setenv("CRUCIBLE_CLOUDTRAIL_ARCHIVE", "s3://a-real-looking-bucket/trail")
        row = next(
            r
            for r in _standing_rows(store, FRIDAY.isoformat(), _touch())
            if r.id == "standing:human_touch_count"
        )
        assert "a-real-looking-bucket" not in row.artifact
        assert "a-real-looking-bucket" not in row.detail

    def test_the_row_reuses_the_reading_rather_than_walking_the_archive_again(
        self, store, monkeypatch
    ) -> None:
        """One archive, one number. A second walk would put two answers to
        one question on one page."""

        def _forbidden(*_a, **_k):
            raise AssertionError("the standing row must not re-read the CloudTrail archive")

        monkeypatch.setattr(board_module, "_read_human_touch_count", _forbidden)
        rows = _standing_rows(store, FRIDAY.isoformat(), _touch())
        assert any(r.id == "standing:human_touch_count" for r in rows)

    def test_a_declaration_table_out_of_step_with_the_slos_is_refused(self) -> None:
        with pytest.raises(ValueError, match="renders nowhere"):
            _check_standing_declarations(("live_saturdays_first_attempt_ok", "a_new_slo"))

    def test_every_declared_slo_has_a_row_declaration(self) -> None:
        assert set(STANDING_SLOS) == set(STANDING_SLO_DECLARATIONS)


class TestTheAutonomyClauseSurvivesAsAReading:
    """The anti-gaming properties are what the clause is FOR; losing them to
    a change that only removed a consequence would be the real regression."""

    def test_it_is_absent_from_the_standing_reader_by_design(self) -> None:
        """Not an omission: `crucible.board._read_human_touch_count` reads the
        same archive through the same counter over a trailing month."""
        assert "zero_human_mutating_calls" not in STANDING_SLOS

    def test_it_still_derives_its_own_earliest_satisfiable_floor(self) -> None:
        """A change made an hour before the reading must still leave the window without a full
        weekly cycle.
        """
        change = dt.date(2026, 9, 10)
        day = gate_module.autonomy_earliest_satisfiable_render_day(change)
        assert day > change
        assert gate_module.weekly_anchor(day) > change

    def test_it_is_still_contained_like_every_other_clause(self) -> None:
        """An unregistered clause read by a board row must not take the render down."""
        clause = gate_module._clause_zero_human_mutating_calls(_RaisingStore(), [FRIDAY])
        assert clause.unmeasurable is True
        assert clause.met is False


class _RaisingStore:
    def list_keys(self, *_a, **_k):
        raise RuntimeError("denied")

    def read(self, *_a, **_k):
        raise RuntimeError("denied")


def _raising(*_a, **_k):
    raise RuntimeError("no AWS client is constructed in these tests")
