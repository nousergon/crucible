"""The board must not be worse than no board.

A row may never vanish silently, no row may be green without data, `UNMEASURABLE` (we could not
ask) must stay distinct from `UNMET` (the answer is no), and the digest reports changes only.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import json
import pathlib
import re
from abc import ABC
from typing import Any

import pytest
from pydantic import ValidationError

from crucible.board import (
    BOARD_CONSOLE_STATE,
    BOARD_STATES,
    COMPONENT_BOARD_STATE,
    GREY_STATES,
    LADDER_BOARD_STATE,
    READER_ARTIFACTS,
    READERS,
    RED_STATES,
    SOURCES,
    Board,
    BoardRow,
    Declaration,
    board_delta,
    board_payload,
    build_board,
    load_declarations,
    pointer_may_move,
    read_declaration,
)
from crucible.calendar import previous_trading_day
from crucible.components import load_registry
from crucible.console.classify import STATES as COMPONENT_STATES
from crucible.console.classify import Classification
from crucible.gate import LADDER_STATES, PHASES, evaluate
from crucible.keys import acceptance_reading_key, gate_key
from crucible.models import BoardCurrentDocument
from crucible.store import LocalStore, Store

ACCEPTANCE_SUITE = (
    pathlib.Path(__file__).parent / "acceptance" / "test_plan_section_2_objectives.py"
)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path)


@pytest.fixture
def declarations():
    return load_declarations()


# ── The vocabulary is total, in both directions ───────────────────────────


class TestTheVocabularyIsTotal:
    def test_every_board_state_is_red_grey_or_met(self) -> None:
        """A state in none of the three buckets would be taken for progress."""
        assert RED_STATES | GREY_STATES | {"MET"} == set(BOARD_STATES)
        assert not RED_STATES & GREY_STATES

    def test_unmeasurable_is_red_and_is_not_unmet(self) -> None:
        assert "UNMEASURABLE" in RED_STATES
        assert "UNMEASURABLE" != "UNMET"

    def test_no_board_state_renders_as_healthy_except_met(self) -> None:
        """The specific failure this surface exists to make impossible."""
        healthy = {s for s, console in BOARD_CONSOLE_STATE.items() if console == "HEALTHY"}
        assert healthy == {"MET"}, (
            f"{sorted(healthy - {'MET'})} would render GREEN on the console. Rendering "
            "no data as green is the one thing this board must never do."
        )

    @pytest.mark.parametrize("state", LADDER_STATES)
    def test_every_ladder_state_maps_onto_the_board(self, state) -> None:
        assert LADDER_BOARD_STATE[state] in BOARD_STATES

    @pytest.mark.parametrize("state", COMPONENT_STATES)
    def test_every_component_state_maps_onto_the_board(self, state) -> None:
        assert COMPONENT_BOARD_STATE[state] in BOARD_STATES

    def test_a_component_that_ran_and_measured_nothing_is_not_met(self) -> None:
        """`UNREPORTED` is the classifier's "ran ok, measured nothing"."""
        assert COMPONENT_BOARD_STATE["UNREPORTED"] in RED_STATES

    def test_the_only_component_state_that_earns_met_is_healthy(self) -> None:
        met = {s for s, board in COMPONENT_BOARD_STATE.items() if board == "MET"}
        assert met == {"HEALTHY"}


# ── The row set is DERIVED, and cannot shrink quietly ─────────────────────


class TestTheRowSetIsDerived:
    def test_every_declaration_source_contributes_rows(self, store, declarations) -> None:
        board = build_board(store, declarations=declarations)
        sources = {row.source for row in board.rows}
        assert sources == set(SOURCES), (
            f"the board is missing rows from {sorted(set(SOURCES) - sources)}. A source "
            "contributing nothing is indistinguishable from a source nobody wired."
        )

    def test_every_phase_in_the_ladder_declaration_has_a_row(self, store) -> None:
        board = build_board(store)
        ids = {row.id for row in board.rows}
        for phase in PHASES:
            assert f"phase:{phase.id}" in ids

    def test_every_registry_component_has_a_row(self, store) -> None:
        board = build_board(store)
        ids = {row.id for row in board.rows}
        for name in load_registry():
            assert f"component:{name}" in ids, (
                f"{name} is registered and has no board row — the registry is a source "
                "of the row set, not a list the board may sample from"
            )

    def test_a_removed_component_row_shrinks_the_board_and_that_is_visible(self, store) -> None:
        """Deleting a declaration must show in the digest as a vanished row, not just a smaller
        board.
        """
        registry = load_registry()
        victim = sorted(registry)[0]
        full = build_board(store, registry=registry)
        shrunk = build_board(store, registry={k: v for k, v in registry.items() if k != victim})

        assert len(shrunk.rows) == len(full.rows) - 1
        deltas = board_delta(full.to_dict(), shrunk)
        vanished = [d for d in deltas if d.kind == "vanished"]
        assert [d.id for d in vanished] == [f"component:{victim}"], (
            "a declaration that disappeared must be reported as VANISHED. A board that "
            "just renders one row fewer looks exactly like a board where everything is "
            "fine, which is the failure this instrument exists to prevent."
        )
        assert "VANISHED" in vanished[0].describe()

    def test_a_ladder_missing_a_declared_phase_raises(self, store) -> None:
        """A dropped phase is a defect in the producer, so it raises instead of reading
        UNMEASURED.
        """

        class _Row:
            def __init__(self, phase):
                self.phase = phase
                self.state = "UNMEASURED"
                self.gate_state = "UNMEASURED"
                self.detail = "stub"
                self.read_on = None

        class _Ladder:
            rows = [_Row(p) for p in PHASES[:-1]]

        with pytest.raises(ValueError, match="missing phase row"):
            build_board(store, ladder=_Ladder())


class TestTheEarliestSatisfiableRow:
    """The row naming when a gated phase can next read MET, and its setback check, which never
    pages.
    """

    def _phase2(self):
        return next(p for p in PHASES if p.gate == "phase2")

    def test_no_reading_renders_unmeasured(self, store) -> None:
        board = build_board(store)
        phase = self._phase2()
        row = next(r for r in board.rows if r.id == f"phase:{phase.id}:earliest-satisfiable")
        assert row.state == "UNMEASURED"
        assert row.setback is None

    def test_a_dated_unmet_clause_names_the_date_and_the_clause(self, store) -> None:
        from crucible.gate import Clause, GateResult

        phase = self._phase2()
        earliest = dt.date(2026, 9, 19)
        day = dt.date(2026, 9, 11)
        reading = GateResult(
            gate="phase2",
            trading_day=day,
            window=[day],
            clauses=[
                Clause(
                    "zero_human_mutating_calls",
                    "req",
                    False,
                    "d",
                    (),
                    earliest_satisfiable=earliest,
                )
            ],
        )
        board = build_board(store, trading_day=day, readings={"phase2": reading})
        row = next(r for r in board.rows if r.id == f"phase:{phase.id}:earliest-satisfiable")
        assert row.state == "UNMET"
        assert "2026-09-19" in row.detail
        assert "zero_human_mutating_calls" in row.detail
        assert row.setback is None

    def test_a_fully_met_gate_reads_met(self, store) -> None:
        from crucible.gate import Clause, GateResult

        phase = self._phase2()
        day = dt.date(2026, 9, 11)
        reading = GateResult(
            gate="phase2", trading_day=day, window=[day], clauses=[Clause("c", "req", True, "d")]
        )
        board = build_board(store, trading_day=day, readings={"phase2": reading})
        row = next(r for r in board.rows if r.id == f"phase:{phase.id}:earliest-satisfiable")
        assert row.state == "MET"

    def test_a_backward_move_is_detected_recorded_and_never_pages(self, store) -> None:
        """A setback against the stored previous render is recorded in `setback` and `detail`; the
        row's state stays UNMET.
        """
        from crucible.gate import Clause, GateResult, gate_key

        phase = self._phase2()
        prev_day = dt.date(2026, 9, 10)
        curr_day = dt.date(2026, 9, 11)
        store.put_bytes(
            gate_key("phase2", prev_day.isoformat()),
            json.dumps({"gate": "phase2", "earliest_satisfiable": "2026-09-19"}).encode("utf-8"),
        )
        reading = GateResult(
            gate="phase2",
            trading_day=curr_day,
            window=[curr_day],
            clauses=[
                Clause(
                    "zero_human_mutating_calls",
                    "req",
                    False,
                    "d",
                    (),
                    earliest_satisfiable=dt.date(2026, 9, 26),
                )
            ],
        )
        board = build_board(store, trading_day=curr_day, readings={"phase2": reading})
        row = next(r for r in board.rows if r.id == f"phase:{phase.id}:earliest-satisfiable")
        assert row.state == "UNMET"
        assert row.setback is not None
        assert row.setback["previous_earliest_satisfiable"] == "2026-09-19"
        assert row.setback["current_earliest_satisfiable"] == "2026-09-26"
        assert "SETBACK" in row.detail

    def test_a_forward_move_is_not_a_setback(self, store) -> None:
        from crucible.gate import Clause, GateResult, gate_key

        phase = self._phase2()
        prev_day = dt.date(2026, 9, 10)
        curr_day = dt.date(2026, 9, 11)
        store.put_bytes(
            gate_key("phase2", prev_day.isoformat()),
            json.dumps({"gate": "phase2", "earliest_satisfiable": "2026-09-26"}).encode("utf-8"),
        )
        reading = GateResult(
            gate="phase2",
            trading_day=curr_day,
            window=[curr_day],
            clauses=[
                Clause(
                    "zero_human_mutating_calls",
                    "req",
                    False,
                    "d",
                    (),
                    earliest_satisfiable=dt.date(2026, 9, 19),
                )
            ],
        )
        board = build_board(store, trading_day=curr_day, readings={"phase2": reading})
        row = next(r for r in board.rows if r.id == f"phase:{phase.id}:earliest-satisfiable")
        assert row.setback is None
        assert "SETBACK" not in row.detail


class TestTheSetbackCauseIsReadLazily:
    """Finding a setback's cause walks the CloudTrail archive, which takes minutes. It must be read
    only when there is a setback, and at most once per render, or the render times out.
    """

    _PREV = dt.date(2026, 9, 10)
    _CURR = dt.date(2026, 9, 11)

    def _render(self, store, monkeypatch, *, previous: str, current: dt.date) -> tuple[Any, list]:
        from crucible import gate as gate_module
        from crucible.gate import Clause, GateResult

        calls: list[Store] = []

        def _counting_provenance(s: Store) -> str:
            calls.append(s)
            return "the stack apply at 2026-09-10T19:49Z"

        monkeypatch.setattr(gate_module, "last_system_change_provenance", _counting_provenance)
        readings = {}
        for phase in PHASES:
            if phase.gate is None:
                continue
            store.put_bytes(
                gate_key(phase.gate, self._PREV.isoformat()),
                json.dumps({"gate": phase.gate, "earliest_satisfiable": previous}).encode("utf-8"),
            )
            readings[phase.gate] = GateResult(
                gate=phase.gate,
                trading_day=self._CURR,
                window=[self._CURR],
                clauses=[Clause("c", "req", False, "d", (), earliest_satisfiable=current)],
            )
        assert len(readings) > 1, "the at-most-once assertion needs several gated phases"
        board = build_board(store, trading_day=self._CURR, readings=readings)
        rows = [r for r in board.rows if r.id.endswith(":earliest-satisfiable")]
        assert len(rows) == len(readings)
        return rows, calls

    def test_no_setback_reads_no_provenance(self, store, monkeypatch) -> None:
        rows, calls = self._render(
            store, monkeypatch, previous="2026-09-26", current=dt.date(2026, 9, 19)
        )
        assert all(r.setback is None for r in rows)
        assert calls == []

    def test_setbacks_in_every_phase_read_provenance_once(self, store, monkeypatch) -> None:
        rows, calls = self._render(
            store, monkeypatch, previous="2026-09-19", current=dt.date(2026, 9, 26)
        )
        assert len(calls) == 1
        for row in rows:
            assert row.setback is not None
            assert row.setback["cause"] == "the stack apply at 2026-09-10T19:49Z"
            assert "cause: the stack apply at 2026-09-10T19:49Z" in row.detail


class TestTheObjectivesMatchTheAcceptanceSuite:
    """Every objective has an acceptance test and every acceptance class has a board row."""

    @staticmethod
    def _acceptance_classes() -> set[str]:
        tree = ast.parse(ACCEPTANCE_SUITE.read_text())
        return {
            node.name
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test")
        }

    def test_the_parse_found_classes_at_all(self) -> None:
        """Fails closed. An empty parse would make both directions vacuous."""
        assert len(self._acceptance_classes()) >= 5

    def test_every_objective_names_a_class_that_exists(self, declarations) -> None:
        classes = self._acceptance_classes()
        for row_id, declaration in declarations.objectives.items():
            assert declaration.clause_class in classes, (
                f"objective {row_id} names {declaration.clause_class!r}, which is not a "
                "class in the acceptance suite — the objective is declared and untested"
            )

    def test_every_acceptance_class_has_an_objective_row(self, declarations) -> None:
        declared = {d.clause_class for d in declarations.objectives.values()}
        orphans = self._acceptance_classes() - declared
        assert not orphans, (
            f"{sorted(orphans)} are tested and appear on no board row. A check nobody "
            "can see on the board is a check that can pass or fail unnoticed."
        )


# ── Reading: four outcomes, three of them red ─────────────────────────────


class TestReadingIsHonestAboutWhatItCouldNotDo:
    """The four ways a read can end, three of them red, shown on `attribution_table_is_complete`."""

    @staticmethod
    def _declaration(**overrides) -> Declaration:
        base = {
            "id": "attribution",
            "source": "objective",
            "title": "a probe",
            "surface": "crucible/board",
            "reader": "attribution_table_is_complete",
            "artifact": "report/{trading_day}/attribution.json",
            "means_when_red": "the table is incomplete",
        }
        return Declaration(**{**base, **overrides})

    @staticmethod
    def _table(rows: int, *, blind: int = 0, day: str = "2026-08-28") -> bytes:
        """A table in the shape the real producer writes.

        Statuses come from the `krepis.metrics.derive_status` family;
        `TestTheAttributionReaderMatchesItsRealProducer` checks them against real output.
        """
        body = [
            {"name": f"row{i}", "status": "N/A-NOT-RUN", "value": None}
            if i < blind
            else {"name": f"row{i}", "status": "GREEN", "value": 0.5}
            for i in range(rows)
        ]
        return json.dumps(
            {"trading_day": day, "generated_utc": "2026-08-28T00:00:00Z", "rows": body}
        ).encode()

    def _read(self, store, day="2026-08-28"):
        return read_declaration(store, self._declaration(), day)

    def test_an_absent_artifact_is_unmeasured_and_names_the_key(self, store) -> None:
        reading = self._read(store)
        assert reading.state == "UNMEASURED"
        assert "report/2026-08-28/attribution.json" in reading.detail

    def test_a_read_failure_is_unmeasurable_not_unmet(self, store, monkeypatch) -> None:
        """A credential error must not look like an unmet objective."""

        def _denied(_key):
            raise PermissionError("AccessDenied")

        monkeypatch.setattr(store, "exists", _denied)
        reading = self._read(store)
        assert reading.state == "UNMEASURABLE"
        assert "AccessDenied" in reading.detail

    def test_a_document_that_does_not_answer_the_question_is_unmeasurable(self, store) -> None:
        store.put_bytes(
            "report/2026-08-28/attribution.json",
            json.dumps({"trading_day": "2026-08-28", "something_else": True}).encode(),
        )
        reading = self._read(store)
        assert reading.state == "UNMEASURABLE"
        assert "rows" in reading.detail

    def test_a_document_for_another_day_is_unmeasured_not_met(self, store) -> None:
        """Keys are per trading day, so a document stamped with another day was filed under the
        wrong key.
        """
        store.put_bytes(
            "report/2026-08-28/attribution.json",
            self._table(len(_attribution_rows()), day="2019-01-04"),
        )
        reading = self._read(store)
        assert reading.state == "UNMEASURED"
        assert "2019-01-04" in reading.detail

    def test_a_complete_table_is_met_and_carries_its_provenance(self, store) -> None:
        store.put_bytes("report/2026-08-28/attribution.json", self._table(len(_attribution_rows())))
        reading = self._read(store)
        assert reading.state == "MET"
        assert reading.last_read == "2026-08-28T00:00:00Z", (
            "a MET row with no provenance is a green dot that cannot say when it was "
            "last true, which is the state I9837 deliverable 3 exists to forbid"
        )

    def test_a_short_table_is_unmet(self, store) -> None:
        store.put_bytes(
            "report/2026-08-28/attribution.json", self._table(len(_attribution_rows()) - 1)
        )
        assert self._read(store).state == "UNMET"

    def test_a_full_table_of_blank_rows_is_unmet_not_met(self, store) -> None:
        """Every row present but none measuring anything would read green if only rows were
        counted.
        """
        n = len(_attribution_rows())
        store.put_bytes("report/2026-08-28/attribution.json", self._table(n, blind=n))
        reading = self._read(store)
        assert reading.state == "UNMET"
        assert "measured nothing" in reading.detail

    def test_a_row_with_a_measured_status_but_a_null_value_is_not_met(self, store) -> None:
        """A null value is not a measurement, whatever the status says."""
        n = len(_attribution_rows())
        document = json.loads(self._table(n))
        document["rows"][0]["value"] = None
        store.put_bytes("report/2026-08-28/attribution.json", json.dumps(document).encode())
        assert self._read(store).state == "UNMET"

    def test_planned_is_declared_never_inferred_from_absence(self, store) -> None:
        """The same missing artifact is UNMEASURED (red) with a reader and PLANNED (grey) with
        `reader: null`. Only the declaration tells them apart.
        """
        planned = self._declaration(reader=None, planned_because="no producer yet")
        assert read_declaration(store, planned, "2026-08-28").state == "PLANNED"
        assert self._read(store).state == "UNMEASURED"


def _attribution_rows():
    from crucible.report import ROWS

    return ROWS


class TestNoDeclarationInventsAKey:
    """A declared key that no producer writes would read UNMEASURED forever, and look like a real
    gap.
    """

    def test_every_reader_declares_the_artifact_it_resolves(self) -> None:
        assert set(READERS) == set(READER_ARTIFACTS), (
            "a reader with no declared artifact template cannot be checked against the "
            "key it really derives, which is how the human-facing string drifts"
        )

    def test_every_declared_artifact_matches_the_key_its_reader_uses(self, declarations) -> None:
        """The board.yaml string must equal the key the reader resolves for a sample day."""
        day = "2026-08-28"
        for declaration in declarations.all.values():
            if declaration.reader is None:
                continue
            expected = READER_ARTIFACTS[declaration.reader].replace("{trading_day}", day)
            assert declaration.artifact.replace("{trading_day}", day) == expected, (
                f"{declaration.id} declares artifact {declaration.artifact!r}, but its "
                f"reader resolves {READER_ARTIFACTS[declaration.reader]!r}"
            )

    def test_the_attribution_reader_uses_the_owning_modules_key_function(self) -> None:
        from crucible.report import attribution_key

        assert READER_ARTIFACTS["attribution_table_is_complete"].replace(
            "{trading_day}", "2026-08-28"
        ) == attribution_key("2026-08-28")

    def test_a_declaration_naming_an_unregistered_reader_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not registered"):
            Declaration(
                id="x",
                source="objective",
                title="t",
                surface="s",
                reader="no_such_reader",
                artifact="k",
                means_when_red="r",
            )

    # Numbers in `board.yaml` prose that restate a gate constant. The file is loaded with no
    # templating, so these tests stop the prose drifting when a constant changes.

    def test_the_phase2_saturday_window_is_not_retyped(self, declarations) -> None:
        from crucible.gate import PHASE2_LIVE_SATURDAYS, PHASE2_REPLAY_SATURDAYS

        body = declarations.all["autonomy"].planned_because
        long_form = f"{PHASE2_LIVE_SATURDAYS} live plus {PHASE2_REPLAY_SATURDAYS} replayed"
        short_form = f"{PHASE2_LIVE_SATURDAYS} live + {PHASE2_REPLAY_SATURDAYS} replayed"
        assert long_form in body, (
            f"board.yaml's autonomy row no longer matches "
            f"PHASE2_LIVE_SATURDAYS={PHASE2_LIVE_SATURDAYS!r}/"
            f"PHASE2_REPLAY_SATURDAYS={PHASE2_REPLAY_SATURDAYS!r} "
            f"(expected {long_form!r} in {body!r})"
        )
        assert short_form in body, (
            f"board.yaml's autonomy row restates the ruled §6.1 gate as prose that no "
            f"longer matches the constants (expected {short_form!r} in {body!r})"
        )

    def test_the_v1_teardown_counts_match_the_phase4_deliverable(self, declarations) -> None:
        """The Lambda and alarm counts are hand-written in both `board.yaml` and
        `gate.PHASE4_DELIVERABLES`, so the two copies must agree.
        """
        from crucible.gate import PHASE4_DELIVERABLES

        deliverable = next(d for d in PHASE4_DELIVERABLES if d.id == "lambdas_and_alarms_removed")
        statement = declarations.all["v1_resources_deleted"].title
        counts = re.findall(r"\d+", deliverable.summary)
        assert counts, f"gate.PHASE4_DELIVERABLES {deliverable.id!r} names no digits to check"
        for count in counts:
            assert count in statement, (
                f"board.yaml's v1_resources_deleted row {statement!r} does not carry "
                f"{count!r}, present in gate.py's own deliverable summary "
                f"{deliverable.summary!r}"
            )

    def test_the_aws_cost_ceiling_matches_the_phase4_constant(self, declarations) -> None:
        from crucible.gate import PHASE4_MAX_TOTAL_USD

        statement = declarations.all["aws_cost_under_ceiling"].title
        ceiling = f"${PHASE4_MAX_TOTAL_USD:.0f}"
        assert ceiling in statement, (
            f"board.yaml's aws_cost_under_ceiling row {statement!r} does not match "
            f"PHASE4_MAX_TOTAL_USD={PHASE4_MAX_TOTAL_USD!r} (expected {ceiling!r})"
        )


class TestTheDeclarationSchemaIsClosed:
    @staticmethod
    def _declaration(**overrides) -> Declaration:
        base = {
            "id": "x",
            "source": "objective",
            "title": "t",
            "surface": "s",
            "reader": "attribution_table_is_complete",
            "artifact": "report/{trading_day}/attribution.json",
            "means_when_red": "r",
        }
        return Declaration(**{**base, **overrides})

    def test_a_planned_row_must_say_why(self) -> None:
        with pytest.raises(ValueError, match="planned_because"):
            self._declaration(reader=None)

    def test_a_row_cannot_be_both_measured_and_not_built(self) -> None:
        with pytest.raises(ValueError, match="both measured and not built"):
            self._declaration(planned_because="also planned")

    def test_every_row_must_say_what_red_means(self) -> None:
        with pytest.raises(ValueError, match="means_when_red"):
            self._declaration(means_when_red="   ")

    def test_every_row_must_name_an_artifact_even_when_planned(self) -> None:
        """A PLANNED row must name what it waits for, or it looks like a forgotten row."""
        with pytest.raises(ValueError, match="names no artifact"):
            self._declaration(reader=None, planned_because="p", artifact="  ")

    def test_an_unknown_source_is_refused(self) -> None:
        with pytest.raises(ValueError, match="source"):
            self._declaration(source="invented")

    def test_an_unknown_yaml_field_is_refused(self, tmp_path) -> None:
        """A mistyped key that was ignored would leave a row measuring nothing while looking
        configured.
        """
        document = tmp_path / "board.yaml"
        document.write_text(
            "version: 1\n"
            "objectives:\n"
            "  a:\n"
            "    statement: s\n"
            "    surface: crucible/board\n"
            "    reader: null\n"
            "    artifact: k\n"
            "    planned_because: p\n"
            "    read: k\n"
            "    means_when_red: r\n"
            "cutover:\n"
            "  b:\n"
            "    statement: s\n"
            "    surface: crucible/board\n"
            "    reader: null\n"
            "    artifact: k\n"
            "    planned_because: p\n"
            "    means_when_red: r\n"
        )
        load_declarations.cache_clear()
        try:
            with pytest.raises(ValueError, match="unknown field"):
                load_declarations(document)
        finally:
            load_declarations.cache_clear()


# ── Rows say how they know, and what red means ────────────────────────────


class TestEveryRowIsActionable:
    def test_every_row_names_the_artifact_it_reads(self, store) -> None:
        for row in build_board(store).rows:
            assert row.artifact.strip()

    def test_every_row_says_how_it_knows(self, store) -> None:
        for row in build_board(store).rows:
            assert row.detail.strip()

    def test_every_row_says_what_red_means(self, store) -> None:
        for row in build_board(store).rows:
            assert row.means_when_red.strip()

    def test_a_row_with_no_artifact_is_refused(self) -> None:
        with pytest.raises(ValueError, match="names no artifact"):
            BoardRow(
                id="x",
                source="objective",
                title="t",
                state="UNMET",
                detail="d",
                surface="s",
                artifact="  ",
                means_when_red="r",
            )

    def test_a_row_with_an_invented_state_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a board state"):
            BoardRow(
                id="x",
                source="objective",
                title="t",
                state="PROBABLY_FINE",
                detail="d",
                surface="s",
                artifact="a",
                means_when_red="r",
            )

    def test_the_id_scheme_is_source_prefixed_and_unique(self, store) -> None:
        rows = build_board(store).rows
        ids = [row.id for row in rows]
        assert len(ids) == len(set(ids)), "a duplicate row id would silently merge two rows"
        for row in rows:
            assert row.id.startswith(f"{row.source}:")


class TestTheBoardIsRedOnDayOne:
    def test_an_empty_store_yields_no_met_rows(self, store) -> None:
        """A board that is green over an empty store would be green over an outage."""
        board = build_board(store)
        assert board.met == [], [r.id for r in board.met]

    def test_the_counts_include_the_zeroes(self, store) -> None:
        counts = build_board(store).counts()
        assert set(counts) == set(BOARD_STATES), (
            "a state missing from the counts reads as 'not applicable' and is "
            "indistinguishable from a state the producer stopped being able to compute"
        )

    def test_the_headline_is_the_red_count_not_the_green_one(self, store) -> None:
        document = json.loads(board_payload(build_board(store)))
        assert document["red_count"] == len(build_board(store).red)
        assert document["red_count"] > 0

    def test_the_payload_round_trips(self, store) -> None:
        document = json.loads(board_payload(build_board(store)))
        assert document["schema_version"] == "board.v1"
        assert len(document["rows"]) == document["row_count"]

    def test_the_payload_round_trips_through_the_typed_document(self, store) -> None:
        """The written board, read back as JSON, must validate: the next render reads it as
        `previous`.
        """
        document = json.loads(board_payload(build_board(store)))
        parsed = BoardCurrentDocument.model_validate(document)
        assert parsed.trading_day == document["trading_day"]
        assert len(parsed.rows) == document["row_count"]


# ── The digest reports deltas ─────────────────────────────────────────────


def _board(**states) -> Board:
    return Board(
        trading_day="2026-09-02",
        generated_at="2026-09-02T00:00:00Z",
        rows=[
            BoardRow(
                id=row_id,
                source="objective",
                title="t",
                state=state,
                detail="d",
                surface="s",
                artifact="a",
                means_when_red="r",
            )
            for row_id, state in states.items()
        ],
    )


class TestTheDigestReportsDeltas:
    def test_the_first_ever_board_reports_no_deltas(self) -> None:
        """Otherwise the first digest would list every row as `appeared`."""
        assert board_delta(None, _board(a="UNMET")) == []

    def test_an_unchanged_board_reports_nothing(self) -> None:
        before = _board(a="UNMET", b="PLANNED")
        assert board_delta(before.to_dict(), _board(a="UNMET", b="PLANNED")) == []

    def test_a_row_going_green_is_earned(self) -> None:
        deltas = board_delta(_board(a="UNMET").to_dict(), _board(a="MET"))
        assert [d.kind for d in deltas] == ["earned"]

    def test_a_row_going_red_from_green_is_lost(self) -> None:
        deltas = board_delta(_board(a="MET").to_dict(), _board(a="UNMET"))
        assert [d.kind for d in deltas] == ["lost"]

    def test_unmeasurable_is_a_move_not_an_earn(self) -> None:
        """Going from UNMET to UNMEASURABLE means we can no longer ask, which is not progress."""
        deltas = board_delta(_board(a="UNMET").to_dict(), _board(a="UNMEASURABLE"))
        assert [d.kind for d in deltas] == ["moved"]

    def test_a_new_row_appears_and_a_dropped_row_vanishes(self) -> None:
        deltas = board_delta(_board(a="UNMET").to_dict(), _board(b="UNMET"))
        assert {d.kind for d in deltas} == {"vanished", "appeared"}

    def test_a_regression_offset_by_a_gain_is_still_reported(self) -> None:
        """A digest that compared counts would show a loss and a gain as no change."""
        before = _board(a="MET", b="UNMET").to_dict()
        deltas = board_delta(before, _board(a="UNMET", b="MET"))
        assert {d.id for d in deltas} == {"a", "b"}

    def test_a_row_missing_state_raises_named_rather_than_a_bare_keyerror(self) -> None:
        """A malformed previous board raises a `ValidationError` at the boundary, not a bare
        `KeyError`.
        """
        before = _board(a="UNMET").to_dict()
        del before["rows"][0]["state"]
        with pytest.raises(ValidationError, match="state"):
            board_delta(before, _board(a="MET"))

    def test_a_row_running_or_armed_in_either_board_is_not_a_delta(self) -> None:
        """RUNNING and ARMED render UNMEASURED, so a board drawn before a job's deadline would
        report the row as lost and the next one would report it as earned.
        """

        def component(row_id: str, state: str, component_state: str | None) -> BoardRow:
            return BoardRow(
                id=row_id,
                source="component",
                title="t",
                state=state,
                detail="d",
                surface="s",
                artifact="a",
                means_when_red="r",
                component_state=component_state,
            )

        def board(*rows: BoardRow) -> Board:
            return Board(
                trading_day="2026-09-02", generated_at="2026-09-02T00:00:00Z", rows=list(rows)
            )

        before = board(
            component("running", "MET", "HEALTHY"),
            component("armed", "UNMEASURED", "ARMED"),
            component("real", "MET", "HEALTHY"),
            component("legacy", "MET", None),
        ).to_dict()
        after = board(
            component("running", "UNMEASURED", "RUNNING"),
            component("armed", "MET", "HEALTHY"),
            component("real", "UNMET", "FAILED"),
            component("legacy", "UNMEASURED", None),
        )
        assert [(d.id, d.kind) for d in board_delta(before, after)] == [
            ("legacy", "lost"),
            ("real", "lost"),
        ]

    def test_a_component_row_carries_its_classifier_state_through_the_document(
        self,
    ) -> None:
        row = BoardRow(
            id="component:gate",
            source="component",
            title="t",
            state="UNMEASURED",
            detail="d",
            surface="s",
            artifact="a",
            means_when_red="r",
            component_state="RUNNING",
        )
        document = Board(
            trading_day="2026-09-02", generated_at="2026-09-02T00:00:00Z", rows=[row]
        ).to_dict()
        assert document["rows"][0]["component_state"] == "RUNNING"
        assert BoardCurrentDocument.model_validate(document).rows[0].component_state == "RUNNING"

    def test_a_component_state_outside_the_classifier_vocabulary_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a classifier state"):
            BoardRow(
                id="component:gate",
                source="component",
                title="t",
                state="UNMEASURED",
                detail="d",
                surface="s",
                artifact="a",
                means_when_red="r",
                component_state="PENDING",
            )


def _refusing_store(tmp_path) -> LocalStore:
    """A store whose every declared mutator raises.

    Refusals come from `Store.MUTATORS`, so a mutator added there is refused without an edit
    here. One left out of it fails `test_the_mutator_declaration_partitions_the_interface`.
    """

    class _Refusing(LocalStore):
        pass

    for name in Store.MUTATORS:

        def _refuse(*_args, _name: str = name, **_kwargs):
            raise AssertionError(f"build_board wrote via {_name}")

        setattr(_Refusing, name, _refuse)
    return _Refusing(tmp_path)


class TestTheProducerNeverRunsWhatItGrades:
    def test_build_board_only_reads_the_store(self, tmp_path) -> None:
        """A producer that could write while grading could satisfy a clause it is measuring."""
        build_board(_refusing_store(tmp_path))

    @pytest.mark.parametrize("name", Store.MUTATORS)
    def test_the_double_really_refuses_each_declared_mutator(self, tmp_path, name) -> None:
        """If the double let a write through, the test above would pass while checking nothing."""
        refusing = _refusing_store(tmp_path)
        with pytest.raises(AssertionError, match=name):
            getattr(refusing, name)("k", "etag", b"{}")

    def test_the_mutator_declaration_partitions_the_interface(self) -> None:
        """Every public `Store` method is in `MUTATORS` or `READERS`, so a new write cannot be
        missed.
        """
        # The whole MRO, because `vars(Store)` would miss a public write inherited from a base or
        # mixin.
        inherited = set(dir(ABC)) | set(dir(object))
        public = {
            name
            for name in dir(Store)
            if not name.startswith("_")
            and name not in inherited
            and callable(getattr(Store, name, None))
        }
        declared = set(Store.MUTATORS) | set(Store.READERS)
        assert public, "no public methods found on Store — this derivation has gone blind"
        unclassified = public - declared
        assert not unclassified, (
            f"{sorted(unclassified)} are on Store and in neither MUTATORS nor READERS. "
            "Every method must be declared one or the other: an unclassified method is "
            "one `_refusing_store` will not refuse, which makes every read-only "
            "assertion in this class blind to it."
        )
        phantom = declared - public
        assert not phantom, (
            f"{sorted(phantom)} are declared on Store and do not exist — a stale entry "
            "makes the partition look complete while covering nothing."
        )
        assert not (set(Store.MUTATORS) & set(Store.READERS))


class TestAReplayDoesNotClobberThePointer:
    """Rendering an older day must not move `board/current.json`, which the fleet console reads.

    The dated board is always written; only the pointer is guarded.
    """

    @staticmethod
    def _board(day: str) -> Board:
        return Board(trading_day=day, generated_at="2026-09-02T00:00:00Z", rows=[])

    def test_the_first_board_may_move_the_pointer(self) -> None:
        may, _ = pointer_may_move(None, self._board("2026-08-28"))
        assert may

    def test_a_newer_board_may_move_the_pointer(self) -> None:
        may, _ = pointer_may_move(self._board("2026-08-28").to_dict(), self._board("2026-09-01"))
        assert may

    def test_the_same_day_may_move_the_pointer(self) -> None:
        """A same-day re-render is a refresh, not a regression."""
        may, _ = pointer_may_move(self._board("2026-09-01").to_dict(), self._board("2026-09-01"))
        assert may

    def test_a_replay_may_not_move_the_pointer_backwards(self) -> None:
        may, reason = pointer_may_move(
            self._board("2026-09-01").to_dict(), self._board("2026-08-28")
        )
        assert not may
        assert "2026-09-01" in reason and "2026-08-28" in reason

    def test_a_malformed_incumbent_raises_named_rather_than_moving_or_refusing_silently(
        self,
    ) -> None:
        """A document missing `trading_day` was read fine but has the wrong shape, so it raises a
        `ValidationError` naming the field instead of quietly holding the pointer.
        """
        incumbent = self._board("2026-08-28").to_dict()
        del incumbent["trading_day"]
        with pytest.raises(ValidationError, match="trading_day"):
            pointer_may_move(incumbent, self._board("2026-08-28"))

    def test_an_unknown_field_on_the_incumbent_raises(self) -> None:
        """A key this producer never wrote means somebody edited the file."""
        incumbent = self._board("2026-08-28").to_dict()
        incumbent["not_a_real_field"] = True
        with pytest.raises(ValidationError, match="not_a_real_field"):
            pointer_may_move(incumbent, self._board("2026-08-28"))


class TestTheDeclarationsFileItself:
    def test_every_cutover_predicate_is_individually_readable(self, declarations) -> None:
        """One combined phase-4 row would hide which of the four predicates is still outstanding."""
        assert len(declarations.cutover) == 4
        for declaration in declarations.cutover.values():
            assert declaration.artifact.strip(), (
                f"{declaration.id} names no artifact. A cutover predicate with nowhere "
                "to read from can never become true except by someone asserting it."
            )

    def test_every_declaration_is_frozen(self) -> None:
        assert dataclasses.fields(Declaration)
        with pytest.raises(dataclasses.FrozenInstanceError):
            declaration = Declaration(
                id="x",
                source="objective",
                title="t",
                surface="s",
                reader=None,
                artifact="k",
                means_when_red="r",
                planned_because="p",
            )
            declaration.state = "MET"  # type: ignore[attr-defined]


class TestTheComponentRowsUseTheSharedClassification:
    def test_a_supplied_classification_is_what_the_row_renders(self, store) -> None:
        registry = load_registry()
        name = sorted(registry)[0]
        board = build_board(
            store,
            registry={name: registry[name]},
            classifications={
                name: Classification(name, "HEALTHY", "ran and ended ok", trading_day="2026-09-02")
            },
        )
        row = next(r for r in board.rows if r.id == f"component:{name}")
        assert row.state == "MET"
        assert row.last_read == "2026-09-02"

    def test_an_unsupplied_classification_is_unmeasured_not_absent(self, store) -> None:
        registry = load_registry()
        name = sorted(registry)[0]
        board = build_board(store, registry={name: registry[name]}, classifications={})
        row = next(r for r in board.rows if r.id == f"component:{name}")
        assert row.state == "UNMEASURED"
        assert "unobserved, not healthy" in row.detail


def test_the_board_is_keyed_by_trading_day(store) -> None:
    board = build_board(store, now=dt.datetime(2026, 9, 2, 23, 0, tzinfo=dt.UTC))
    assert board.trading_day == "2026-09-02"


class TestTheProducerRunsWithoutTheWeeklyArc:
    """`crucible board` runs on its own schedule, so the board does not depend on phase-2 work."""

    @staticmethod
    def _run(tmp_path):
        import argparse

        from crucible.track_c import board_handler

        board_handler(argparse.Namespace(trading_day=dt.date(2026, 8, 28), store=str(tmp_path)))
        return LocalStore(tmp_path)

    def test_the_job_writes_the_json_the_page_and_the_dated_copy(self, tmp_path) -> None:
        written = self._run(tmp_path)
        for key in (
            "board/current.json",
            "board/index.html",
            "board/2026-08-28/board.json",
        ):
            assert written.exists(key), f"{key} was not written"

    def test_the_job_is_registered_as_its_own_daily_scheduled_component(self) -> None:
        component = load_registry()["board"]
        assert component.schedule == "daily"
        # There is no scheduler entry for this job; a workflow starts it.
        assert component.dispatch == "github-actions", (
            "`arc` would put the board behind the weekly driver, which is phase-2 "
            "work — six rows in components.yaml once read 'weekly, Saturday' while "
            "exactly one of them was dispatched by anything. The starter here is "
            "the `on.schedule` cron in .github/workflows/board.yml"
        )

    def test_the_row_names_the_workflow_that_starts_it(self) -> None:
        """The link is declared. Looking for `crucible board` in a `run:` body also matches a
        commented-out command.
        """
        assert load_registry()["board"].dispatch_workflow == "board.yml"

    def test_a_github_actions_row_that_names_no_workflow_is_refused(self) -> None:
        """A `github-actions` row with no workflow could not be checked against anything."""
        import dataclasses as _dc

        from crucible.components import Component as _Component

        row = load_registry()["board"]
        with pytest.raises(ValueError, match="dispatch_workflow is required"):
            _dc.replace(row, dispatch_workflow=None)
        assert isinstance(row, _Component)

    def test_a_non_github_actions_row_may_not_name_a_workflow(self) -> None:
        """Nothing reads a workflow name on a `scheduler` or `arc` row, so it could drift
        silently.
        """
        import dataclasses as _dc

        arc_row = next(r for r in load_registry().values() if r.dispatch == "arc")
        with pytest.raises(ValueError, match="forbidden on any other"):
            _dc.replace(arc_row, dispatch_workflow="board.yml")

    def test_the_workflow_named_by_the_row_is_the_one_that_actually_crons_it(self) -> None:
        """Another repository checks every row and workflow. This checks the board's here as well,
        because this is the repository that can break it.
        """
        import yaml

        named = load_registry()["board"].dispatch_workflow
        workflow = yaml.safe_load(
            (
                pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows" / named
            ).read_text(encoding="utf-8")
        )
        # YAML 1.1 parses the key `on` as True, so looking up "on" would find nothing.
        triggers = workflow[True]
        crons = [entry["cron"] for entry in triggers["schedule"]]
        assert crons == ["30 21 * * *"], (
            "the `board` row declares `dispatch: github-actions`; board.yml is "
            f"the workflow that has to carry the cron, and it has {crons}"
        )

    def test_the_board_re_renders_after_the_workflow_that_publishes_the_gate_reading(
        self,
    ) -> None:
        """The board in the morning report must be rendered after the day's gate reading.

        The trigger must match the `name:` of the workflow the registry's `gate` row declares,
        and that workflow must still have the `gate-publish` job. GitHub reports nothing when
        `workflow_run` names a workflow that does not exist.
        """
        import yaml

        workflows = pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows"
        registry = load_registry()
        board = yaml.safe_load((workflows / registry["board"].dispatch_workflow).read_text())
        gate_workflow_file = registry["gate"].dispatch_workflow
        assert registry["gate"].dispatch == "github-actions"
        gate = yaml.safe_load((workflows / gate_workflow_file).read_text())

        trigger = board[True]["workflow_run"]
        assert trigger["workflows"] == [gate["name"]]
        assert trigger["types"] == ["completed"], (
            "`completed` covers every conclusion: a failed gate publish must still "
            "produce a board that says so"
        )
        assert "gate-publish" in gate["jobs"]
        # The cron stays as a floor, and renders are serialised so a floor and a chained one cannot
        # race.
        assert [entry["cron"] for entry in board[True]["schedule"]] == ["30 21 * * *"]
        assert board["concurrency"] == {"group": "board", "cancel-in-progress": False}
        # No pull request can reach a trigger: `workflow_run` follows only `Gate close`, which has
        # no pull request trigger.
        assert set(board[True]) == {"schedule", "workflow_run", "workflow_dispatch"}
        assert not {"pull_request", "pull_request_target"} & set(gate[True])

    def test_a_red_board_is_not_a_failed_run(self, tmp_path) -> None:
        """A job that failed daily on its own correct output would be muted."""
        written = self._run(tmp_path)
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        assert manifest["status"] == "ok"
        board = json.loads(written.get_bytes("board/current.json"))
        assert board["red_count"] > 0

    def test_the_manifest_records_the_boards_own_schema_version(self, tmp_path) -> None:
        written = self._run(tmp_path)
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        versions = {o["key"]: o["schema_version"] for o in manifest["outputs"]}
        assert versions["board/current.json"] == "board.v1"

    def test_the_unmeasurable_metric_is_a_breach_and_the_red_count_is_not(self, tmp_path) -> None:
        """Red rows are expected at the start, so their count is graded OK. Unmeasurable rows never
        are, so any of them is a BREACH.

        An empty store has some, because a few phase clauses read artifacts that do not exist
        yet.
        """
        written = self._run(tmp_path)
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        by_name = {m["name"]: m for m in manifest["metrics"]}
        assert by_name["board_rows_red"]["status"] == "OK"
        assert by_name["board_rows_red"]["value"] > 0
        assert by_name["board_rows_unmeasurable"]["status"] == "BREACH"
        assert by_name["board_rows_unmeasurable"]["value"] > 0
        # The run is still `ok`: an unmeasurable row is a reading, not a failure of the job.
        assert manifest["status"] == "ok"

    def test_the_second_run_reports_deltas_rather_than_the_whole_board(self, tmp_path) -> None:
        """The first run files a `board` manifest, so on the second run the board's own row moves,
        and that is the only delta.
        """
        self._run(tmp_path)
        written = self._run(tmp_path)
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        moved = next(m for m in manifest["metrics"] if m["name"] == "board_rows_moved")
        assert moved["value"] == 1
        assert "component:board" in moved["status_reason"]

    def test_a_third_run_with_nothing_new_reports_no_movement(self, tmp_path) -> None:
        self._run(tmp_path)
        self._run(tmp_path)
        written = self._run(tmp_path)
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        moved = next(m for m in manifest["metrics"] if m["name"] == "board_rows_moved")
        assert moved["value"] == 0
        assert "no row changed state" in moved["status_reason"]

    def test_the_page_distinguishes_unmeasurable_from_unmet(self, tmp_path) -> None:
        """If every kind of red looked the same, readers would stop paying attention."""
        from crucible.board import _SWATCH

        assert len({_SWATCH[s] for s in BOARD_STATES}) == len(BOARD_STATES)
        page = self._run(tmp_path).get_bytes("board/index.html").decode()
        assert "UNMEASURABLE" in page
        assert _SWATCH["UNMEASURABLE"] != _SWATCH["UNMET"]


class TestTheDigestNeverClaimsNothingMovedOverAFailedRead:
    """A failed read of the previous board must not be published as "no row changed state"."""

    @staticmethod
    def _run(tmp_path, day):
        import argparse

        from crucible.track_c import board_handler

        board_handler(argparse.Namespace(trading_day=day, store=str(tmp_path)))
        return LocalStore(tmp_path)

    def test_an_unreadable_previous_board_is_a_breach_not_a_quiet_zero(self, tmp_path) -> None:
        self._run(tmp_path, dt.date(2026, 9, 1))
        LocalStore(tmp_path).put_bytes("board/current.json", b"{not json")
        written = self._run(tmp_path, dt.date(2026, 9, 2))
        manifest = json.loads(written.get_bytes("runs/board/2026-09-02/run.json"))
        moved = next(m for m in manifest["metrics"] if m["name"] == "board_rows_moved")
        assert moved["status"] == "BREACH"
        assert "NOT a claim that nothing moved" in moved["status_reason"]

    def test_a_replay_leaves_the_pointer_alone_and_still_writes_its_dated_board(
        self, tmp_path
    ) -> None:
        self._run(tmp_path, dt.date(2026, 9, 1))
        written = self._run(tmp_path, dt.date(2026, 8, 28))
        pointer = json.loads(written.get_bytes("board/current.json"))
        assert pointer["trading_day"] == "2026-09-01", (
            "a replay repointed board/current.json backwards — that key is what the "
            "fleet-console adapter reads"
        )
        assert written.exists("board/2026-08-28/board.json")


class TestThePhaseRowsAreActionable:
    def test_no_row_leaves_an_unsubstituted_placeholder(self, store) -> None:
        """A literal `{trading_day}` is a key nobody can look up."""
        for row in build_board(store).rows:
            assert "{trading_day}" not in row.artifact, row.id

    def test_an_unregistered_phase_says_so_rather_than_naming_a_fabricated_key(
        self, store, monkeypatch
    ) -> None:
        """Keys use the registered gate name, so a phase with no gate has no key to show.

        The phase is injected, because every real phase now has a gate.
        """
        import crucible.gate as gate_module

        phase6 = gate_module.Phase("phase6", 6, "A phase whose gate is unwritten", 9761, None)
        monkeypatch.setattr(gate_module, "PHASES", (*PHASES, phase6))
        rows = {r.id: r for r in build_board(store).rows if r.source == "phase"}
        unregistered = [phase6]
        for phase in unregistered:
            row = rows[f"phase:{phase.id}"]
            assert "no gate is registered" in row.artifact
            assert "it does not exist" in row.means_when_red


class TestADryRunDoesNotTouchThePointer:
    """`board --dry-run` must not write `board/current.json`, which the fleet console reads."""

    @staticmethod
    def _run(tmp_path, day, *, dry_run=False):
        import argparse

        from crucible.track_c import board_handler

        board_handler(argparse.Namespace(trading_day=day, store=str(tmp_path), dry_run=dry_run))
        return LocalStore(tmp_path)

    def test_a_dry_run_writes_neither_the_pointer_nor_the_page(self, tmp_path) -> None:
        written = self._run(tmp_path, dt.date(2026, 9, 1), dry_run=True)
        assert not written.exists("board/current.json")
        assert not written.exists("board/index.html")
        assert not written.exists("board/2026-09-01/board.json")

    def test_a_dry_run_files_no_run_manifest_either(self, tmp_path) -> None:
        """A manifest from a dry run would look like a real firing to `alerts.sweep` and the
        board.
        """
        written = self._run(tmp_path, dt.date(2026, 9, 1), dry_run=True)
        from crucible.manifest import manifest_key

        assert not written.exists(manifest_key("board", "2026-09-01"))

    def test_a_dry_run_does_not_overwrite_a_good_pointer(self, tmp_path) -> None:
        self._run(tmp_path, dt.date(2026, 9, 1))
        written = self._run(tmp_path, dt.date(2026, 8, 28), dry_run=True)
        assert json.loads(written.get_bytes("board/current.json"))["trading_day"] == "2026-09-01"

    def test_a_held_pointer_reports_no_comparison_rather_than_phantom_regressions(
        self, tmp_path
    ) -> None:
        """Comparing with a newer board gives false regressions, so a replay's digest says that no
        comparison was made and why.
        """
        self._run(tmp_path, dt.date(2026, 9, 1))
        written = self._run(tmp_path, dt.date(2026, 8, 28))
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        moved = next(m for m in manifest["metrics"] if m["name"] == "board_rows_moved")
        assert moved["value"] == 0
        assert "no comparison was made" in moved["status_reason"]
        assert "NOT a claim that nothing moved" in moved["status_reason"]
        assert moved["status"] == "OK", (
            "a replay is a deliberate operator action; grading it BREACH would teach the "
            "reader to discount the one status that means something"
        )


class TestBothHalvesOfTheBlindnessCheckAreTested:
    """`_row_measured_nothing` checks both the status and the value.

    `N/A-LOW-N` rows can carry a real value of 1.0 and are still not evidence, so neither check
    is enough alone.
    """

    @staticmethod
    def _row(**overrides):
        from crucible.board import _row_measured_nothing

        base = {"name": "r", "status": "OK", "value": 0.5}
        return _row_measured_nothing({**base, **overrides})

    def test_a_measured_row_is_not_blind(self) -> None:
        assert not self._row()

    def test_a_null_value_is_blind_whatever_the_status_says(self) -> None:
        assert self._row(value=None)

    @pytest.mark.parametrize(
        "status", ["N/A-NOT-RUN", "N/A-NOT-IMPL", "N/A-MISSING-INPUT", "N/A-LOW-N"]
    )
    def test_an_n_a_status_is_blind_even_carrying_a_value(self, status) -> None:
        """A check on the value alone would pass `N/A-LOW-N` with `value: 1.0`."""
        assert self._row(status=status, value=1.0)

    def test_a_row_that_is_not_a_dict_is_blind(self) -> None:
        from crucible.board import _row_measured_nothing

        assert _row_measured_nothing("not a row")

    def test_the_two_conditions_are_independently_load_bearing(self) -> None:
        """One case only the status check catches, and one only the value check catches."""
        assert self._row(status="N/A-LOW-N", value=1.0)
        assert self._row(status="OK", value=None)


class TestTheHeldPointerDeltaGuardIsTested:
    """Deltas are reported only when the pointer may move."""

    @staticmethod
    def _run(tmp_path, day, **kwargs):
        import argparse

        from crucible.track_c import board_handler

        board_handler(argparse.Namespace(trading_day=day, store=str(tmp_path), **kwargs))
        return LocalStore(tmp_path)

    def test_a_replay_publishes_no_phantom_regressions(self, tmp_path) -> None:
        """Replaying an older day must not report rows as regressed.

        One row's state is flipped in `board/current.json`, because two boards a few days apart
        otherwise agree and the test could not fail.
        """
        self._run(tmp_path, dt.date(2026, 9, 1))
        store = LocalStore(tmp_path)
        incumbent = json.loads(store.get_bytes("board/current.json"))
        flipped = next(r for r in incumbent["rows"] if r["state"] == "UNMEASURED")
        flipped["state"] = "MET"
        store.put_bytes("board/current.json", json.dumps(incumbent).encode())

        written = self._run(tmp_path, dt.date(2026, 8, 28))
        manifest = json.loads(written.get_bytes("runs/board/2026-08-28/run.json"))
        moved = next(m for m in manifest["metrics"] if m["name"] == "board_rows_moved")
        assert moved["value"] == 0, (
            f"the replay published {moved['value']} phantom delta(s) — {moved['status_reason']}"
        )
        assert "no comparison was made" in moved["status_reason"]

    def test_a_forward_step_still_reports_its_deltas(self, tmp_path) -> None:
        """The guard must not hide a real move, so this asserts the count.

        The incumbent is altered for the same reason as in the replay test.
        """
        self._run(tmp_path, dt.date(2026, 8, 28))
        store = LocalStore(tmp_path)
        incumbent = json.loads(store.get_bytes("board/current.json"))
        flipped = next(r for r in incumbent["rows"] if r["state"] == "UNMEASURED")
        flipped["state"] = "MET"
        store.put_bytes("board/current.json", json.dumps(incumbent).encode())

        written = self._run(tmp_path, dt.date(2026, 9, 1))
        manifest = json.loads(written.get_bytes("runs/board/2026-09-01/run.json"))
        moved = next(m for m in manifest["metrics"] if m["name"] == "board_rows_moved")
        assert moved["value"] > 0, (
            "a forward step must still diff — a guard that silences every delta is "
            "not a guard, it is a mute button"
        )
        assert flipped["id"] in moved["status_reason"]
        assert "no comparison was made" not in moved["status_reason"]

    def test_a_replay_does_not_leave_the_next_day_blind(self, tmp_path) -> None:
        """After a replay, the next forward board still compares with the newest real board."""
        self._run(tmp_path, dt.date(2026, 9, 1))
        self._run(tmp_path, dt.date(2026, 8, 28))
        written = LocalStore(tmp_path)
        assert json.loads(written.get_bytes("board/current.json"))["trading_day"] == "2026-09-01"


# --- `_schedule_rows`: the plan's milestones on the board ---


class TestScheduleRows:
    """`_schedule_rows` called directly, to cover the date boundary and the UNMEASURED
    fall-through.
    """

    @staticmethod
    def _row(
        phase_id: str,
        gate_state: str,
        *,
        met: int | None = None,
        total: int | None = None,
        latched_by: dict | None = None,
    ):
        # A real `PhaseRow`, because a stub would not follow new fields the reader starts to use.
        from crucible.gate import PhaseRow

        (phase,) = [p for p in PHASES if p.id == phase_id]
        return PhaseRow(
            phase=phase,
            state=gate_state,
            gate_state=gate_state,
            detail="stub",
            clauses_met=met,
            clauses_total=total,
            clauses_unmeasurable=0 if total is not None else None,
            met_ratio=None,
            read_on=None,
            blocked_by=None,
            latched_by=latched_by,
        )

    @staticmethod
    def _ladder(*rows):
        class _Ladder:
            pass

        ladder = _Ladder()
        ladder.rows = list(rows)
        return ladder

    @staticmethod
    def _schedule_row(rows_ladder, trading_day: str, milestone_id: str):
        from crucible.board import _schedule_rows

        want = f"schedule:{milestone_id}"
        (row,) = [r for r in _schedule_rows(rows_ladder, trading_day) if r.id == want]
        return row

    # -- finding 1: the deadline is the anchor day itself, not the day before --

    def test_the_anchor_day_itself_is_not_yet_overdue(self) -> None:
        """Planned for a Sunday, so the anchor is the Friday before, and that Friday is still in
        time.
        """
        ladder = self._ladder(self._row("phase1", "UNMET", met=0, total=6))
        row = self._schedule_row(ladder, "2026-09-04", "day5_replays")
        assert row.state == "PLANNED"
        assert "OVERDUE" not in row.detail

    def test_the_day_before_the_anchor_is_planned(self) -> None:
        ladder = self._ladder(self._row("phase1", "UNMET", met=0, total=6))
        row = self._schedule_row(ladder, "2026-09-03", "day5_replays")
        assert row.state == "PLANNED"
        assert "OVERDUE" not in row.detail

    def test_the_day_after_the_anchor_is_overdue(self) -> None:
        ladder = self._ladder(self._row("phase1", "UNMET", met=0, total=6))
        row = self._schedule_row(ladder, "2026-09-05", "day5_replays")
        assert row.state == "UNMET"
        assert row.detail.startswith("OVERDUE")

    def test_a_saturday_milestone_is_not_overdue_on_its_friday_anchor(self) -> None:
        """Planned for a Saturday, so it cannot be overdue on the Friday before."""
        ladder = self._ladder(self._row("phase2", "UNMET", met=1, total=5))
        row = self._schedule_row(ladder, "2026-09-11", "live1")
        assert row.state == "PLANNED"
        assert "OVERDUE" not in row.detail

    def test_a_saturday_milestone_is_overdue_the_monday_after(self) -> None:
        ladder = self._ladder(self._row("phase2", "UNMET", met=1, total=5))
        row = self._schedule_row(ladder, "2026-09-14", "live1")
        assert row.state == "UNMET"
        assert row.detail.startswith("OVERDUE")

    def test_the_overdue_detail_quotes_the_plans_own_calendar_date(self) -> None:
        """The text must show the plan's own date, not only the anchored session, so a reader can
        check it.
        """
        ladder = self._ladder(self._row("phase2", "UNMET", met=1, total=5))
        row = self._schedule_row(ladder, "2026-09-14", "live1")
        assert "2026-09-12" in row.detail

    # -- finding 2: an UNMEASURED phase reading is never rendered as a breach --

    def test_an_unmeasured_phase_reading_renders_unmeasured_past_its_due_date(self) -> None:
        """A phase that reads UNMEASURED stays so past its due date, never UNMET or OVERDUE."""
        ladder = self._ladder(self._row("phase2", "UNMEASURED"))
        row = self._schedule_row(ladder, "2026-09-14", "live1")
        assert row.state == "UNMEASURED"
        assert not row.detail.startswith("OVERDUE")
        assert "phase2" in row.detail

    def test_an_unmeasured_phase_reading_renders_unmeasured_before_its_due_date(self) -> None:
        ladder = self._ladder(self._row("phase2", "UNMEASURED"))
        row = self._schedule_row(ladder, "2026-09-05", "live1")
        assert row.state == "UNMEASURED"

    def test_an_unmeasured_reading_never_asserts_a_breach(self) -> None:
        """The exact defect: UNMET is an assertion the milestone was missed,
        derived from a reading that does not exist."""
        ladder = self._ladder(self._row("phase2", "UNMEASURED"))
        row = self._schedule_row(ladder, "2026-09-14", "live1")
        assert row.state != "UNMET"

    # -- the MET and PLANNED paths, and the no-ladder-supplied path --

    def test_a_met_phase_renders_met_regardless_of_date(self) -> None:
        ladder = self._ladder(self._row("phase1", "MET", met=6, total=6))
        row = self._schedule_row(ladder, "2026-09-01", "day5_replays")
        assert row.state == "MET"

    def test_a_latched_phase_renders_met_even_when_its_live_gate_regressed(self) -> None:
        """Once a phase has exited, its milestone stays met. A later regression has its own row."""
        latch = {
            "key": "gates/phase1/closing.json",
            "trading_day": "2026-09-08",
            "commit": "c06e4efb90c31b6b84e5e4d4925688ee2ea99054",
            "clauses_met": 6,
            "clauses_total": 6,
        }
        ladder = self._ladder(self._row("phase1", "UNMET", met=3, total=6, latched_by=latch))
        row = self._schedule_row(ladder, "2026-10-13", "day5_replays")
        assert row.state == "MET"

    def test_no_ladder_supplied_renders_unmeasured(self) -> None:
        from crucible.board import _schedule_rows

        (row,) = [r for r in _schedule_rows(None, "2026-09-14") if r.id == "schedule:live1"]
        assert row.state == "UNMEASURED"


# --- The page is the detailed artifact ---


class TestThePageIsTheDetailedArtifact:
    """The Telegram message is truncated, so the page must show everything it drops and must state
    what is absent.
    """

    DAY = dt.date(2026, 8, 28)

    @staticmethod
    def _page(tmp_path, *, acceptance: dict[str, Any] | None = None) -> str:
        import argparse

        from crucible.track_c import board_handler

        store = LocalStore(tmp_path)
        if acceptance is not None:
            store.put_bytes(
                acceptance_reading_key(TestThePageIsTheDetailedArtifact.DAY.isoformat()),
                json.dumps(acceptance).encode(),
            )
        board_handler(
            argparse.Namespace(
                trading_day=TestThePageIsTheDetailedArtifact.DAY, store=str(tmp_path)
            )
        )
        return store.get_bytes("board/index.html").decode()

    def test_every_source_kind_is_grouped_onto_the_page(self, tmp_path) -> None:
        page = self._page(tmp_path)
        for source in SOURCES:
            assert f"<h2>{source} (" in page, f"the {source} rows are not grouped on the page"

    def test_every_row_carries_its_store_key_and_when_it_was_last_read(self, tmp_path) -> None:
        """Each row shows its key and its read time. The header must say `last read`, which is the
        field shown, not `generated at`.
        """
        page = self._page(tmp_path)
        assert "<th>store key</th>" in page
        assert "<th>last read</th>" in page
        assert "<th>generated at</th>" not in page, (
            "the column renders row.last_read; a `generated at` header misnames every cell"
        )
        # Unread rows say so in words, because an empty cell looks like a formatting gap.
        assert "never read" in page

    def test_a_phase_row_carries_every_clause_with_its_own_state_and_reason(self, tmp_path) -> None:
        page = self._page(tmp_path)
        reading = evaluate(LocalStore(tmp_path), gate="phase0", trading_day=self.DAY)
        clauses = [c.name for c in reading.clauses]
        assert clauses, "the fixture must exercise a gate that declares clauses"
        for name in clauses:
            assert name in page, f"clause {name} is not on the page"
        assert "requires:" in page, "a clause with no requirement stated is not actionable"

    def test_a_phase_row_with_no_reading_says_so_rather_than_showing_no_clauses(self) -> None:
        """An unread gate (`None`) must not look like one with no clauses (`()`), which reads as
        complete.
        """
        from crucible.board import _clause_list_html

        unread = _row_fixture(clauses=None)
        empty = _row_fixture(clauses=())
        assert "no gate reading was supplied" in _clause_list_html(unread)
        assert "declares no clauses" in _clause_list_html(empty)
        assert _clause_list_html(unread) != _clause_list_html(empty)

    def test_a_non_phase_row_with_no_clause_list_renders_nothing_extra(self) -> None:
        """Only phase rows have gates. Printing "no reading" under every
        objective and component row would be noise wearing honesty's clothes."""
        from crucible.board import _clause_list_html

        assert _clause_list_html(_row_fixture(source="objective", clauses=None)) == ""

    def test_the_acceptance_section_is_present_even_when_the_artifact_is_absent(
        self, tmp_path
    ) -> None:
        """§12 rule 3's only progress figure is the last number this page may
        go quiet about: an omitted section and a broken producer look the same."""
        page = self._page(tmp_path)
        assert "acceptance (plan §2" in page
        assert "No acceptance reading on this store" in page

    def test_a_filed_acceptance_reading_is_rendered_with_its_clause_ids(self, tmp_path) -> None:
        page = self._page(
            tmp_path,
            acceptance={
                "met": 3,
                "unmet": 2,
                "unmeasurable": 1,
                "commit": "abc123",
                "measured_at": "2026-08-28T12:00:00Z",
                "unmet_clauses": ["clause_replays_run", "clause_cost_measured"],
                "unmeasurable_clauses": ["clause_cost_reachable"],
            },
        )
        assert "3 met / 2 unmet / 1 unmeasurable</strong> of 6 clauses" in page
        assert "clause_replays_run" in page
        assert "clause_cost_reachable" in page

    def test_a_partial_acceptance_reading_is_refused_rather_than_half_rendered(
        self, tmp_path
    ) -> None:
        """Three of four fields of the only number the plan calls progress is
        a fabrication that looks exactly like a measurement."""
        page = self._page(tmp_path, acceptance={"met": 3, "commit": "abc123"})
        assert "answers a different question" in page
        assert "3 met" not in page

    def test_an_acceptance_reading_with_no_clause_ids_says_so(self, tmp_path) -> None:
        """The counts alone are honest; claiming to list clauses that are not
        on the artifact would not be."""
        page = self._page(
            tmp_path,
            acceptance={"met": 3, "unmet": 2, "unmeasurable": 1, "commit": "abc123"},
        )
        assert "names no unmet clause ids" in page

    def test_the_clause_states_on_the_page_are_the_ladders_own_reading(self, tmp_path) -> None:
        """One evaluation, two surfaces. A page that re-evaluated the gate
        could disagree with the row it sits inside."""
        self._page(tmp_path)
        board = json.loads(LocalStore(tmp_path).get_bytes("board/current.json"))
        phase = next(r for r in board["rows"] if r["id"] == "phase:phase0")
        met = sum(1 for c in phase["clauses"] if c["met"])
        assert f"{met}/{len(phase['clauses'])} clauses met" in phase["detail"]


def _row_fixture(*, source: str = "phase", clauses: Any = None) -> BoardRow:
    return BoardRow(
        id=f"{source}:x",
        source=source,
        title="x",
        state="UNMET",
        detail="d",
        surface="crucible/board",
        artifact="k.json",
        means_when_red="r",
        clauses=clauses,
    )


class TestTheImportTimeGuardsAreShownFiring:
    """The board-state partition and the check that a milestone names a real phase both refuse."""

    def test_a_state_in_none_of_red_grey_met_is_refused(self) -> None:
        from crucible.board import _check_partition

        with pytest.raises(ValueError, match="red, grey, or MET"):
            _check_partition(("MET", "UNMET", "LIMBO"), red=("UNMET",), grey=())

    def test_the_committed_vocabulary_passes_its_own_guard(self) -> None:
        from crucible.board import GREY_STATES, RED_STATES, _check_partition

        _check_partition(BOARD_STATES, RED_STATES, GREY_STATES)

    def test_a_milestone_naming_an_unknown_phase_raises(self, monkeypatch) -> None:
        import crucible.schedule as schedule_module
        from crucible.board import _schedule_rows
        from crucible.schedule import Milestone

        ghost = Milestone(id="ghost", plan_date=dt.date(2026, 9, 6), what="x", phase_id="phase9")
        monkeypatch.setattr(schedule_module, "MILESTONES", (ghost,))
        with pytest.raises(ValueError, match="not in crucible.gate.PHASES"):
            _schedule_rows(None, "2026-09-04")


# --- How fresh the readings are, not only what they say ---


class TestTheGateReadingsFreshnessRow:
    """An old gate reading looks like a current one, so this row turns red when the publisher stops.

    Every way of being stale, or of not knowing, is shown firing.
    """

    ROW_ID = "producer:gate-readings-fresh"
    DAY = "2026-08-28"

    def _row(self, store, day=None, **kwargs):
        board = build_board(store, trading_day=dt.date.fromisoformat(day or self.DAY), **kwargs)
        matches = [r for r in board.rows if r.id == self.ROW_ID]
        assert len(matches) == 1, f"expected exactly one {self.ROW_ID} row, found {len(matches)}"
        return matches[0]

    @staticmethod
    def _publish(store, day: str, gates=None) -> None:
        from crucible.gate import GATES

        for gate in gates if gates is not None else sorted(GATES):
            store.put_bytes(gate_key(gate, day), b"{}")

    def test_the_row_is_always_declared(self, store) -> None:
        """A row that appeared only sometimes could not say that nothing was ever published."""
        assert self._row(store).id == self.ROW_ID

    def test_no_readings_at_all_is_unmeasured_and_red(self, store) -> None:
        row = self._row(store)
        assert row.state == "UNMEASURED"
        assert row.red
        assert "has ever been filed" in row.detail

    def test_a_reading_from_the_previous_trading_day_is_met(self, store) -> None:
        """The board renders before the day's gate reading is published, so requiring today's would
        keep the row red every day.
        """
        previous = previous_trading_day(dt.date.fromisoformat(self.DAY)).isoformat()
        self._publish(store, previous)
        row = self._row(store)
        assert row.state == "MET", row.detail
        assert not row.red

    def test_a_reading_older_than_one_trading_day_is_unmet_and_red(self, store) -> None:
        stale = "2026-01-02"
        self._publish(store, stale)
        row = self._row(store)
        assert row.state == "UNMET"
        assert row.red
        assert "publisher has stopped" in row.detail
        assert stale in row.detail

    def test_one_stale_gate_among_fresh_ones_still_reads_red(self, store) -> None:
        """The likely failure is one gate dropped from the publishing loop, which a majority rule
        would hide.
        """
        from crucible.gate import GATES

        gates = sorted(GATES)
        previous = previous_trading_day(dt.date.fromisoformat(self.DAY)).isoformat()
        self._publish(store, previous, gates=gates[1:])
        self._publish(store, "2026-01-02", gates=gates[:1])
        row = self._row(store)
        assert row.state == "UNMET"
        assert gates[0] in row.detail

    def test_a_gate_with_no_reading_outranks_a_stale_one(self, store) -> None:
        """A gate never published and one that stopped being published need different first
        steps.
        """
        from crucible.gate import GATES

        gates = sorted(GATES)
        self._publish(store, "2026-01-02", gates=gates[1:])
        row = self._row(store)
        assert row.state == "UNMEASURED"
        assert gates[0] in row.detail

    def test_a_listing_that_cannot_be_read_is_unmeasurable_not_unmet(self, store) -> None:
        """If we cannot list, we do not know the producer's state, so this outranks every other
        answer.
        """

        class _Denied(LocalStore):
            def list_keys(self, prefix):  # noqa: ARG002
                raise PermissionError("AccessDenied on ListObjectsV2")

        previous = previous_trading_day(dt.date.fromisoformat(self.DAY)).isoformat()
        self._publish(store, previous)
        row = self._row(_Denied(store.root))
        assert row.state == "UNMEASURABLE"
        assert row.red
        assert "fault in our access" in row.detail

    def test_it_names_the_producer_a_reader_has_to_go_and_check(self, store) -> None:
        """`means_when_red` names the job, so a reader knows where to look."""
        row = self._row(store)
        assert "gate-publish" in row.means_when_red
        assert "gate-close.yml" in row.means_when_red

    def test_its_artifact_cell_is_a_pasteable_store_prefix(self, store) -> None:
        row = self._row(store)
        assert "{" not in row.artifact and "}" not in row.artifact
        assert row.artifact.startswith("crucible/gates")


class TestARuledBenchIsADeclaredDecision:
    """A bench that was decided is grey (`DECLARED_OFF`); one that cannot be honoured is red."""

    CHAMPION = "m:residual_momentum:5349050484f6"

    def _seat(self, store, arm_id: str) -> None:
        from crucible.keys import champion_key

        store.put_bytes(
            champion_key("m"),
            json.dumps(
                {"schema_version": "champion_pointer.v1", "slot": "m", "arm_id": arm_id}
            ).encode(),
        )

    @staticmethod
    def _row(board):
        rows = [r for r in board.rows if r.id == "cutover:slot_m_bench"]
        return rows[0] if rows else None

    def test_no_bench_filed_means_no_row(self, store) -> None:
        assert self._row(build_board(store)) is None

    def test_a_filed_bench_is_a_grey_declared_off_row(self, store) -> None:
        from tests.support.bench import file_bench

        self._seat(store, self.CHAMPION)
        file_bench(store, self.CHAMPION, effective="2026-10-22", filed_on="2026-10-19")
        row = self._row(build_board(store))
        assert row is not None
        assert row.state == "DECLARED_OFF" and not row.red
        assert row.source == "cutover"
        assert row.artifact == "slots/m/bench.json"
        assert (
            "M temporarily benched at zero weight until a rebuilt arm passes the gate "
            "(ruled 2026-10-18" in row.detail
        )
        assert "re-exam 2026-11-20" in row.detail
        assert "pull/12406" in row.detail, "the failed confirmation it was ruled on"

    def test_a_bench_ruled_on_another_arm_is_red(self, store) -> None:
        from tests.support.bench import file_bench

        self._seat(store, "m:other:cccccccccccc")
        file_bench(store, self.CHAMPION, effective="2026-10-22", filed_on="2026-10-19")
        row = self._row(build_board(store))
        assert row is not None and row.state == "UNMET"
        assert "m:other:cccccccccccc" in row.detail

    def test_a_bench_that_does_not_validate_is_unmeasurable(self, store) -> None:
        store.put_bytes("slots/m/bench.json", b"{}")
        row = self._row(build_board(store))
        assert row is not None and row.state == "UNMEASURABLE"
        assert "cannot be read as a bench" in row.detail
