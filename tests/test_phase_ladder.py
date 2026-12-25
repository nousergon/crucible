"""The phase ladder is the one lasting record of the phase gate readings.

It must never show an unmeasured phase as green or as zero, and must show when a later phase is
graded while an earlier gate is unmet.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib

import pytest

from crucible.console.render import STATUS_COLORS, build_page, render_html, write_page
from crucible.gate import (
    GATE_DELIVERABLES,
    GATES,
    LADDER_CONSOLE_STATE,
    LADDER_KEY,
    LADDER_STATES,
    PHASES,
    Ladder,
    build_ladder,
    gate_key,
    ladder_payload,
    last_read,
)
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 29, 12, 0, tzinfo=dt.UTC)

#: Phase 0's tracker issue number, given as the test's own input. Reading it from `PHASES` would
#: compare the value with itself. `test_every_plan_phase_has_a_rung` pins the same number.
_PHASE0_ISSUE = 9756


@pytest.fixture
def store(tmp_path) -> LocalStore:
    return LocalStore(tmp_path)


def _file_reading(store: LocalStore, gate: str, day: dt.date, *, met: bool) -> None:
    """A gate reading in the shape `crucible gate` files, at its real key."""
    store.put_bytes(
        gate_key(gate, day.isoformat()),
        json.dumps({"gate": gate, "trading_day": day.isoformat(), "met": met}).encode("utf-8"),
    )


class TestTheLadderIsDeclaredWhole:
    def test_every_plan_phase_has_a_rung(self) -> None:
        """Six phases, each with its tracker issue. Listing only phases with a gate would hide a
        gate nobody wrote.
        """
        assert [p.number for p in PHASES] == [0, 1, 2, 3, 4, 5]
        assert [p.issue for p in PHASES] == [9756, 9757, 9758, 9759, 9760, 9761]

    def test_a_phase_row_is_identified_by_its_TRACKER_ref(self, store: LocalStore) -> None:
        """The console merges rows by tracker ref, so another id would show the phase twice."""
        ladder = build_ladder(store, trading_day=FRIDAY, now=NOW)
        ids = [row["decision_id"] for row in ladder.to_dict()["phases"]]
        assert ids[0] == f"alpha-engine-config-I{_PHASE0_ISSUE}"
        assert all(i.startswith("alpha-engine-config-I") for i in ids)

    def test_every_declared_gate_name_is_registered_or_absent(self) -> None:
        """Naming a gate that does not exist would leave a phase UNMEASURED with no visible
        reason.
        """
        for phase in PHASES:
            assert phase.gate is None or phase.gate in GATES

    def test_every_ladder_state_declares_how_it_renders(self) -> None:
        assert set(LADDER_STATES) == set(LADDER_CONSOLE_STATE)
        assert set(LADDER_STATES) <= set(STATUS_COLORS)

    def test_a_ladder_state_with_no_console_mapping_raises_ValueError_not_AssertionError(
        self,
    ) -> None:
        """`python -O` removes `assert`, so this guard must raise. The module calls the same
        function at import.
        """
        from crucible.gate import _check_ladder_console_coverage

        with pytest.raises(ValueError, match="A_NEW_STATE"):
            _check_ladder_console_coverage(
                (*LADDER_STATES, "A_NEW_STATE"), dict(LADDER_CONSOLE_STATE)
            )
        # No gap: the real, current vocabulary passes without raising.
        _check_ladder_console_coverage(LADDER_STATES, dict(LADDER_CONSOLE_STATE))


@pytest.fixture
def unregistered_phase(monkeypatch: pytest.MonkeyPatch) -> str:
    """A phase with no gate, injected for one test.

    Every real phase has a gate, so without this the tests for an unregistered phase would check
    nothing.
    """
    import crucible.gate as gate_module

    phase = gate_module.Phase("phase6", 6, "A phase whose gate is unwritten", 9761, None)
    monkeypatch.setattr(gate_module, "PHASES", (*PHASES, phase))
    return phase.id


class TestAbsenceRendersAsAbsence:
    def test_an_unwritten_gate_is_UNMEASURED_not_MET(
        self, store: LocalStore, unregistered_phase: str
    ) -> None:
        """Principle 7. A phase with no clause list may never render as a
        phase that passed, and may never render as one that was graded."""
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows[unregistered_phase]["state"] == "UNMEASURED"
        assert rows[unregistered_phase]["console_state"] == "UNREPORTED"

    def test_every_registered_phase_is_graded_by_clause_not_left_blank(
        self, store: LocalStore
    ) -> None:
        """On an empty store each phase is UNMEASURABLE by clause, naming the missing artifact, and
        never UNMEASURED.
        """
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert set(rows) == {p.id for p in PHASES}
        for phase_id, row in rows.items():
            assert row["state"] != "UNMEASURED", (
                f"{phase_id} rendered blank rather than graded by clause: {row['detail']}"
            )
            assert "no clause list is registered" not in row["detail"]
            assert row["clauses_total"], f"{phase_id} was graded by zero clauses"

    def test_an_unmeasured_phase_reports_a_NULL_ratio_never_zero(
        self, store: LocalStore, unregistered_phase: str
    ) -> None:
        """Zero is a measurement, and nobody graded this phase."""
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows[unregistered_phase]["met_ratio"] is None
        assert rows[unregistered_phase]["clauses_total"] is None
        assert rows[unregistered_phase]["clauses_met"] is None

    def test_a_row_says_when_it_was_last_read_and_null_when_never(self, store: LocalStore) -> None:
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["read_on"] is None

        _file_reading(store, "phase1", FRIDAY - dt.timedelta(weeks=1), met=False)
        _file_reading(store, "phase1", FRIDAY, met=False)
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["read_on"] == FRIDAY.isoformat()
        assert last_read(store, "phase1") == (FRIDAY.isoformat(), False)
        assert last_read(store, "phase0") == (None, False)

    def test_the_unmeasured_COUNT_is_published_not_left_to_be_counted(
        self, store: LocalStore, unregistered_phase: str
    ) -> None:
        """Same reasoning as the transparency gap: a number nobody publishes
        is a number nobody is held to."""
        document = build_ladder(store, trading_day=FRIDAY).to_dict()
        assert document["unmeasured"] == 1
        assert document["phases_met"] == 0

    def test_the_published_unmeasured_count_is_zero_once_every_phase_is_registered(
        self, store: LocalStore
    ) -> None:
        """The count is published, so a phase that loses its clause list shows as a regression."""
        document = build_ladder(store, trading_day=FRIDAY).to_dict()
        assert document["unmeasured"] == 0
        assert document["phases_met"] == 0

    def test_the_html_renders_never_measured_not_a_blank_or_a_zero(
        self, store: LocalStore, unregistered_phase: str
    ) -> None:
        """The page is built directly, not through `gates/ladder.json`: the schema refuses the
        injected phase, so the store path would test that refusal instead.
        """
        from crucible.console.render import ConsolePage

        document = build_ladder(store, trading_day=FRIDAY, now=NOW).to_dict()
        html = render_html(
            ConsolePage(trading_day=FRIDAY.isoformat(), generated_utc="x", phase_ladder=document)
        )
        assert "Phase ladder" in html
        assert "never measured" in html
        assert f"alpha-engine-config-I{_PHASE0_ISSUE}" in html


class TestTheLadderKnowsWhereItIs:
    def test_current_phase_is_the_LOWEST_unmet_phase(self, store: LocalStore) -> None:
        """Not the highest phase with work in it. Phase 0's gate is unwritten,
        so the ladder is at phase 0 however much phase-1 code has landed."""
        assert build_ladder(store, trading_day=FRIDAY).current_phase == "phase0"

    def test_a_gate_with_no_clauses_is_UNMEASURED_not_vacuously_MET(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`all([])` is True. A gate whose clause list emptied would otherwise
        report every phase behind it as exited."""
        monkeypatch.setitem(GATES, "phase1", (5, lambda *_a, **_k: []))
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["state"] == "UNMEASURED"
        assert rows["phase1"]["met_ratio"] is None

    def test_the_ladder_row_and_the_dated_gate_artifact_cannot_disagree(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The dated gate artifact and the ladder row must publish the same `met_ratio`.

        Checked for an empty clause list (`None`) and for a real 0 of 5 (`0.0`).
        """
        from crucible.gate import Clause, evaluate

        monkeypatch.setitem(GATES, "phase1", (5, lambda *_a, **_k: []))
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        gate_reading = evaluate(store, gate="phase1", trading_day=FRIDAY)
        ladder_rows = {
            r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]
        }
        assert gate_reading.to_dict()["met_ratio"] is None
        assert ladder_rows["phase1"]["met_ratio"] is None
        assert gate_reading.to_dict()["met_ratio"] == ladder_rows["phase1"]["met_ratio"]

        monkeypatch.setitem(
            GATES,
            "phase1",
            (5, lambda *_a, **_k: [Clause("c", "req", False, "unmet", ())]),
        )
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        gate_reading = evaluate(store, gate="phase1", trading_day=FRIDAY)
        ladder_rows = {
            r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]
        }
        assert gate_reading.to_dict()["met_ratio"] == 0.0
        assert ladder_rows["phase1"]["met_ratio"] == 0.0

    def test_a_supplied_reading_is_reused_not_re_evaluated(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Evaluating a gate the caller already read would double its store reads."""
        from crucible.gate import GateResult, evaluate

        evaluated: list[str] = []
        real_evaluate = evaluate

        def counting_evaluate(*args, **kwargs):
            evaluated.append(kwargs["gate"])
            return real_evaluate(*args, **kwargs)

        monkeypatch.setattr("crucible.gate.evaluate", counting_evaluate)
        reading = real_evaluate(store, gate="phase1", trading_day=FRIDAY)
        evaluated.clear()  # only count calls made during build_ladder below

        ladder = build_ladder(store, trading_day=FRIDAY, readings={"phase1": reading})
        # Checked per gate, because the others are still evaluated and a total would change with
        # each new gate.
        assert "phase1" not in evaluated
        assert "phase0" in evaluated

        rows = {r["phase"]: r for r in ladder.to_dict()["phases"]}
        assert rows["phase1"]["clauses_met"] == sum(1 for c in reading.clauses if c.met)
        assert rows["phase1"]["clauses_total"] == len(reading.clauses)
        assert isinstance(reading, GateResult)


class TestAnUnmeasurableClauseRendersAsSuchNotAsFailed:
    """A store failure on one clause makes the row `UNMEASURABLE`, not `UNMET` with a ratio, which
    would read as "checked and fell short".
    """

    def test_an_unmeasurable_clause_renders_the_row_unmeasurable_not_unmet(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from crucible.gate import Clause

        monkeypatch.setitem(
            GATES,
            "phase1",
            (
                5,
                lambda *_a, **_k: [
                    Clause("a", "req a", True, "met", ()),
                    Clause("b", "req b", False, "could not be read", (), unmeasurable=True),
                ],
            ),
        )
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["state"] == "UNMEASURABLE"
        assert rows["phase1"]["console_state"] == "FAILED"
        assert rows["phase1"]["clauses_unmeasurable"] == 1
        assert rows["phase1"]["clauses_total"] == 2
        # An unmeasurable phase 1 does not take the other rows down with it.
        assert {
            r["phase"] for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]
        } == {p.id for p in PHASES}

    def test_an_unmeasurable_clause_never_publishes_a_specific_ratio(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A ratio from a partial read looks like a real measurement, so it must be `None`."""
        from crucible.gate import Clause, evaluate

        monkeypatch.setitem(
            GATES,
            "phase1",
            (
                5,
                lambda *_a, **_k: [
                    Clause("a", "req a", True, "met", ()),
                    Clause("b", "req b", False, "could not be read", (), unmeasurable=True),
                ],
            ),
        )
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        gate_reading = evaluate(store, gate="phase1", trading_day=FRIDAY)
        assert gate_reading.met_ratio is None
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["met_ratio"] is None
        # The same row publishes the count that explains why the ratio is null.
        assert rows["phase1"]["clauses_unmeasurable"] == 1


class TestAnOutOfOrderPhaseIsVisibleAsSuch:
    def test_a_graded_later_phase_over_an_unmet_earlier_one_is_OUT_OF_ORDER(
        self, store: LocalStore
    ) -> None:
        """Phase 1 has readings and phase 0 was never measured, so phase 1 is graded ahead of the
        ladder.
        """
        _file_reading(store, "phase1", FRIDAY, met=False)
        ladder = build_ladder(store, trading_day=FRIDAY)
        rows = {r["phase"]: r for r in ladder.to_dict()["phases"]}
        assert rows["phase1"]["state"] == "OUT_OF_ORDER"
        assert rows["phase1"]["blocked_by"] == "phase0"
        assert rows["phase1"]["console_state"] == "FAILED"
        assert ladder.out_of_order == ["phase1"]

    def test_the_underlying_gate_reading_survives_the_out_of_order_verdict(
        self, store: LocalStore
    ) -> None:
        """`gate_state` is kept beside `state`, so an ordering breach does not erase the reading."""
        _file_reading(store, "phase1", FRIDAY, met=False)
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["state"] == "OUT_OF_ORDER"
        assert rows["phase1"]["gate_state"] == "UNMET"
        # The number is the reading that the ordering breach must not erase.
        assert rows["phase1"]["clauses_total"] == 6

    def test_an_UNGRADED_later_phase_is_not_called_out_of_order(self, store: LocalStore) -> None:
        """Otherwise the ladder would page just for being early."""
        _file_reading(store, "phase1", FRIDAY, met=False)
        ladder = build_ladder(store, trading_day=FRIDAY)
        assert ladder.out_of_order == ["phase1"]

    def test_the_reason_names_the_phase_that_blocks_it(self, store: LocalStore) -> None:
        _file_reading(store, "phase1", FRIDAY, met=False)
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert "phase0" in rows["phase1"]["detail"]
        assert f"alpha-engine-config-I{_PHASE0_ISSUE}" in rows["phase1"]["detail"]


def _publish_ladder(store: LocalStore, *, trading_day: dt.date = FRIDAY, **overrides) -> bytes:
    """Write `gates/ladder.json` with the producer's own `ladder_payload`, so tests read the real
    shape.
    """
    ladder = build_ladder(store, trading_day=trading_day, now=NOW)
    payload = ladder_payload(ladder)
    if overrides:
        document = json.loads(payload.decode("utf-8"))
        document.update(overrides)
        payload = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
    store.put_bytes(LADDER_KEY, payload)
    return payload


class TestTheConsoleReadsTheLadderAndNeverWritesIt:
    """The console must not write the ladder: it lacks the access to evaluate the gates and would
    overwrite a good reading with an unmeasurable one.

    Its panel must not be green when the ladder is absent, malformed or stale.
    """

    def test_write_page_does_not_write_the_ladder_key(self, store: LocalStore) -> None:
        """The console's key set no longer contains `gates/ladder.json`."""
        _publish_ladder(store)
        page = build_page(store, now=NOW)
        assert LADDER_KEY not in write_page(store, page)

    def test_the_module_does_not_import_build_ladder(self) -> None:
        """Checked in the source text, because `hasattr` would miss an import inside a function."""
        import crucible.console.render as render_module

        source = pathlib.Path(render_module.__file__).read_text(encoding="utf-8")
        assert "build_ladder" not in source

    def test_a_console_run_leaves_a_phase2_ladder_byte_identical(self, store: LocalStore) -> None:
        """A console run writes nothing to `LADDER_KEY`, and the page shows the published phase2."""
        published = _publish_ladder(store, current_phase="phase2")
        puts: list[str] = []
        original_put = store.put_bytes

        def recording_put(key: str, payload: bytes) -> None:
            puts.append(key)
            original_put(key, payload)

        store.put_bytes = recording_put  # type: ignore[method-assign]
        page = build_page(store, now=NOW)
        write_page(store, page)
        store.put_bytes = original_put  # type: ignore[method-assign]

        assert LADDER_KEY not in puts
        assert store.get_bytes(LADDER_KEY) == published
        assert "phase2" in render_html(page)

    def test_the_embedded_ladder_is_byte_equal_to_the_published_key(
        self, store: LocalStore
    ) -> None:
        """The page cannot disagree with `gates/ladder.json`: what it embeds
        is what it read, serialized the same way its producer serializes it."""
        published = _publish_ladder(store)
        page = build_page(store, now=NOW)
        embedded = json.dumps(page.phase_ladder, indent=2, sort_keys=True).encode("utf-8")
        assert embedded == published
        assert page.phase_ladder_fault is None

    def test_an_absent_ladder_renders_UNREPORTED_and_names_the_producer(
        self, store: LocalStore
    ) -> None:
        page = build_page(store, now=NOW)
        assert page.phase_ladder == {}
        assert "is absent" in (page.phase_ladder_fault or "")
        html = render_html(page)
        assert "UNREPORTED" in html
        assert LADDER_KEY in html
        assert STATUS_COLORS["MET"] not in _ladder_panel(html)

    def test_an_invalid_ladder_renders_UNREPORTED_and_names_the_field(
        self, store: LocalStore
    ) -> None:
        _publish_ladder(store)
        document = json.loads(store.get_bytes(LADDER_KEY).decode("utf-8"))
        document["phases"][0]["state"] = "PENDING"
        store.put_bytes(LADDER_KEY, json.dumps(document).encode("utf-8"))

        page = build_page(store, now=NOW)
        assert page.phase_ladder == {}
        assert "does not validate" in (page.phase_ladder_fault or "")
        assert "UNREPORTED" in render_html(page)
        assert STATUS_COLORS["MET"] not in _ladder_panel(render_html(page))

    def test_a_ladder_older_than_the_page_renders_UNREPORTED(self, store: LocalStore) -> None:
        """A stopped publisher leaves a valid old ladder, which must not pass as today's reading."""
        _publish_ladder(store, trading_day=dt.date(2026, 8, 21))
        page = build_page(store, now=NOW)
        assert page.phase_ladder == {}
        assert "stale" in (page.phase_ladder_fault or "")
        assert "2026-08-21" in (page.phase_ladder_fault or "")
        assert "UNREPORTED" in render_html(page)

    def test_a_ladder_NEWER_than_the_page_is_rendered(self, store: LocalStore) -> None:
        """The stale test is one-sided on purpose: a replayed page against a
        current ladder must show the current reading, not an UNREPORTED panel."""
        _publish_ladder(store, trading_day=dt.date(2026, 9, 4))
        page = build_page(store, now=NOW)
        assert page.phase_ladder != {}
        assert page.phase_ladder_fault is None


def _ladder_panel(html: str) -> str:
    """Only the ladder section of the page: the components table below it has green rows of its
    own.
    """
    start = html.index("<h2>Phase ladder</h2>")
    rest = html.index("<h2>", start + 1)
    return html[start:rest]


class TestTheLadderIsPublishedWhereSomethingReadsIt:
    def test_the_gate_publisher_is_the_only_writer_of_the_artifact(self, store: LocalStore) -> None:
        """`crucible gate --publish` and `crucible gate.close` write the ladder; the console only
        reads it.
        """
        _publish_ladder(store)
        published = json.loads(store.get_bytes(LADDER_KEY).decode("utf-8"))
        assert published["schema_version"] == "phase_ladder.v1"
        assert len(published["phases"]) == len(PHASES)

        page = build_page(store, now=NOW)
        assert page.phase_ladder == published

    def test_the_render_survives_a_ladder_that_was_never_built(self) -> None:
        """An empty ladder renders as an absence, never as a complete ladder
        with no rows in it."""
        from crucible.console.render import ConsolePage

        html = render_html(ConsolePage(trading_day="2026-08-28", generated_utc="x"))
        assert "UNREPORTED" in html
        assert LADDER_KEY in html


class TestThePhaseLadderSchemaContract:
    """The producer and the console agree on the declared `gates/ladder.json` schema."""

    def test_the_schema_file_exists_and_is_a_valid_schema(self) -> None:
        from jsonschema import Draft202012Validator

        from crucible.gate import ladder_schema

        Draft202012Validator.check_schema(ladder_schema())

    def test_bytes_from_the_producer_validate_against_the_schema(self, store: LocalStore) -> None:
        """The producer's side; `TestTheConsoleReadsTheLadderAndNeverWritesIt` covers validation on
        read.
        """
        from crucible.gate import validate_ladder_document

        ladder = build_ladder(store, trading_day=FRIDAY, now=NOW)
        validate_ladder_document(json.loads(ladder_payload(ladder).decode("utf-8")))

    def test_the_gate_jobs_manifest_records_the_ladders_own_schema_version(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The manifest must record `phase_ladder.v1`, not `record_output`'s default `v1`."""
        import argparse

        from crucible.gate import GATES, Clause
        from crucible.store import LocalStore
        from crucible.track_f import gate_handler

        # UNMET on purpose: a MET phase 1 would file its closing record and post to the tracker.
        monkeypatch.setitem(
            GATES, "phase1", (5, lambda *_a, **_k: [Clause("c", "req", False, "unmet", ())])
        )
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        # The ladder is written only with `publish=True`.
        args = argparse.Namespace(
            gate="phase1", trading_day=FRIDAY, weeks=None, store=str(tmp_path), publish=True
        )
        gate_handler(args)

        store = LocalStore(tmp_path)
        manifest = json.loads(store.get_bytes(f"runs/gate/{FRIDAY.isoformat()}/run.json"))
        (ladder_output,) = [o for o in manifest["outputs"] if o["key"] == LADDER_KEY]
        assert ladder_output["schema_version"] == "phase_ladder.v1"

    def test_the_console_jobs_manifest_records_no_ladder_output_at_all(self, tmp_path) -> None:
        """Listing `gates/ladder.json` as an output would record a write that did not happen."""
        import argparse

        from crucible.store import LocalStore
        from crucible.track_c import console_handler

        store = LocalStore(tmp_path)
        _publish_ladder(store)
        args = argparse.Namespace(trading_day=FRIDAY, store=str(tmp_path))
        console_handler(args)

        manifest = json.loads(store.get_bytes(f"runs/console/{FRIDAY.isoformat()}/run.json"))
        assert [o["key"] for o in manifest["outputs"] if o["key"] == LADDER_KEY] == []

    def test_an_out_of_vocabulary_state_is_refused_by_the_schema(self, store: LocalStore) -> None:
        ladder = build_ladder(store, trading_day=FRIDAY, now=NOW)
        document = ladder.to_dict()
        document["phases"][0]["state"] = "PENDING"

        from crucible.gate import validate_ladder_document

        with pytest.raises(ValueError, match="does not conform"):
            validate_ladder_document(document)


class TestTheLadderRendersForAHuman:
    def test_render_names_the_current_phase_and_the_last_read(self, store: LocalStore) -> None:
        _file_reading(store, "phase1", FRIDAY, met=False)
        text = build_ladder(store, trading_day=FRIDAY, now=NOW).render()
        assert "at phase0" in text
        assert "last read never" in text
        assert f"last read {FRIDAY.isoformat()}" in text

    def test_a_complete_ladder_says_complete(self, store: LocalStore) -> None:
        ladder = Ladder(trading_day=FRIDAY, generated_utc="2026-08-29T12:00:00Z")
        assert ladder.current_phase == "complete"
