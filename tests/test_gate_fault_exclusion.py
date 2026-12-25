"""`arc_runs_ok` and `replays_ok` excuse a failed manifest only when a fault record names its run
id.

A match on the trading day alone would hide a real failure on a day a fault was induced. The
registry here has one component, to keep the five-week replay window small.
"""

from __future__ import annotations

import datetime as dt
import json

from crucible.components import Component, Deadline
from crucible.gate import _clause_arc_runs_ok, _clause_replays_ok
from crucible.keys import fault_injection_key
from crucible.manifest import manifest_key
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
RUN_ID = "01M23BQV1C6EPDR8DEA5WS59M4"
OTHER_RUN_ID = "01M1WM0CEY4NKR10TWXJZAHD1R"

_OK_BYTES = (
    b'{"status": "ok", "reason": "", "inputs": [], "outputs": [], '
    b'"release_sha": "' + b"a" * 40 + b'", "run_id": "%s"}'
)


def _registry() -> dict[str, Component]:
    """One arc component, with the real `data.weekly` name so the keys match what the job writes."""
    deadline = Deadline.from_yaml(
        {"anchor": "next_calendar_day_at", "cadence": "weekly", "at": "09:00"}
    )
    component = Component(
        name="data.weekly",
        description="x",
        lifecycle="ACTIVE",
        signals={
            "execution": "run.json",
            "cost": None,
            "resource": None,
            "lineage": None,
            "outcome": None,
        },
        log_location="/x",
        log_retention_days=1,
        alert_channel="x",
        console_surface="x",
        artifact_retention="forever",
        schedule="weekly",
        deadline=deadline,
        dispatch="arc",
    )
    return {"data.weekly": component}


def _seed_ok(store: LocalStore, day: dt.date, run_id: str = "0" * 26) -> None:
    store.put_bytes(
        manifest_key("data.weekly", day.isoformat()),
        _OK_BYTES % run_id.encode(),
    )


def _seed_failed(store: LocalStore, day: dt.date, run_id: str) -> None:
    store.put_bytes(
        manifest_key("data.weekly", day.isoformat()),
        (
            b'{"status": "failed", "reason": "MissingSourceError: withheld", '
            b'"inputs": [], "outputs": [], "release_sha": "' + b"a" * 40 + b'", '
            b'"run_id": "' + run_id.encode() + b'"}'
        ),
    )


def _seed_fault_record(
    store: LocalStore,
    day: dt.date,
    fault_id: str,
    run_id: str | None,
    *,
    outcome: str = "induced",
) -> None:
    """A conforming fault record for the given outcome. Only `induced` can excuse a run."""
    store.put_bytes(
        fault_injection_key(fault_id, day.isoformat()),
        json.dumps(
            {
                "schema_version": "fault_record.v1",
                "fault_id": fault_id,
                "outcome": outcome,
                "trading_day": day.isoformat(),
                "run_id": run_id,
                "manifest_key": (
                    manifest_key("data.weekly", day.isoformat())
                    if outcome != "unreachable"
                    else None
                ),
                "bus_key": (
                    f"alerts/{day.isoformat()}/failure.data.weekly.json"
                    if outcome == "induced"
                    else None
                ),
                "attempt": (
                    {"n": 2, "reason": "spot_interruption"} if outcome == "absorbed" else None
                ),
                "closed_paths": (
                    [
                        {
                            "path": "the pointer comes to name an unpublished sha",
                            "mechanism": "crucible.release.pin",
                            "probe": "pin_refuses_an_unpublished_sha",
                            "expected": "StaleReleasePointerError, raised before any write",
                            "observed": "StaleReleasePointerError: was never published",
                            "checked_at_utc": "2026-09-09T12:00:00Z",
                        }
                    ]
                    if outcome == "unreachable"
                    else None
                ),
                "recorded_at_utc": "2026-09-09T12:00:00Z",
            }
        ).encode("utf-8"),
    )


class TestAMatchingFaultRecordExcusesTheFailure:
    def test_arc_runs_ok_reads_met(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        _seed_fault_record(store, FRIDAY, "data_source_withheld", RUN_ID)

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert clause.met, clause.detail
        assert "excused" in clause.detail


class TestAGenuineFailureWithNoFaultRecordStillFails:
    """The exclusion never fires on its own."""

    def test_arc_runs_ok_reads_unmet(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        # No fault record filed at all.

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert not clause.met
        assert "1 failed" in clause.detail


class TestOnlyAnInducedRecordExcusesAnything:
    """`absorbed` names a run that succeeded and `unreachable` names none, so neither excuses a
    failure.
    """

    def test_an_absorbed_record_naming_the_failed_run_does_not_excuse_it(self, tmp_path) -> None:
        """A well-formed `absorbed` record that names a failed run still excuses nothing."""
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        _seed_fault_record(store, FRIDAY, "spot_terminated_mid_job", RUN_ID, outcome="absorbed")

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert not clause.met
        assert "1 failed" in clause.detail
        assert "excused" not in clause.detail

    def test_an_unreachable_record_excuses_nothing(self, tmp_path) -> None:
        """Structurally, not by policy: it carries no `run_id` to match."""
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        _seed_fault_record(store, FRIDAY, "stale_release_pointer", None, outcome="unreachable")

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert not clause.met
        assert "1 failed" in clause.detail

    def test_an_induced_record_still_excuses(self, tmp_path) -> None:
        """The other direction, so the narrowing is shown not to have broken
        the mechanism it narrows."""
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        _seed_fault_record(store, FRIDAY, "data_source_withheld", RUN_ID, outcome="induced")

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert clause.met, clause.detail
        assert "excused" in clause.detail


class TestAFaultRecordNamingADifferentRunIdNeverExcuses:
    """The match is on run id, never on the day alone."""

    def test_arc_runs_ok_reads_unmet(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        # A fault record exists for this exact day, but for a DIFFERENT run.
        _seed_fault_record(store, FRIDAY, "data_source_withheld", OTHER_RUN_ID)

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert not clause.met
        assert "1 failed" in clause.detail


class TestReplaysOkInheritsTheSameExclusion:
    """The exclusion reaches `_clause_replays_ok` through `_clause_arc_runs_ok`, over its five
    Fridays.
    """

    def test_replays_ok_reads_met_with_a_matching_record(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        registry = _registry()
        # The anchor for 2026-08-29 is the Friday before it; the window is the five Fridays ending
        # there.
        render_day = dt.date(2026, 8, 29)
        fridays = [
            dt.date(2026, 7, 31),
            dt.date(2026, 8, 7),
            dt.date(2026, 8, 14),
            dt.date(2026, 8, 21),
            dt.date(2026, 8, 28),
        ]
        for day in fridays[:-1]:
            _seed_ok(store, day)
        _seed_failed(store, fridays[-1], RUN_ID)
        _seed_fault_record(store, fridays[-1], "data_source_withheld", RUN_ID)

        clause = _clause_replays_ok(store, [render_day], registry)

        assert clause.met, clause.detail
        assert clause.name == "replays_ok"

    def test_replays_ok_reads_unmet_without_a_matching_record(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        registry = _registry()
        render_day = dt.date(2026, 8, 29)
        fridays = [
            dt.date(2026, 7, 31),
            dt.date(2026, 8, 7),
            dt.date(2026, 8, 14),
            dt.date(2026, 8, 21),
            dt.date(2026, 8, 28),
        ]
        for day in fridays[:-1]:
            _seed_ok(store, day)
        _seed_failed(store, fridays[-1], RUN_ID)
        # No fault record.

        clause = _clause_replays_ok(store, [render_day], registry)

        assert not clause.met


class TestAMalformedFaultRecordExcusesNothing:
    """A record that does not parse is skipped, not raised, and excuses nothing."""

    def test_arc_runs_ok_still_reads_unmet(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _seed_failed(store, FRIDAY, RUN_ID)
        store.put_bytes(
            fault_injection_key("data_source_withheld", FRIDAY.isoformat()),
            b"{not json",
        )

        clause = _clause_arc_runs_ok(store, [FRIDAY], _registry())

        assert not clause.met
