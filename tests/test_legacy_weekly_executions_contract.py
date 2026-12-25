"""The contract for the weekly-executions document that a producer in another repository writes and
the gate reads. The metric counts gate-passing runs, not raw starts: the cron fires three times
a week and two firings skip in seconds. The version string carries the contract, so the consumer
refuses any other version instead of mis-grading it.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from crucible.gate import (
    LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
    LEGACY_WEEKLY_RERUN_NAME_PREFIX,
    WEEKLY_RUN_DAY_GATE_SKIP_MAX_SECONDS,
    _clause_old_weekly_within_cadence,
    expected_legacy_weekly_window,
    legacy_weekly_executions_key,
    weekly_anchor,
)
from crucible.store import LocalStore

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "crucible" / "schemas"
SCHEMA_PATH = SCHEMA_PATH / "legacy_weekly_executions.v2.json"

FRIDAY = dt.date(2026, 8, 28)
#: Two consecutive weeks, the window phase 0's gate reads.
WINDOW = [FRIDAY - dt.timedelta(weeks=n) for n in reversed(range(2))]


def _schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _errors(payload: dict[str, Any]) -> list[str]:
    return [e.message for e in Draft202012Validator(_schema()).iter_errors(payload)]


def _execution(
    name: str,
    start: str,
    duration_seconds: float | None,
    status: str = "SUCCEEDED",
) -> dict[str, Any]:
    started = dt.datetime.fromisoformat(start)
    stopped = None if duration_seconds is None else started + dt.timedelta(seconds=duration_seconds)
    return {
        "name": name,
        "start": started.isoformat(),
        "stop": None if stopped is None else stopped.isoformat(),
        "duration_seconds": duration_seconds,
        "status": status,
    }


#: One clean week with two starts: a 3-second gate skip that SUCCEEDED and a five-hour real run
#: that FAILED. The metric reads one run; the superseded metric reads three starts.
def _ruled_week(anchor: dt.date) -> dict[str, Any]:
    day = anchor.isoformat()
    return {
        "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
        "executions_started": 3,
        "executions": [
            _execution("uuid_thursday", f"{day}T09:00:49.259000+00:00", 3.016),
            _execution("uuid_friday", f"{day}T09:00:49.100000+00:00", 2.8),
            _execution("uuid_saturday", f"{day}T09:00:49.233000+00:00", 18111.6, status="FAILED"),
        ],
        "source": "states:ListExecutions, fixture",
    }


def _v1_week(starts: int = 3) -> dict[str, Any]:
    """The superseded document: one integer, no version, no per-execution fact."""
    return {"executions_started": starts, "source": "a filed count, not a live API call"}


def _seed(tmp_path: Path, document_for) -> LocalStore:
    store = LocalStore(tmp_path)
    for day in WINDOW:
        anchor = weekly_anchor(day)
        key = legacy_weekly_executions_key(anchor.isoformat())
        store.put_bytes(key, json.dumps(document_for(anchor)).encode("utf-8"))
    return store


def _clause(store: LocalStore, **kwargs):
    return _clause_old_weekly_within_cadence(store, WINDOW, **kwargs)


# ── the schema, shown REFUSING ──────────────────────────────────────────────


class TestTheSchemaConstrainsTheDocument:
    def test_the_ruled_week_validates(self) -> None:
        assert _errors(_ruled_week(FRIDAY)) == []

    def test_a_v1_document_is_refused_by_the_v2_schema(self) -> None:
        """If a v1 body passed as v2, a producer could stop filing `executions` unnoticed."""
        assert _errors(_v1_week()) != []

    @pytest.mark.parametrize(
        "field", ["schema_version", "executions_started", "executions", "source"]
    )
    def test_every_required_field_is_required(self, field: str) -> None:
        payload = _ruled_week(FRIDAY)
        del payload[field]
        assert _errors(payload) != []

    @pytest.mark.parametrize("field", ["name", "start", "stop", "duration_seconds", "status"])
    def test_every_per_execution_field_is_required(self, field: str) -> None:
        payload = _ruled_week(FRIDAY)
        del payload["executions"][0][field]
        assert _errors(payload) != []

    def test_a_field_the_consumer_does_not_understand_is_refused(self) -> None:
        """A field the consumer has never heard of is otherwise a silent contract break."""
        payload = _ruled_week(FRIDAY)
        payload["gate_passing"] = 1
        assert _errors(payload) != []

    def test_the_version_is_a_const_not_a_free_string(self) -> None:
        payload = _ruled_week(FRIDAY)
        payload["schema_version"] = "legacy-weekly-executions.v3"
        assert _errors(payload) != []

    def test_a_negative_duration_is_refused(self) -> None:
        payload = _ruled_week(FRIDAY)
        payload["executions"][0]["duration_seconds"] = -1
        assert _errors(payload) != []

    def test_a_null_duration_is_accepted_because_running_has_none(self) -> None:
        payload = _ruled_week(FRIDAY)
        payload["executions"][0]["duration_seconds"] = None
        payload["executions"][0]["stop"] = None
        payload["executions"][0]["status"] = "RUNNING"
        assert _errors(payload) == []

    def test_window_is_optional_a_document_without_it_still_validates(self) -> None:
        """Weeks filed before `window` existed must stay valid."""
        assert "window" not in _ruled_week(FRIDAY)
        assert _errors(_ruled_week(FRIDAY)) == []

    def test_a_correctly_shaped_window_validates(self) -> None:
        payload = _ruled_week(FRIDAY)
        start, end = expected_legacy_weekly_window(FRIDAY)
        payload["window"] = {"start": start, "end": end}
        assert _errors(payload) == []

    @pytest.mark.parametrize("missing_key", ["start", "end"])
    def test_window_requires_both_start_and_end(self, missing_key: str) -> None:
        payload = _ruled_week(FRIDAY)
        start, end = expected_legacy_weekly_window(FRIDAY)
        window = {"start": start, "end": end}
        del window[missing_key]
        payload["window"] = window
        assert _errors(payload) != []

    def test_window_refuses_an_unrecognised_field(self) -> None:
        """The window object refuses unknown fields too."""
        payload = _ruled_week(FRIDAY)
        start, end = expected_legacy_weekly_window(FRIDAY)
        payload["window"] = {"start": start, "end": end, "timezone": "UTC"}
        assert _errors(payload) != []

    def test_window_refuses_a_non_date_string(self) -> None:
        payload = _ruled_week(FRIDAY)
        payload["window"] = {"start": "not-a-date", "end": "2026-08-29"}
        assert _errors(payload) != []

    def test_a_per_stage_record_validates_and_is_optional(self) -> None:
        """`stage_scope` and `skip_flags` are optional, so weeks filed before them stay valid."""
        payload = _ruled_week(FRIDAY)
        assert _errors(payload) == []
        payload["executions"][2]["skip_flags"] = ["skip_parity"]
        payload["executions"][2]["stage_scope"] = {
            "degraded": False,
            "stages": {
                "Backtester": {"disposition": "ENABLED_COMPLETED", "disabled_by": None},
                "Parity": {"disposition": "DISABLED", "disabled_by": "skip_parity"},
            },
        }
        assert _errors(payload) == []

    def test_a_per_stage_record_refuses_an_unknown_disposition(self) -> None:
        payload = _ruled_week(FRIDAY)
        payload["executions"][2]["stage_scope"] = {
            "degraded": False,
            "stages": {"Backtester": {"disposition": "DONE"}},
        }
        assert _errors(payload) != []

    def test_a_per_stage_record_refuses_an_execution_arn(self) -> None:
        """An ARN holds an account identifier, which this repository forbids; only dispositions are
        filed.
        """
        payload = _ruled_week(FRIDAY)
        payload["executions"][2]["stage_scope"] = {
            "degraded": False,
            "stages": {
                "Backtester": {
                    "disposition": "ENABLED_COMPLETED",
                    "recorded_by_execution_arn": "arn:aws:states:us-east-1:000:execution:x:y",
                }
            },
        }
        assert _errors(payload) != []


# ── the consumer grades the ruled metric ────────────────────────────────────


class TestTheConsumerGradesTheRuledMetric:
    def test_two_weeks_of_one_run_plus_two_skips_are_MET(self, tmp_path) -> None:
        clause = _clause(_seed(tmp_path, _ruled_week))
        assert clause.met, clause.detail
        assert not clause.unmeasurable
        assert "gate-passing execution" in clause.detail

    def test_two_gate_passing_executions_in_a_week_are_UNMET(self, tmp_path) -> None:
        """A second real run in one week is what the ceiling exists to catch."""

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution("uuid_second_run", f"{anchor.isoformat()}T20:00:00+00:00", 4000.0)
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert not clause.unmeasurable
        assert "2 gate-passing executions, ceiling 1" in clause.detail

    def test_the_reason_line_names_gate_passing_executions_not_raw_starts(self, tmp_path) -> None:
        """A reason that quotes raw starts sends an operator looking for reruns that do not
        exist.
        """

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution("uuid_second_run", f"{anchor.isoformat()}T20:00:00+00:00", 4000.0)
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert "starts, ceiling" not in clause.detail
        assert "Succeed-skips excluded" in clause.detail

    def test_a_watch_rerun_fails_regardless_of_duration(self, tmp_path) -> None:
        """The name identifies a rerun, so a rerun that skips in two seconds still counts."""

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution(
                    # Named for this anchor's week, because a rerun is graded against the week it
                    # retries.
                    f"{LEGACY_WEEKLY_RERUN_NAME_PREFIX}{anchor.isoformat()}-1",
                    f"{anchor.isoformat()}T21:00:00+00:00",
                    1.0,
                )
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert not clause.unmeasurable
        assert "watch-rerun" in clause.detail
        assert "regardless of duration" in clause.detail

    def test_a_long_rerun_also_fails(self, tmp_path) -> None:
        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution(
                    f"{LEGACY_WEEKLY_RERUN_NAME_PREFIX}{anchor.isoformat()}-2",
                    f"{anchor.isoformat()}T21:00:00+00:00",
                    9000.0,
                    status="FAILED",
                )
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert "watch-rerun" in clause.detail

    def test_a_running_execution_counts_as_a_run_not_as_a_fast_skip(self, tmp_path) -> None:
        """`duration_seconds: null` means no answer; read as zero it would drop a live run from the
        count.
        """

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution(
                    "uuid_in_flight", f"{anchor.isoformat()}T22:00:00+00:00", None, status="RUNNING"
                )
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert "2 gate-passing executions" in clause.detail

    def test_a_succeed_skip_at_exactly_the_threshold_is_a_run(self, tmp_path) -> None:
        """The skip rule is strictly less than the threshold, so the boundary case counts as a
        run.
        """

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution(
                    "uuid_exactly_at_threshold",
                    f"{anchor.isoformat()}T23:00:00+00:00",
                    WEEKLY_RUN_DAY_GATE_SKIP_MAX_SECONDS,
                )
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met

    def test_a_failed_short_execution_is_not_a_skip(self, tmp_path) -> None:
        """A skip ends SUCCEEDED; a three-second failure is the pipeline dying at launch."""

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["executions"].append(
                _execution(
                    "uuid_died_at_launch",
                    f"{anchor.isoformat()}T23:30:00+00:00",
                    2.0,
                    status="FAILED",
                )
            )
            payload["executions_started"] = len(payload["executions"])
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met


# ── an old-schema week is UNMEASURABLE, never a pass ────────────────────────


class TestAnOldSchemaWeekIsUnmeasurable:
    def test_a_v1_document_reads_unmeasurable_with_a_named_reason(self, tmp_path) -> None:
        """A v1 week cannot answer the question asked, so it reads `[?]`, neither met nor a plain
        miss.
        """
        clause = _clause(_seed(tmp_path, lambda _anchor: _v1_week(starts=1)))
        assert not clause.met
        assert clause.unmeasurable
        assert "schema_version is None" in clause.detail
        assert "unmeasurable, not a pass" in clause.detail

    def test_a_v1_document_under_the_old_ceiling_is_still_not_met(self, tmp_path) -> None:
        """A reader still grading `executions_started` would call this one-start week met."""
        clause = _clause(_seed(tmp_path, lambda _anchor: _v1_week(starts=1)))
        assert not clause.met

    def test_a_mixed_window_is_a_finding_not_a_shrug(self, tmp_path) -> None:
        """One stale week beside one week genuinely over the ceiling. `[?]`
        there would hide a real finding behind an unreadable week."""

        def document_for(anchor: dt.date) -> dict[str, Any]:
            if anchor == weekly_anchor(WINDOW[-1]):
                payload = _ruled_week(anchor)
                payload["executions"].append(
                    _execution("uuid_second_run", f"{anchor.isoformat()}T20:00:00+00:00", 4000.0)
                )
                payload["executions_started"] = len(payload["executions"])
                return payload
            return _v1_week()

        clause = _clause(_seed(tmp_path, document_for))
        assert not clause.met
        assert not clause.unmeasurable
        assert "unmeasurable" in clause.detail
        assert "ceiling 1" in clause.detail

    def test_an_unknown_future_version_is_also_unmeasurable(self, tmp_path) -> None:
        """Any version but the expected one is refused, not only v1."""

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["schema_version"] = "legacy-weekly-executions.v3"
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert clause.unmeasurable


# ── the optional window is checked before a count is trusted ────────────────


class TestTheDeclaredWindowGatesTheClause:
    """A week collected over the wrong span gives a plausible but wrong count, so the declared
    window must match the week being graded.
    """

    def test_a_correct_window_reads_exactly_as_no_window_at_all(self, tmp_path) -> None:
        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            start, end = expected_legacy_weekly_window(anchor)
            payload["window"] = {"start": start, "end": end}
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert clause.met, clause.detail
        assert not clause.unmeasurable

    def test_the_i9983_wrong_span_is_unmeasurable_with_both_spans_named(self, tmp_path) -> None:
        """Uses `anchor-6..anchor`, a span a producer really filed: it holds the skips and none of
        the runs.
        """

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["window"] = {
                "start": (anchor - dt.timedelta(days=6)).isoformat(),
                "end": anchor.isoformat(),
            }
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert clause.unmeasurable, clause.detail
        anchor = weekly_anchor(WINDOW[-1])
        expected_start, expected_end = expected_legacy_weekly_window(anchor)
        assert expected_start in clause.detail and expected_end in clause.detail
        declared_start = (anchor - dt.timedelta(days=6)).isoformat()
        assert declared_start in clause.detail and anchor.isoformat() in clause.detail

    def test_a_window_mismatch_is_never_read_as_met_or_as_a_plain_unmet(self, tmp_path) -> None:
        """A wrong window is a broken reading, not a finding about the pipeline, so it must be
        `[?]`.
        """

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            payload["window"] = {"start": "2000-01-01", "end": "2000-01-02"}
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert clause.unmeasurable

    def test_a_window_mismatch_beside_a_genuine_ceiling_violation_is_a_finding_not_a_shrug(
        self, tmp_path
    ) -> None:
        """When the other week breaks the ceiling, `[?]` would hide a real finding."""

        def document_for(anchor: dt.date) -> dict[str, Any]:
            if anchor == weekly_anchor(WINDOW[-1]):
                payload = _ruled_week(anchor)
                payload["executions"].append(
                    _execution("uuid_second_run", f"{anchor.isoformat()}T20:00:00+00:00", 4000.0)
                )
                payload["executions_started"] = len(payload["executions"])
                return payload
            payload = _ruled_week(anchor)
            payload["window"] = {"start": "2000-01-01", "end": "2000-01-02"}
            return payload

        clause = _clause(_seed(tmp_path, document_for))
        assert not clause.met
        assert not clause.unmeasurable
        assert "window" in clause.detail
        assert "ceiling 1" in clause.detail


# ── malformed v2 documents are red readings, not exceptions ─────────────────


class TestAMalformedVersionTwoDocumentIsARedReading:
    @pytest.mark.parametrize(
        ("mutate", "expected"),
        [
            (lambda d: d.update(executions="three"), "`executions` is 'three'"),
            (lambda d: d["executions"].append("not-an-object"), "not an object"),
            (lambda d: d["executions"][0].update(name=""), "not an execution name"),
            (lambda d: d["executions"][0].update(status=None), "not a status"),
            (lambda d: d["executions"][0].update(duration_seconds=True), "not a duration"),
            (lambda d: d.update(executions_started=99), "disagrees with itself"),
            (lambda d: d.update(executions_started="3"), "not a count"),
        ],
        ids=[
            "executions is not a list",
            "an entry is not an object",
            "an empty name",
            "a null status",
            "a boolean duration",
            "the count contradicts the list",
            "the count is a string",
        ],
    )
    def test_each_shape_is_named_and_unmet(self, tmp_path, mutate, expected: str) -> None:
        """The producer is outside this repository. An exception here would leave `evaluate` and
        take the gate, the ladder and the board render down together.
        """

        def week(anchor: dt.date) -> dict[str, Any]:
            payload = _ruled_week(anchor)
            mutate(payload)
            return payload

        clause = _clause(_seed(tmp_path, week))
        assert not clause.met
        assert not clause.unmeasurable, "a malformed document is our producer's fault, not our read"
        assert expected in clause.detail


# ── phase 4 keeps counting every start ──────────────────────────────────────


class TestPhaseFourStillCountsEveryStart:
    """Decommissioned means no starts at all, so at phase 4 even a skip shows the trigger is
    alive.
    """

    def test_a_week_of_skips_alone_is_unmet_at_the_zero_ceiling(self, tmp_path) -> None:
        def week(anchor: dt.date) -> dict[str, Any]:
            day = anchor.isoformat()
            return {
                "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
                "executions_started": 2,
                "executions": [
                    _execution("uuid_thursday", f"{day}T09:00:49+00:00", 3.0),
                    _execution("uuid_friday", f"{day}T09:00:49+00:00", 2.8),
                ],
                "source": "fixture",
            }

        store = _seed(tmp_path, week)
        phase4 = _clause(
            store,
            name="old_sf_execution_count_zero",
            maximum=0,
            minimum=0,
            skips_count_as_runs=True,
        )
        assert not phase4.met
        assert "2 starts, ceiling 0" in phase4.detail
        # Phase 0 is UNMET for the opposite reason: phase 4 sees two starts where it requires none,
        # and phase 0 sees no gate-passing run where it requires one. Skips alone mean the weekly
        # never ran.
        phase0 = _clause(store)
        assert not phase0.met
        assert not phase0.unmeasurable
        assert "did not run this week" in phase0.detail

    def test_an_empty_week_meets_the_zero_ceiling(self, tmp_path) -> None:
        def week(_anchor: dt.date) -> dict[str, Any]:
            return {
                "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
                "executions_started": 0,
                "executions": [],
                "source": "fixture",
            }

        clause = _clause(
            _seed(tmp_path, week),
            name="old_sf_execution_count_zero",
            maximum=0,
            minimum=0,
            skips_count_as_runs=True,
        )
        assert clause.met


# ── policy §7.4: the guard is verified to FAIL without the fix ──────────────


def _superseded_reading(store: LocalStore, maximum: int = 1) -> bool:
    """The superseded rule (`executions_started` against the ceiling), rebuilt so two readings of
    one store can be compared. It stays out of `gate.py` so production cannot reach it.
    """
    for day in WINDOW:
        key = legacy_weekly_executions_key(weekly_anchor(day).isoformat())
        document = json.loads(store.get_bytes(key).decode("utf-8"))
        started = document.get("executions_started")
        if not isinstance(started, int) or started > maximum:
            return False
    return True


class TestTheFixChangesTheReading:
    """The same week (one real run, two short skips) reads differently under the old and new
    metrics.
    """

    def test_the_same_week_reads_MET_after_and_UNMET_before(self, tmp_path) -> None:
        store = _seed(tmp_path, _ruled_week)
        after = _clause(store).met
        before = _superseded_reading(store)
        assert after is True, "the amended clause must accept the ruled week"
        assert before is False, "the superseded clause must have rejected it"
        assert after != before, (
            "the two readings are identical, so this fixture demonstrates nothing — "
            "the fix is not exercised by it"
        )

    def test_the_superseded_reading_would_have_called_it_three_starts(self, tmp_path) -> None:
        """The difference comes from counting three starts in a week with one real run."""
        store = _seed(tmp_path, _ruled_week)
        document = json.loads(
            store.get_bytes(legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat())).decode(
                "utf-8"
            )
        )
        assert document["executions_started"] == 3
        assert len([e for e in document["executions"] if e["duration_seconds"] < 10]) == 2

    def test_every_mutation_this_module_makes_actually_changes_the_document(self) -> None:
        """A fixture edit that matched nothing would leave both readings on the same document."""
        base = _ruled_week(FRIDAY)
        mutated = copy.deepcopy(base)
        mutated["executions"].append(
            _execution("uuid_second_run", f"{FRIDAY.isoformat()}T20:00:00+00:00", 4000.0)
        )
        mutated["executions_started"] = len(mutated["executions"])
        assert mutated != base
        assert mutated["executions_started"] != base["executions_started"]


# ── one graded week, and a floor ────────────────────────────────────────────
#
# Grading one week instead of two is safe only with a lower bound, so each change is shown as a
# difference between two readings of one store.

ONE_WEEK_WINDOW = [FRIDAY]
TWO_WEEK_WINDOW = [FRIDAY - dt.timedelta(weeks=n) for n in reversed(range(2))]


def _seed_window(tmp_path: Path, window: list[dt.date], document_for) -> LocalStore:
    store = LocalStore(tmp_path)
    for day in window:
        anchor = weekly_anchor(day)
        key = legacy_weekly_executions_key(anchor.isoformat())
        store.put_bytes(key, json.dumps(document_for(anchor)).encode("utf-8"))
    return store


def _skips_only_week(anchor: dt.date) -> dict[str, Any]:
    """Three short skips and no run: the weekly pipeline never ran, which is worse than a
    duplicate.
    """
    day = anchor.isoformat()
    return {
        "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
        "executions_started": 3,
        "executions": [
            _execution("uuid_thursday", f"{day}T09:00:49.259000+00:00", 3.016),
            _execution("uuid_friday", f"{day}T09:00:49.312000+00:00", 3.907),
            _execution("uuid_saturday", f"{day}T09:00:49.100000+00:00", 2.8),
        ],
        "source": "states:ListExecutions, fixture",
    }


def _superseded_upper_bound_only(store: LocalStore, window: list[dt.date]) -> bool:
    """The clause without its lower bound: "at most one", which zero passes. Kept out of
    `gate.py`.
    """
    for day in window:
        key = legacy_weekly_executions_key(weekly_anchor(day).isoformat())
        document = json.loads(store.get_bytes(key).decode("utf-8"))
        runs = [
            e
            for e in document["executions"]
            if not (
                e["status"] == "SUCCEEDED"
                and e["duration_seconds"] is not None
                and e["duration_seconds"] < WEEKLY_RUN_DAY_GATE_SKIP_MAX_SECONDS
            )
        ]
        if any(e["name"].startswith(LEGACY_WEEKLY_RERUN_NAME_PREFIX) for e in runs):
            return False
        if len(runs) > 1:
            return False
    return True


class TestTheOneWeekWindowChangesTheReading:
    """Grading one week instead of two changes the reading."""

    def test_one_clean_week_is_MET_at_one_week_and_not_at_the_old_two(self, tmp_path) -> None:
        store = _seed_window(tmp_path, ONE_WEEK_WINDOW, _ruled_week)
        after = _clause_old_weekly_within_cadence(store, ONE_WEEK_WINDOW, minimum=1)
        before = _clause_old_weekly_within_cadence(store, TWO_WEEK_WINDOW, minimum=1)
        assert after.met is True, "the ruled week must clear phase 0 on its own"
        assert before.met is False, "the superseded two-week window had a second week to fill"
        assert after.met != before.met, (
            "both windows read the same, so this fixture demonstrates nothing — the "
            "window change is not exercised by it"
        )
        # Filling the second week makes the two-week reading agree, so the difference is the window
        # and not a store that nothing could satisfy.
        filled = _seed_window(tmp_path / "filled", TWO_WEEK_WINDOW, _ruled_week)
        assert _clause_old_weekly_within_cadence(filled, TWO_WEEK_WINDOW, minimum=1).met

    def test_the_registered_phase_zero_window_is_one_and_phase_four_keeps_two(self) -> None:
        from crucible.gate import GATES

        assert GATES["phase0"][0] == 1
        assert GATES["phase4"][0] == 2


class TestTheLowerBoundChangesTheReading:
    """Zero runs satisfy "at most one a week", so without a floor phase 0 could exit on a
    week the pipeline never ran.
    """

    def test_a_week_with_no_run_is_UNMET_now_and_was_MET_before(self, tmp_path) -> None:
        store = _seed_window(tmp_path, ONE_WEEK_WINDOW, _skips_only_week)
        after = _clause_old_weekly_within_cadence(store, ONE_WEEK_WINDOW, minimum=1)
        before = _superseded_upper_bound_only(store, ONE_WEEK_WINDOW)
        assert after.met is False, "a week with no weekly run must not read MET"
        assert before is True, "the upper-bound-only rule must have accepted it"
        assert after.met != before, (
            "the two readings are identical, so this fixture demonstrates nothing — "
            "the lower bound is not exercised by it"
        )
        # UNMET, not UNMEASURABLE: the document was read and lists no run. `[?]` would hide a
        # missing weekly run behind the symbol for an absent input.
        assert after.unmeasurable is False
        assert "did not run this week" in after.detail
        assert "floor 1" in after.detail

    def test_phase_four_still_reads_a_silent_week_as_MET(self, tmp_path) -> None:
        """The floor is set per call site: phase 4 grades a decommissioned pipeline, so it passes
        `minimum=0`.
        """
        store = _seed_window(tmp_path, TWO_WEEK_WINDOW, lambda a: _legacy_week_empty())
        phase4 = _clause_old_weekly_within_cadence(
            store,
            TWO_WEEK_WINDOW,
            name="old_sf_execution_count_zero",
            maximum=0,
            minimum=0,
            skips_count_as_runs=True,
        )
        assert phase4.met is True

    def test_an_unsatisfiable_bound_pair_is_refused_at_the_call_site(self, tmp_path) -> None:
        """`minimum > maximum` would read UNMET forever and look like a finding about the
        pipeline.
        """
        store = _seed_window(tmp_path, ONE_WEEK_WINDOW, _ruled_week)
        with pytest.raises(ValueError, match="no week can satisfy"):
            _clause_old_weekly_within_cadence(store, ONE_WEEK_WINDOW, maximum=0, minimum=1)


def _legacy_week_empty() -> dict[str, Any]:
    return {
        "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
        "executions_started": 0,
        "executions": [],
        "source": "fixture",
    }


class TestTheAmendmentFixturesActuallyDiffer:
    """A fixture edit that matched nothing would make the comparisons above prove nothing."""

    def test_the_skips_only_week_really_differs_from_the_ruled_week(self) -> None:
        ruled = _ruled_week(FRIDAY)
        silent = _skips_only_week(FRIDAY)
        assert ruled != silent
        long_runs = [
            e
            for e in ruled["executions"]
            if e["duration_seconds"] >= WEEKLY_RUN_DAY_GATE_SKIP_MAX_SECONDS
        ]
        silent_runs = [
            e
            for e in silent["executions"]
            if e["duration_seconds"] >= WEEKLY_RUN_DAY_GATE_SKIP_MAX_SECONDS
        ]
        assert len(long_runs) == 1
        assert silent_runs == []

    def test_the_two_windows_really_name_different_evidence(self, tmp_path) -> None:
        store = _seed_window(tmp_path, TWO_WEEK_WINDOW, _ruled_week)
        one = _clause_old_weekly_within_cadence(store, ONE_WEEK_WINDOW, minimum=1)
        two = _clause_old_weekly_within_cadence(store, TWO_WEEK_WINDOW, minimum=1)
        assert set(one.evidence) < set(two.evidence)
        assert len(one.evidence) == 1 and len(two.evidence) == 2
