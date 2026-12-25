"""The run manifest says whether a run was live or a replay, and the gate counts only live ones.

The schema requires `run_mode` with no default, `run_job` writes what the invocation declared or
refuses to run, and the gate does not count a replay as a live Saturday. Each part is tested
against the others' real output.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest
from jsonschema import Draft202012Validator

import crucible.gate as gate_module
from crucible.keys import manifest_key
from crucible.manifest import (
    PREDECESSOR_SCHEMA_VERSION,
    RUN_MANIFEST_SCHEMA_VERSION,
    ManifestValidationError,
    load_schema,
    load_schema_for,
    validate,
)
from crucible.runmode import (
    RUN_MODE_ENV,
    RUN_MODE_LIVE,
    RUN_MODE_REPLAY,
    RUN_MODES,
    RunModeError,
    resolve_run_mode,
)
from crucible.runner import run_job
from crucible.store import LocalStore

#: A real NYSE session, fixed so the subject does not move with the clock.
FRIDAY = dt.date(2026, 8, 28)


# The contract.


class TestTheSchemaCanExpressLiveOrReplayAndRefusesSilence:
    def test_run_mode_is_required(self) -> None:
        assert "run_mode" in load_schema()["required"]

    def test_run_mode_has_no_default(self) -> None:
        """With a default, a producer that forgot the field would make a replay look live."""
        assert "default" not in load_schema()["properties"]["run_mode"]

    def test_the_vocabulary_is_closed_and_is_the_producers_own(self) -> None:
        """Compared with `crucible.runmode`, so the two cannot drift apart."""
        assert tuple(load_schema()["properties"]["run_mode"]["enum"]) == RUN_MODES

    def test_a_manifest_with_no_run_mode_is_refused(self) -> None:
        document = _manifest()
        del document["run_mode"]
        with pytest.raises(ManifestValidationError, match="run_mode"):
            validate(document)

    @pytest.mark.parametrize("mode", ["", "LIVE", "saturday", "backfill", "true"])
    def test_a_mode_outside_the_vocabulary_is_refused(self, mode: str) -> None:
        with pytest.raises(ManifestValidationError):
            validate(_manifest(run_mode=mode))

    def test_the_field_is_not_derivable_from_either_date(self) -> None:
        """The same trading day and calendar date can carry both modes, so no date reveals the
        mode.
        """
        live = _manifest(run_mode=RUN_MODE_LIVE)
        replay = _manifest(run_mode=RUN_MODE_REPLAY)
        validate(live)
        validate(replay)
        assert live["trading_day"] == replay["trading_day"]
        assert live["calendar_date"] == replay["calendar_date"]


class TestManifestsWrittenBeforeTheFieldStayReadable:
    """Each manifest is checked against the version it declares, so older ones stay readable.

    They are not backfilled: that would claim a mode nobody observed.
    """

    def test_a_v1_document_still_validates(self) -> None:
        document = _manifest()
        del document["run_mode"]
        document["schema_version"] = PREDECESSOR_SCHEMA_VERSION
        validate(document)

    def test_the_frozen_predecessor_never_gained_the_field(self) -> None:
        assert "run_mode" not in load_schema_for(PREDECESSOR_SCHEMA_VERSION)["properties"]

    def test_a_v1_document_is_still_held_to_v1s_own_rules(self) -> None:
        """An old document that was always invalid stays invalid."""
        document = _manifest()
        del document["run_mode"]
        document["schema_version"] = PREDECESSOR_SCHEMA_VERSION
        document["status"] = "degraded"
        with pytest.raises(ManifestValidationError):
            validate(document)

    def test_an_unknown_version_is_refused_not_checked_against_the_newest(self) -> None:
        with pytest.raises(ManifestValidationError, match="run_manifest.v9"):
            validate(_manifest(schema_version="run_manifest.v9"))

    def test_a_document_declaring_no_version_is_refused(self) -> None:
        document = _manifest()
        del document["schema_version"]
        with pytest.raises(ManifestValidationError, match="schema_version"):
            validate(document)


# The producer.


class TestTheProducerWritesWhatTheInvocationDeclared:
    @pytest.mark.parametrize("mode", RUN_MODES)
    def test_run_job_records_the_declared_mode(self, store: LocalStore, mode: str) -> None:
        run_job("smoke", lambda ctx: None, store=store, trading_day=FRIDAY, run_mode=mode)
        assert _written(store, "smoke")["run_mode"] == mode

    def test_the_same_day_produces_both_modes(self, store: LocalStore) -> None:
        """One trading day, two invocations, two recorded modes, so the date cannot have decided."""
        run_job("smoke", lambda ctx: None, store=store, trading_day=FRIDAY, run_mode=RUN_MODE_LIVE)
        first = _written(store, "smoke")["run_mode"]
        run_job(
            "smoke", lambda ctx: None, store=store, trading_day=FRIDAY, run_mode=RUN_MODE_REPLAY
        )
        second = _written(store, "smoke")["run_mode"]
        assert (first, second) == (RUN_MODE_LIVE, RUN_MODE_REPLAY)

    def test_a_failed_run_still_records_its_mode(self, store: LocalStore) -> None:
        """A failed replay must not read as a failed live Saturday."""

        def boom(ctx: object) -> None:
            raise ValueError("deliberate")

        with pytest.raises(ValueError):
            run_job(
                "smoke",
                boom,
                store=store,
                trading_day=FRIDAY,
                run_mode=RUN_MODE_REPLAY,
                transient_retry=False,
            )
        document = _written(store, "smoke")
        assert document["status"] == "failed"
        assert document["run_mode"] == RUN_MODE_REPLAY

    def test_an_invocation_that_declares_nothing_is_refused(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Clears the suite's `declared_run_mode` fixture, so a default added to `resolve_run_mode`
        would fail here.
        """
        monkeypatch.delenv(RUN_MODE_ENV, raising=False)
        with pytest.raises(RunModeError):
            run_job("smoke", lambda ctx: None, store=store, trading_day=FRIDAY)

    def test_the_refusal_happens_before_the_job_body_runs(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(RUN_MODE_ENV, raising=False)
        ran: list[bool] = []
        with pytest.raises(RunModeError):
            run_job("smoke", lambda ctx: ran.append(True), store=store, trading_day=FRIDAY)
        assert not ran, "the job body ran before the invocation had declared its mode"

    def test_an_undeclared_run_writes_no_manifest(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(RUN_MODE_ENV, raising=False)
        with pytest.raises(RunModeError):
            run_job("smoke", lambda ctx: None, store=store, trading_day=FRIDAY)
        with pytest.raises(KeyError):
            store.get_bytes(manifest_key("smoke", FRIDAY.isoformat()))


class TestResolutionOrderIsExplicitThenEnvironmentThenRefusal:
    def test_the_explicit_value_wins_over_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(RUN_MODE_ENV, RUN_MODE_LIVE)
        assert resolve_run_mode(RUN_MODE_REPLAY) == RUN_MODE_REPLAY

    def test_the_environment_answers_when_nothing_explicit_is_passed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(RUN_MODE_ENV, RUN_MODE_REPLAY)
        assert resolve_run_mode() == RUN_MODE_REPLAY

    @pytest.mark.parametrize("value", ["", "LIVE", "yes", "replay "])
    def test_a_junk_environment_value_is_refused_not_ignored(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """A typo in a workflow must be refused, never fall through to a default and read as
        live.
        """
        monkeypatch.setenv(RUN_MODE_ENV, value)
        with pytest.raises(RunModeError):
            resolve_run_mode()

    def test_an_explicit_value_outside_the_vocabulary_is_refused(self) -> None:
        with pytest.raises(RunModeError):
            resolve_run_mode("saturday")

    def test_the_refusal_names_how_to_fix_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(RUN_MODE_ENV, raising=False)
        with pytest.raises(RunModeError) as caught:
            resolve_run_mode()
        message = str(caught.value)
        assert "--run-mode" in message
        assert RUN_MODE_ENV in message


# The consumer.


class TestTheGateReadsWhatTheProducerWrote:
    """The gate reads manifests the real producer wrote, not hand-built ones."""

    def test_a_live_run_is_counted_and_a_replay_is_not(self, store: LocalStore) -> None:
        anchors = [gate_module.weekly_anchor(day) for day in _render_window()]
        for day in anchors:
            run_job(
                "weekly", lambda ctx: None, store=store, trading_day=day, run_mode=RUN_MODE_LIVE
            )
        live = gate_module._clause_live_saturdays_first_attempt_ok(store, _render_window())
        assert live.met and not live.unmeasurable

        for day in anchors:
            run_job(
                "weekly", lambda ctx: None, store=store, trading_day=day, run_mode=RUN_MODE_REPLAY
            )
        replayed = gate_module._clause_live_saturdays_first_attempt_ok(store, _render_window())
        assert not replayed.met and not replayed.unmeasurable
        assert "not live" in replayed.detail


# Helpers.


def _render_window() -> list[dt.date]:
    """Two consecutive weeks ending on a Wednesday: the ladder renders daily, but the weekly
    manifests are filed on Fridays.
    """
    wednesday = dt.date(2026, 9, 9)
    return [wednesday - dt.timedelta(weeks=n) for n in reversed(range(2))]


def _written(store: LocalStore, job: str) -> dict:
    return json.loads(store.get_bytes(manifest_key(job, FRIDAY.isoformat())).decode("utf-8"))


def _manifest(**overrides: object) -> dict:
    """A valid `run_manifest.v2` with only the required fields, so removing one tests a
    requirement.
    """
    document = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": "01JG0000000000000000000000",
        "job": "weekly",
        "run_mode": RUN_MODE_LIVE,
        "trading_day": "2026-08-28",
        "calendar_date": "2026-08-29",
        "status": "ok",
        "reason": "",
        "started": "2026-08-29T13:00:00Z",
        "finished": "2026-08-29T13:04:11Z",
        # The schema refuses the all-zero placeholder sha.
        "code_sha": "2" * 40,
        "release_sha": "1" * 40,
        "seed": 20260828,
        "inputs": [],
        "outputs": [],
        "rows_in": 0,
        "rows_out": 0,
        "rows_rejected": [],
        "cost_usd": 0.0,
        "llm_calls": [],
        "resource": {
            "instance_type": "local",
            "spot": False,
            "escalated_to_on_demand": False,
            "interruptions": 0,
            "mem_peak_mb": 0.0,
            "disk_free_mb": 0.0,
        },
        "metrics": [],
        "attempts": [{"n": 1, "reason": "initial"}],
    }
    document.update(overrides)
    return document


def test_the_floor_fixture_is_actually_conformant() -> None:
    """If this fixture stopped validating, every refusal above would pass for the wrong reason."""
    Draft202012Validator.check_schema(load_schema())
    validate(_manifest())
