"""The fallback manifest always validates, whatever broke the first one.

When a run's manifest fails validation, a minimal one replaces it. It embeds the original reason
plus the validator's complaint, so an over-long `reason` would break it too and leave no manifest
at all. `reason` is therefore cut to the schema's limit.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.manifest import ManifestValidationError, load_schema, validate
from crucible.runner import _fit, _schema_max_length, run_job
from crucible.store import LocalStore

REASON_CAP = load_schema()["properties"]["reason"]["maxLength"]


def test_the_cap_is_read_from_the_schema_not_restated() -> None:
    """A hardcoded limit would drift the day the schema changes."""
    assert _schema_max_length("reason") == REASON_CAP
    # A field with no declared cap must answer None rather than a guess.
    assert _schema_max_length("run_id") is None


def test_fit_is_a_no_op_below_the_cap() -> None:
    assert _fit("short", REASON_CAP) == "short"
    assert _fit("x" * REASON_CAP, REASON_CAP) == "x" * REASON_CAP


def test_fit_marks_where_it_cut() -> None:
    """Otherwise a reader would hunt for a missing half that was never lost."""
    out = _fit("x" * (REASON_CAP * 3), REASON_CAP)
    assert len(out) <= REASON_CAP
    assert "truncated" in out
    assert out.startswith("x"), "the HEAD is kept — an exception's message leads"


def _overlong_reason() -> str:
    overlong = "the router refused: " + ("member skipped; " * 400)
    assert len(overlong) > REASON_CAP
    return overlong


def test_a_job_whose_reason_exceeds_the_cap_still_writes_a_manifest(tmp_path) -> None:
    """With no manifest, alerts would report that nothing was attempted."""
    store = LocalStore(tmp_path)

    with pytest.raises(RuntimeError):
        run_job(
            "fault.probe",
            lambda ctx: (_ for _ in ()).throw(RuntimeError(_overlong_reason())),
            store=store,
            trading_day=dt.date(2026, 9, 9),
            run_mode="replay",
            transient_retry=False,
        )

    written = store.get_bytes("runs/fault.probe/2026-09-09/run.json")
    manifest = json.loads(written)
    validate(manifest)
    assert manifest["status"] == "failed"
    assert len(manifest["reason"]) <= REASON_CAP


def test_an_overlong_reason_never_costs_the_job_its_own_fields(tmp_path) -> None:
    """The runner writes `reason`, so its overflow must not send the run to the fallback, which
    drops inputs, outputs, metrics, llm_calls and row counts.
    """
    store = LocalStore(tmp_path)

    def body(ctx) -> None:
        ctx.record_metric(
            {
                "name": "probe_reached_the_router",
                "module": "crucible.fault_probe",
                "metric_type": "gauge",
                "n_floor": 1,
                "status": "OK",
                "status_reason": "the probe reached the router before it was refused",
                "source_path": "crucible.fault_probe.probe_body",
                "last_updated_utc": "2026-09-09T00:00:00Z",
                "value": 1.0,
                "unit": "bool",
            }
        )
        ctx.rows_in = 7
        raise RuntimeError(_overlong_reason())

    with pytest.raises(RuntimeError):
        run_job(
            "fault.probe",
            body,
            store=store,
            trading_day=dt.date(2026, 9, 9),
            run_mode="replay",
            transient_retry=False,
        )

    manifest = json.loads(store.get_bytes("runs/fault.probe/2026-09-09/run.json"))
    validate(manifest)
    assert manifest["status"] == "failed"
    assert len(manifest["reason"]) <= REASON_CAP
    assert "truncated" in manifest["reason"], "a clipped reason must say it was clipped"
    assert "does not validate" not in manifest["reason"], (
        "an over-long reason must no longer reach the fallback at all — the "
        "fallback is for a JOB-contributed field the validator rejected"
    )
    assert manifest["rows_in"] == 7, "the job's own fields must survive"
    assert [m["name"] for m in manifest["metrics"]] == ["probe_reached_the_router"]


def test_the_fallback_keeps_the_validators_complaint_not_only_the_original(
    tmp_path,
) -> None:
    """The complaint leads when both cannot fit: the original reason is also in the box log."""
    store = LocalStore(tmp_path)

    def body(ctx) -> None:
        # A violation from the job itself (`rows_in` has `minimum: 0`); an over-long `reason` no
        # longer reaches the fallback.
        ctx.rows_in = -1
        raise RuntimeError("the job also failed, and this is why")

    with pytest.raises(RuntimeError):
        run_job(
            "fault.probe",
            body,
            store=store,
            trading_day=dt.date(2026, 9, 9),
            run_mode="replay",
            transient_retry=False,
        )
    manifest = json.loads(store.get_bytes("runs/fault.probe/2026-09-09/run.json"))
    assert "does not validate" in manifest["reason"]
    assert "The validator said" in manifest["reason"]
    assert "the job also failed" in manifest["reason"]


def test_the_fallback_itself_never_raises_validation(tmp_path) -> None:
    """`run_job` always leaves a manifest, and the exception that propagates is the job's own."""
    store = LocalStore(tmp_path)
    for length in (REASON_CAP - 1, REASON_CAP, REASON_CAP + 1, REASON_CAP * 10):
        day = dt.date(2026, 9, 9)
        with pytest.raises(RuntimeError) as caught:
            run_job(
                "fault.probe",
                lambda ctx, n=length: (_ for _ in ()).throw(RuntimeError("q" * n)),
                store=store,
                trading_day=day,
                run_mode="replay",
                transient_retry=False,
            )
        assert not isinstance(caught.value, ManifestValidationError), (
            f"a reason of {length} characters let the validator's exception escape "
            "instead of the job's"
        )
        validate(json.loads(store.get_bytes("runs/fault.probe/2026-09-09/run.json")))
