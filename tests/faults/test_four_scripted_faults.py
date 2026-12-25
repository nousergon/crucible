"""The four faults, each end to end through the real runner and alerter.

Only three things are faked: the alert transport, the price source and the LLM client. Faults 2
and 3 raise from the real data and LLM paths, so a defect there fails these tests.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal

import pytest

from crucible.alerts import sweep
from crucible.data.daily import run_daily
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.data.sources import FramePriceSource
from crucible.llm import CallSite, SpendCap
from crucible.llm import call as llm_call
from crucible.manifest import manifest_key, validate
from crucible.release import POINTER_KEY, publish_release, resolve_release, wheel_key
from crucible.runner import RunContext, SpotInterruptionError, run_job, spot_interruption_guard
from crucible.store import ETAG_ABSENT, LocalStore

FRIDAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC)
AFTER_EVERY_DEADLINE = dt.datetime(2026, 8, 29, 23, 30, tzinfo=dt.UTC)
SHA = "a" * 40


def _run_and_capture(store, job, body, *, retry=True):
    """Run one job, expect it to raise, and hand back its manifest."""
    with pytest.raises(BaseException):  # noqa: B017 - the fault is the point
        run_job(job, body, store=store, trading_day=FRIDAY, now=NOW, transient_retry=retry)
    return json.loads(store.get_bytes(manifest_key(job, FRIDAY.isoformat())))


def _assert_full_telemetry(manifest: dict) -> None:
    """All five telemetry signal classes, under one correlation id, checked through the schema."""
    validate(manifest)
    assert manifest["run_id"]
    assert manifest["resource"]["instance_type"]  # class 3
    assert manifest["cost_usd"] >= 0  # class 2
    assert "inputs" in manifest and "outputs" in manifest  # class 4
    assert isinstance(manifest["metrics"], list)  # class 5


def _failure_pages(store, transport) -> int:
    """How many failure pages the alerter emits for the state a fault left.

    Absence pages are not counted: these stores hold one job, so every other job is absent.
    """
    sweep(store, now=AFTER_EVERY_DEADLINE, transport=transport, sweep_run_id="0" * 26)
    return sum(1 for call in transport.calls if call.kwargs.get("source") == "crucible-v2/failure")


class TestFaultOneSpotTerminatedMidJob:
    """A reclaimed box must still leave a manifest, or the cause is lost."""

    def test_it_fails_with_the_right_reason_full_telemetry_and_one_page(
        self, tmp_path, transport
    ) -> None:
        store = LocalStore(tmp_path)

        def reclaimed(ctx: RunContext) -> None:
            ctx.record_rows(rows_in=100, rows_out=0)
            os.kill(os.getpid(), signal.SIGTERM)

        with spot_interruption_guard():
            manifest = _run_and_capture(store, "data.daily", reclaimed, retry=False)

        assert manifest["status"] == "failed"
        assert "spot_interruption" in manifest["reason"]
        _assert_full_telemetry(manifest)
        assert _failure_pages(store, transport) == 1

    def test_the_declared_class_retries_it_once_before_paging(self, tmp_path, transport) -> None:
        """A reclaimed spot box should not page when a fresh instance would succeed."""
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption: reclaimed")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        manifest = json.loads(store.get_bytes(manifest_key("data.daily", FRIDAY.isoformat())))
        assert manifest["status"] == "ok"
        assert [a["reason"] for a in manifest["attempts"]] == ["initial", "spot_interruption"]
        assert _failure_pages(store, transport) == 0


class TestFaultTwoDataSourceWithheld:
    def test_it_fails_with_the_right_reason_full_telemetry_and_one_page(
        self, tmp_path, transport
    ) -> None:
        """The price source withholds every ticker, as in a live outage, and the source itself
        refuses.

        A source that zero-filled an absent ticker instead would turn this red.
        """
        store = LocalStore(tmp_path)

        def withheld(ctx: RunContext) -> None:
            run_daily(
                ctx,
                point_in_time=UnavailablePointInTimeSource(
                    reason="synthetic fixture market carries no fundamentals"
                ),
                source=FramePriceSource({}),
                expected_symbols=["AAA", "BBB", "CCC"],
            )

        manifest = _run_and_capture(store, "data.daily", withheld)
        assert manifest["status"] == "failed"
        assert "MissingSourceError" in manifest["reason"]
        assert "AAA" in manifest["reason"]
        _assert_full_telemetry(manifest)
        assert _failure_pages(store, transport) == 1

    def test_a_withheld_source_is_not_in_the_transient_class(self, tmp_path) -> None:
        """A fresh instance does not fix a silent vendor, so a retry would only delay the page."""
        from crucible.data.sources import MissingSourceError
        from crucible.runner import classify_transient

        assert classify_transient(MissingSourceError("source frame(s) are empty")) is None

    def test_five_jobs_hitting_one_outage_produce_one_page(self, tmp_path, transport) -> None:
        """Five jobs hit by one outage collapse to one page.

        This tests `crucible.alerts.group_pages`, so the reason text is scripted: no production
        exception carries the phrase its cause matchers look for.
        """
        store = LocalStore(tmp_path)
        for job in ("data.daily", "experiment.run", "experiment.grade", "report", "drift"):

            def withheld(ctx: RunContext) -> None:
                raise RuntimeError("data source yfinance is unreachable")

            _run_and_capture(store, job, withheld)
        assert _failure_pages(store, transport) == 1


_ROUTER_500_SITE = CallSite(
    callsite_id="faults.router_probe",
    purpose="induce a provider 5xx through crucible.llm.call",
    capability_class="high",
    max_usd_per_call=1.0,
    owner="tests.faults",
)


class _Provider5xxClient:
    """A transport whose `.complete()` raises a provider 5xx."""

    def complete(self, **_kwargs: object) -> None:
        raise RuntimeError("provider_5xx: router returned 503 service unavailable")


class TestFaultThreeRouterReturns500:
    def test_it_fails_with_the_right_reason_full_telemetry_and_one_page(
        self, tmp_path, transport, monkeypatch
    ) -> None:
        """Only the provider transport is faked: the cap, registry lookup and ceiling check run for
        real.

        Swallowing the provider error would turn this red.
        """
        store = LocalStore(tmp_path)
        # Skip the private model registry; only routing is stubbed, so cap admission runs for real.
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        monkeypatch.setattr("krepis.router.resolve_group_spec", lambda *a, **k: (object(), {}))
        monkeypatch.setattr("krepis.router.route_is_degraded", lambda _route: False)
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Provider5xxClient())

        def router_500(ctx: RunContext) -> None:
            llm_call(
                ctx,
                callsite_id=_ROUTER_500_SITE.callsite_id,
                capability_class=_ROUTER_500_SITE.capability_class,
                messages=[{"role": "user", "content": "probe"}],
                cap=SpendCap(cap_usd=5.0),
                estimate_usd=0.01,
                client_factory=lambda *a, **k: _Provider5xxClient(),
                registry={_ROUTER_500_SITE.callsite_id: _ROUTER_500_SITE},
            )

        # Retry off, so the first failure is the one asserted. The retry has its own test above.
        manifest = _run_and_capture(store, "experiment.run", router_500, retry=False)
        assert manifest["status"] == "failed"
        assert "provider_5xx" in manifest["reason"]
        assert manifest["llm_calls"] == [], (
            "the call raised before `crucible.llm.call` could record it — nothing "
            "was billed for a call that never completed"
        )
        _assert_full_telemetry(manifest)
        assert _failure_pages(store, transport) == 1

    def test_a_router_500_that_survives_the_retry_still_pages_exactly_once(
        self, tmp_path, transport, monkeypatch
    ) -> None:
        store = LocalStore(tmp_path)
        # Skip the private model registry; only routing is stubbed, so cap admission runs for real.
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        monkeypatch.setattr("krepis.router.resolve_group_spec", lambda *a, **k: (object(), {}))
        monkeypatch.setattr("krepis.router.route_is_degraded", lambda _route: False)
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Provider5xxClient())

        def router_500(ctx: RunContext) -> None:
            llm_call(
                ctx,
                callsite_id=_ROUTER_500_SITE.callsite_id,
                capability_class=_ROUTER_500_SITE.capability_class,
                messages=[{"role": "user", "content": "probe"}],
                cap=SpendCap(cap_usd=5.0),
                estimate_usd=0.01,
                client_factory=lambda *a, **k: _Provider5xxClient(),
                registry={_ROUTER_500_SITE.callsite_id: _ROUTER_500_SITE},
            )

        manifest = _run_and_capture(store, "experiment.run", router_500, retry=True)
        assert len(manifest["attempts"]) == 2
        assert _failure_pages(store, transport) == 1


class TestFaultFourStaleReleasePointer:
    def test_a_pointer_to_a_deleted_release_fails_the_job_rather_than_running_stale_code(
        self, tmp_path, transport
    ) -> None:
        """A job that installed nothing must not run whatever is already on the box."""
        store = LocalStore(tmp_path)
        publish_release(
            store,
            sha=SHA,
            wheel=b"wheel",
            lockfile=b"lock",
            test_summary="ok",
            workflow_run_url="",
            now=NOW,
        )
        store.compare_and_swap(
            POINTER_KEY,
            ETAG_ABSENT,
            json.dumps(
                {"sha": SHA, "target": "current", "pinned_at": "2026-06-01T00:00:00Z"}
            ).encode(),
        )
        (tmp_path / wheel_key(SHA)).unlink()

        def boot(ctx: RunContext) -> None:
            resolve_release(store)

        manifest = _run_and_capture(store, "data.daily", boot)
        assert manifest["status"] == "failed"
        assert "StaleReleasePointerError" in manifest["reason"]
        _assert_full_telemetry(manifest)
        assert _failure_pages(store, transport) == 1

    def test_an_unset_pointer_refuses_rather_than_choosing_a_release(self, tmp_path) -> None:
        from crucible.release import StaleReleasePointerError

        with pytest.raises(StaleReleasePointerError, match="unset"):
            resolve_release(LocalStore(tmp_path))


class TestEveryFaultLeavesADurableRecord:
    def test_the_alerts_bus_carries_a_row_for_each_page(self, tmp_path, transport) -> None:
        """Each page's cause can be rebuilt from stored records alone."""
        store = LocalStore(tmp_path)

        def withheld(ctx: RunContext) -> None:
            raise RuntimeError("data source yfinance is unreachable")

        _run_and_capture(store, "data.daily", withheld)
        result = sweep(store, now=AFTER_EVERY_DEADLINE, transport=transport, sweep_run_id="0" * 26)
        rows = [json.loads(store.get_bytes(k)) for k in result["bus_keys"]]
        assert any(r["condition"] == "failure" for r in rows)
        assert all(r["rendered"] for r in rows)
