"""The three ways the fault probe's router call can end; only one is evidence of a provider 5xx.

* Routing or reachability refusal: nothing upstream was contacted.
* Upstream transport failure: a 5xx or timeout from upstream, the only honest `induced` evidence.
* Upstream refusal: the upstream answered with a 4xx.

The trap is LiteLLM reporting a failure to connect as HTTP 500 with `Connection error.`: a check
on the status code alone would misread it. The payloads are the literal text real transports
produced.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible import llm
from crucible.fault_probe import (
    FAULT_PROBE_JOB,
    PROBE_OUTCOME_MARKER,
    PROBE_OUTCOME_ROUTING_REFUSAL,
    PROBE_OUTCOME_UPSTREAM_REFUSAL,
    PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE,
    PROBE_OUTCOMES,
    FaultProbeFailure,
    classify_probe_failure,
    probe_body,
    probe_outcome_from_reason,
)
from crucible.faults import FaultRecordRefusedError, record_fault
from crucible.manifest import manifest_key
from crucible.runner import SpotInterruptionError, classify_transient, run_job
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
BUS_KEY = "alerts/2026-08-28/failure.fault.probe.json"


def _put_bus_row(store: LocalStore, run_id: str) -> None:
    """Write a valid bus row about ``run_id``: `record_fault` requires the row
    to name the record's own run, so an empty `{}` row is (correctly) refused."""
    row = {"alert_id": run_id, "alert_id_is_run_id": True, "members": []}
    store.put_bytes(BUS_KEY, json.dumps(row).encode("utf-8"))


class _StatusError(RuntimeError):
    """What an `openai.APIStatusError` presents: a `status_code` and the upstream body in
    `str(exc)`.

    A stand-in, because `crucible` does not depend on the SDK that krepis uses.
    """

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


# Payloads captured from real transports.

#: Both members of the `chaos_probe` group were tried, and the upstream refused both.
MEASURED_UPSTREAM_400 = _StatusError(
    400,
    "Error code: 400 - {'error': {'message': \"litellm.BadRequestError: "
    "OpenAIException - Model Not Exist: you passed "
    "chaos-probe-decommissioned-i10126. Received Model Group=chaos_probe\\n"
    "Available Model Group Fallbacks=['chaos-probe-zhipu']\\nError doing the "
    "fallback: Unknown Model\", 'code': '400'}}",
)

#: The same group with its members pointed at an always-503 listener.
MEASURED_UPSTREAM_503 = _StatusError(
    503,
    "Error code: 503 - {'error': {'message': \"litellm.ServiceUnavailableError: "
    "ServiceUnavailableError: OpenAIException - chaos probe: this endpoint "
    "always fails. Received Model Group=chaos_probe\\nAvailable Model Group "
    "Fallbacks=['chaos-probe-zhipu']\\nError doing the fallback: "
    "litellm.ServiceUnavailableError: ServiceUnavailableError: OpenAIException "
    "- chaos probe: this endpoint always fails\", 'code': '503'}}",
)

#: The same group pointed at a dead port: a 500 in which no upstream answered.
MEASURED_CONNECT_FAILURE_500 = _StatusError(
    500,
    "Error code: 500 - {'error': {'message': \"litellm.InternalServerError: "
    "InternalServerError: OpenAIException - Connection error.. Received Model "
    "Group=chaos_probe\\nAvailable Model Group Fallbacks=['chaos-probe-zhipu']"
    "\\nError doing the fallback: litellm.InternalServerError: "
    "InternalServerError: OpenAIException - Connection error.\", 'code': '500'}}",
)

#: The router edge before `litellm` is consulted at all.
EDGE_401 = _StatusError(401, "Error code: 401 - Unauthorized")


class TestTheThreeCases:
    """The classifier on every captured payload."""

    def test_an_upstream_5xx_is_the_only_transport_failure(self) -> None:
        assert classify_probe_failure(MEASURED_UPSTREAM_503) == (
            PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE
        )

    def test_the_measured_5xx_is_in_the_declared_transient_class(self) -> None:
        # The retry class this fault exercises is keyed on this reading.
        assert classify_transient(MEASURED_UPSTREAM_503) == "provider_5xx"

    def test_an_upstream_4xx_is_a_refusal_not_a_transport_failure(self) -> None:
        assert classify_probe_failure(MEASURED_UPSTREAM_400) == PROBE_OUTCOME_UPSTREAM_REFUSAL

    def test_a_connect_failure_dressed_as_a_500_is_a_routing_refusal(self) -> None:
        # `classify_transient` says `provider_5xx` because the text contains " 500", but nothing
        # upstream answered.
        assert classify_transient(MEASURED_CONNECT_FAILURE_500) == "provider_5xx"
        assert classify_probe_failure(MEASURED_CONNECT_FAILURE_500) == (
            PROBE_OUTCOME_ROUTING_REFUSAL
        )

    def test_the_edge_401_is_a_routing_refusal(self) -> None:
        assert classify_probe_failure(EDGE_401) == PROBE_OUTCOME_ROUTING_REFUSAL

    def test_a_failure_with_no_status_at_all_is_a_routing_refusal(self) -> None:
        # Refused before any request was built.
        assert (
            classify_probe_failure(ValueError("capability class 'chaos_probe' is not routed"))
            == PROBE_OUTCOME_ROUTING_REFUSAL
        )

    def test_a_read_timeout_is_a_transport_failure(self) -> None:
        class ReadTimeout(RuntimeError):
            pass

        assert classify_probe_failure(ReadTimeout("read timeout")) == (
            PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE
        )

    def test_a_connect_timeout_is_a_routing_refusal(self) -> None:
        class ConnectTimeout(RuntimeError):
            pass

        # `classify_transient` puts both timeouts in one class; the probe may not, because a connect
        # timeout never reached an upstream.
        assert classify_transient(ConnectTimeout("timed out")) == "provider_timeout"
        assert classify_probe_failure(ConnectTimeout("timed out")) == (
            PROBE_OUTCOME_ROUTING_REFUSAL
        )

    def test_every_outcome_is_declared(self) -> None:
        assert set(PROBE_OUTCOMES) == {
            PROBE_OUTCOME_ROUTING_REFUSAL,
            PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE,
            PROBE_OUTCOME_UPSTREAM_REFUSAL,
        }


class _RaisingClient:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def complete(self, **_kwargs: object) -> None:
        raise self._exc


def _stub_router(monkeypatch) -> None:
    monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
    monkeypatch.setattr("krepis.router.resolve_group_spec", lambda *a, **k: (object(), {}))
    monkeypatch.setattr("krepis.router.route_is_degraded", lambda _route: False)


def _probe_manifest(store, monkeypatch, exc: BaseException) -> dict:
    """One real `fault.probe` run through the real runner against a transport
    that raises `exc`. Nothing is mocked but the transport."""
    _stub_router(monkeypatch)
    monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _RaisingClient(exc))
    with pytest.raises(BaseException):  # noqa: B017 - the failure is the point
        run_job(
            FAULT_PROBE_JOB,
            probe_body,
            store=store,
            trading_day=FRIDAY,
            transient_retry=False,
            fault_capability_class="chaos_probe",
        )
    return json.loads(store.get_bytes(manifest_key(FAULT_PROBE_JOB, FRIDAY.isoformat())))


class TestTheManifestCarriesTheOutcome:
    def test_the_reason_names_the_outcome(self, tmp_path, monkeypatch) -> None:
        manifest = _probe_manifest(LocalStore(tmp_path), monkeypatch, MEASURED_UPSTREAM_503)
        assert manifest["status"] == "failed"
        assert PROBE_OUTCOME_MARKER + PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE in manifest["reason"]
        assert probe_outcome_from_reason(manifest["reason"]) == (
            PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE
        )

    def test_a_4xx_run_records_the_refusal_outcome(self, tmp_path, monkeypatch) -> None:
        manifest = _probe_manifest(LocalStore(tmp_path), monkeypatch, MEASURED_UPSTREAM_400)
        assert probe_outcome_from_reason(manifest["reason"]) == PROBE_OUTCOME_UPSTREAM_REFUSAL

    def test_the_underlying_failure_is_still_readable(self, tmp_path, monkeypatch) -> None:
        # The manifest is the only durable record of what the router said.
        manifest = _probe_manifest(LocalStore(tmp_path), monkeypatch, MEASURED_UPSTREAM_400)
        assert "chaos-probe-decommissioned-i10126" in manifest["reason"]

    def test_a_spot_reclamation_is_not_swallowed_into_an_outcome(
        self, tmp_path, monkeypatch
    ) -> None:
        # `SpotInterruptionError` derives from BaseException, so the probe cannot catch it and file
        # a spot interruption as a router fault.
        store = LocalStore(tmp_path)
        manifest = _probe_manifest(
            store,
            monkeypatch,
            SpotInterruptionError(
                "spot_interruption: received signal 15; the instance is being reclaimed"
            ),
        )
        assert PROBE_OUTCOME_MARKER not in manifest["reason"]
        assert probe_outcome_from_reason(manifest["reason"]) is None


class TestTheRecordRefusesEverythingButATransportFailure:
    """Only an upstream transport failure can be filed as `induced`."""

    def _record(self, store, manifest) -> None:
        """File the record through `run_job`, as the CLI does, so a refusal leaves a failed
        manifest.
        """

        def job(ctx) -> None:
            record_fault(
                ctx,
                store,
                fault_id="router_returns_500",
                outcome="induced",
                target_job=FAULT_PROBE_JOB,
                trading_day=FRIDAY.isoformat(),
                run_id=manifest["run_id"],
                bus_key=BUS_KEY,
            )

        run_job("fault.record", job, store=store, trading_day=FRIDAY, transient_retry=False)

    def test_a_transport_failure_is_accepted(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        manifest = _probe_manifest(store, monkeypatch, MEASURED_UPSTREAM_503)
        _put_bus_row(store, manifest["run_id"])
        self._record(store, manifest)

    def test_an_upstream_4xx_is_refused(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        manifest = _probe_manifest(store, monkeypatch, MEASURED_UPSTREAM_400)
        _put_bus_row(store, manifest["run_id"])
        with pytest.raises(FaultRecordRefusedError, match="upstream_refusal"):
            self._record(store, manifest)

    def test_a_routing_refusal_is_refused(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        manifest = _probe_manifest(store, monkeypatch, MEASURED_CONNECT_FAILURE_500)
        _put_bus_row(store, manifest["run_id"])
        with pytest.raises(FaultRecordRefusedError, match="routing_refusal"):
            self._record(store, manifest)

    def test_a_probe_manifest_carrying_no_outcome_is_refused(self, tmp_path) -> None:
        # The job failed before it reached the router, so there is no evidence either way.
        store = LocalStore(tmp_path)

        def body(ctx) -> None:
            raise ValueError("no fault-injection capability class")

        with pytest.raises(ValueError):
            run_job(FAULT_PROBE_JOB, body, store=store, trading_day=FRIDAY, transient_retry=False)
        manifest = json.loads(store.get_bytes(manifest_key(FAULT_PROBE_JOB, FRIDAY.isoformat())))
        _put_bus_row(store, manifest["run_id"])
        with pytest.raises(FaultRecordRefusedError, match="no fault-probe outcome"):
            self._record(store, manifest)


class TestTheWrapperItself:
    def test_the_failure_carries_its_outcome_and_its_cause(self) -> None:
        failure = FaultProbeFailure(PROBE_OUTCOME_UPSTREAM_REFUSAL, MEASURED_UPSTREAM_400)
        assert failure.outcome == PROBE_OUTCOME_UPSTREAM_REFUSAL
        assert PROBE_OUTCOME_MARKER + PROBE_OUTCOME_UPSTREAM_REFUSAL in str(failure)

    def test_an_undeclared_outcome_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a declared fault-probe outcome"):
            FaultProbeFailure("something_else", MEASURED_UPSTREAM_400)

    def test_a_reason_with_no_marker_reads_none(self) -> None:
        assert probe_outcome_from_reason("MissingSourceError: no data") is None

    def test_a_reason_with_an_undeclared_marker_reads_none(self) -> None:
        assert probe_outcome_from_reason(PROBE_OUTCOME_MARKER + "invented") is None


def _non_probe_manifest(
    store, monkeypatch, exc: BaseException, *, job: str = "experiment.run"
) -> dict:
    """A job other than `fault.probe`, routed to a fault-injection class through
    `crucible.llm.call`.
    """
    _stub_router(monkeypatch)
    monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _RaisingClient(exc))

    def body(ctx) -> None:
        llm.call(
            ctx,
            callsite_id="faults.router_probe",
            capability_class="chaos_probe",
            messages=[{"role": "user", "content": "x"}],
            cap=llm.SpendCap(cap_usd=llm.DEFAULT_LLM_CAP_USD),
            estimate_usd=0.0,
        )

    with pytest.raises(BaseException):  # noqa: B017 - the failure is the point
        run_job(
            job,
            body,
            store=store,
            trading_day=FRIDAY,
            transient_retry=False,
            fault_capability_class="chaos_probe",
        )
    return json.loads(store.get_bytes(manifest_key(job, FRIDAY.isoformat())))


class TestANonProbeJobRoutedToFaultInjectionClassifiesToo:
    """Any job routed to a fault-injection class records an outcome, not only `fault.probe`.

    Without one, `status: failed` alone would be accepted as an `induced` record.
    """

    def test_the_manifest_carries_the_outcome(self, tmp_path, monkeypatch) -> None:
        manifest = _non_probe_manifest(LocalStore(tmp_path), monkeypatch, MEASURED_UPSTREAM_400)
        assert manifest["job"] == "experiment.run"
        assert manifest["fault_capability_class"] == "chaos_probe"
        assert probe_outcome_from_reason(manifest["reason"]) == PROBE_OUTCOME_UPSTREAM_REFUSAL

    def _record(self, store, manifest) -> None:
        def job(ctx) -> None:
            record_fault(
                ctx,
                store,
                fault_id="router_returns_500",
                outcome="induced",
                target_job="experiment.run",
                trading_day=FRIDAY.isoformat(),
                run_id=manifest["run_id"],
                bus_key=BUS_KEY,
            )

        run_job("fault.record", job, store=store, trading_day=FRIDAY, transient_retry=False)

    def test_a_4xx_is_refused(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        manifest = _non_probe_manifest(store, monkeypatch, MEASURED_UPSTREAM_400)
        _put_bus_row(store, manifest["run_id"])
        with pytest.raises(FaultRecordRefusedError, match="upstream_refusal"):
            self._record(store, manifest)

    def test_a_5xx_is_accepted(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        manifest = _non_probe_manifest(store, monkeypatch, MEASURED_UPSTREAM_503)
        _put_bus_row(store, manifest["run_id"])
        self._record(store, manifest)

    def test_a_job_routed_to_the_class_that_never_reached_the_router_is_refused(
        self, tmp_path
    ) -> None:
        # The run declared the override but failed before the router call, so no outcome was
        # classified and it proves nothing about the fault.
        store = LocalStore(tmp_path)

        def body(ctx) -> None:
            raise ValueError("blew up before reaching the router")

        with pytest.raises(ValueError):
            run_job(
                "experiment.run",
                body,
                store=store,
                trading_day=FRIDAY,
                transient_retry=False,
                fault_capability_class="chaos_probe",
            )
        manifest = json.loads(store.get_bytes(manifest_key("experiment.run", FRIDAY.isoformat())))
        _put_bus_row(store, manifest["run_id"])
        with pytest.raises(FaultRecordRefusedError, match="no fault-probe outcome"):
            self._record(store, manifest)

    def test_a_job_never_routed_to_a_fault_injection_class_is_outside_this_refusal(
        self, tmp_path
    ) -> None:
        # No override, so only the ordinary `induced` evidence check applies.
        store = LocalStore(tmp_path)

        def body(ctx) -> None:
            raise ValueError("an ordinary failure, nothing to do with fault injection")

        with pytest.raises(ValueError):
            run_job("experiment.run", body, store=store, trading_day=FRIDAY, transient_retry=False)
        manifest = json.loads(store.get_bytes(manifest_key("experiment.run", FRIDAY.isoformat())))
        assert "fault_capability_class" not in manifest
        _put_bus_row(store, manifest["run_id"])
        self._record(store, manifest)
