"""A `--dry-run` reaches no provider and spends nothing.

When the run's store is capturing, `crucible.llm.call` uses a client with no transport that
records the request and refuses. It never invents a completion, because the text would steer the
rest of the rehearsal.
"""

from __future__ import annotations

import datetime as dt

import pytest

from crucible.llm import (
    CallSite,
    DryRunProviderCallRefused,
    ProviderCaptureLedger,
    active_provider_ledger,
    begin_provider_capture,
    call,
    end_provider_capture,
    provider_capture_of,
    provider_methods,
)
from crucible.runner import run_job
from crucible.store import LocalStore, capturing

TRADING_DAY = dt.date(2026, 9, 11)

#: Not a production call site; injected through `call`'s own `registry` parameter.
CALLSITE = "test.rehearsal_probe"
#: A router group. `_require_capability_class` refuses a model id, a provider or a base URL.
CAPABILITY_CLASS = "low"


@pytest.fixture
def registry() -> dict[str, CallSite]:
    from crucible.llm import load_registry

    known = load_registry()
    template = next(iter(known.values()))
    return {
        CALLSITE: CallSite(
            **{
                **{f: getattr(template, f) for f in template.__dataclass_fields__},
                "callsite_id": CALLSITE,
                "max_usd_per_call": 0.25,
            }
        )
    }


def _cap():
    from crucible.llm import SpendCap

    return SpendCap(cap_usd=100.0, spent_usd=0.0)


def _exploding_client_factory(*args, **kwargs):
    """Fails the test if `call` constructs a real client under capture.

    Checking only that no network was used would pass on any machine without credentials.
    """
    raise AssertionError(
        "a real provider client was constructed during a dry run — the capture is not sealed"
    )


class TestTheDoorRefusesUnderCapture:
    def test_a_captured_call_records_the_request_and_raises(self, registry, tmp_path) -> None:
        store = capturing(LocalStore(tmp_path / "store"))
        ledger = ProviderCaptureLedger()

        def body(ctx):
            ctx.provider_capture = ledger
            call(
                ctx,
                callsite_id=CALLSITE,
                capability_class=CAPABILITY_CLASS,
                messages=[
                    {"role": "system", "content": "you are a rehearsal"},
                    {"role": "user", "content": "twelve chars"},
                ],
                cap=_cap(),
                estimate_usd=0.01,
                registry=registry,
                client_factory=_exploding_client_factory,
            )

        with pytest.raises(DryRunProviderCallRefused) as excinfo:
            run_job(
                "fault.probe",
                body,
                store=store,
                trading_day=TRADING_DAY,
                run_mode="replay",
                transient_retry=False,
            )

        assert CALLSITE in str(excinfo.value)
        (record,) = ledger.calls
        assert record.callsite_id == CALLSITE
        assert record.capability_class == CAPABILITY_CLASS
        assert record.capability_group  # the ROUTER group, not a provider name
        assert record.method == "complete"
        assert record.messages == 2
        assert record.prompt_chars == len("you are a rehearsal") + len("twelve chars")
        assert record.admitted_usd == pytest.approx(0.25)
        assert record.estimate_usd == pytest.approx(0.01)

    def test_the_record_names_no_vendor_no_model_id_and_no_url(self, registry) -> None:
        """Call sites name a capability class so that providers appear nowhere else."""
        ledger = ProviderCaptureLedger()
        ctx = _bare_ctx(ledger)
        with pytest.raises(DryRunProviderCallRefused):
            call(
                ctx,
                callsite_id=CALLSITE,
                capability_class=CAPABILITY_CLASS,
                messages=[{"role": "user", "content": "hi"}],
                cap=_cap(),
                estimate_usd=0.01,
                registry=registry,
                client_factory=_exploding_client_factory,
            )
        rendered = ledger.render()
        for forbidden in ("anthropic", "openai", "claude-", "gpt-", "https://", "http://"):
            assert forbidden not in rendered.lower()

    def test_no_real_client_is_constructed_and_no_route_is_resolved(
        self, registry, monkeypatch
    ) -> None:
        """Resolving a route is itself an authenticated round trip to the router."""
        import krepis.router as router_module

        def _forbidden(*args, **kwargs):
            raise AssertionError("resolve_group_spec was reached during a dry run")

        monkeypatch.setattr(router_module, "resolve_group_spec", _forbidden)

        ledger = ProviderCaptureLedger()
        ctx = _bare_ctx(ledger)
        with pytest.raises(DryRunProviderCallRefused):
            call(
                ctx,
                callsite_id=CALLSITE,
                capability_class=CAPABILITY_CLASS,
                messages=[{"role": "user", "content": "hi"}],
                cap=_cap(),
                estimate_usd=0.01,
                registry=registry,
                client_factory=_exploding_client_factory,
            )

    def test_nothing_is_recorded_on_the_manifest_as_an_llm_call(self, registry, tmp_path) -> None:
        """A row for a call that never happened would feed the weekly spend total."""
        ledger = ProviderCaptureLedger()
        ctx = _bare_ctx(ledger)
        with pytest.raises(DryRunProviderCallRefused):
            call(
                ctx,
                callsite_id=CALLSITE,
                capability_class=CAPABILITY_CLASS,
                messages=[{"role": "user", "content": "hi"}],
                cap=_cap(),
                estimate_usd=0.01,
                registry=registry,
                client_factory=_exploding_client_factory,
            )
        assert ctx.llm_calls == []
        assert ctx.cost_usd == 0.0


class TestTheRefusalIsNeverReclassified:
    def test_a_fault_injected_run_still_reports_the_refusal_as_a_refusal(
        self, registry, tmp_path
    ) -> None:
        """As a `FaultProbeFailure`, the manifest would claim a router fault nobody observed."""
        from crucible.llm import FAULT_INJECTION_CAPABILITY_CLASSES

        ledger = ProviderCaptureLedger()
        ctx = _bare_ctx(ledger)
        ctx.fault_capability_class = next(iter(FAULT_INJECTION_CAPABILITY_CLASSES))

        with pytest.raises(DryRunProviderCallRefused):
            call(
                ctx,
                callsite_id=CALLSITE,
                capability_class=CAPABILITY_CLASS,
                messages=[{"role": "user", "content": "hi"}],
                cap=_cap(),
                estimate_usd=0.01,
                registry=registry,
                client_factory=_exploding_client_factory,
            )

    def test_a_backfill_session_loop_does_not_swallow_it(self) -> None:
        """In `SESSION_REFUSALS` it would be skipped per session, and a rehearsal that checked
        nothing would report a completed range.
        """
        from crucible.backfill import SESSION_REFUSALS

        assert DryRunProviderCallRefused not in SESSION_REFUSALS
        assert not any(
            issubclass(DryRunProviderCallRefused, refusal) for refusal in SESSION_REFUSALS
        )


class TestTheRefusalSetIsDerivedNotListed:
    def test_every_public_krepis_client_method_is_refused(self) -> None:
        """This package calls only `complete`, but any other client method, or a new one, must not
        leak.
        """
        from crucible.llm import _build_capturing_client_class

        derived = provider_methods()
        assert "complete" in derived, "the derivation has gone blind"
        assert len(derived) >= 3, derived

        cls = _build_capturing_client_class()
        for name in derived:
            assert name in cls.__dict__, (
                f"krepis.llm.LLMClient.{name} can reach a provider and the capturing "
                "client does not override it"
            )

    def test_the_capturing_client_is_not_a_krepis_client(self) -> None:
        """With no base class there is no inherited transport, so no code path to a provider."""
        from krepis.llm import LLMClient

        from crucible.llm import _build_capturing_client_class

        cls = _build_capturing_client_class()
        assert not issubclass(cls, LLMClient)
        assert cls.__bases__ == (object,)

    def test_every_refusal_raises_and_records(self, registry) -> None:
        """Each derived method is called, not only `complete`."""
        from crucible.llm import _capturing_client

        for name in provider_methods():
            ledger = ProviderCaptureLedger()
            client = _capturing_client(
                ledger,
                callsite_id=CALLSITE,
                capability_class=CAPABILITY_CLASS,
                capability_group="group",
                messages=1,
                admitted_usd=0.25,
                estimate_usd=0.01,
            )
            with pytest.raises(DryRunProviderCallRefused):
                getattr(client, name)(system="s", user_content="u")
            assert [record.method for record in ledger.calls] == [name]

    def test_a_blind_derivation_is_refused(self, monkeypatch) -> None:
        """An empty method set means the guard is blind, not that the client is safe."""
        from crucible import llm as llm_module

        monkeypatch.setattr(llm_module, "provider_methods", lambda: ())
        with pytest.raises(RuntimeError, match="blind guard"):
            llm_module._build_capturing_client_class()


class TestTheDoorIsTheOnlyDoor:
    def test_the_static_audit_is_what_makes_a_new_call_site_covered(self) -> None:
        """The capture sits at `crucible.llm.call`; a module that reaches a provider directly would
        escape it.
        """
        from pathlib import Path

        from crucible.llm import audit_call_sites

        findings = audit_call_sites(Path(__file__).resolve().parents[1] / "crucible")
        assert not findings, [f.describe() for f in findings]


class TestTheInvocationLedger:
    def test_begin_is_re_entrant_and_end_clears(self) -> None:
        try:
            first = begin_provider_capture()
            assert begin_provider_capture() is first
            assert active_provider_ledger() is first
        finally:
            end_provider_capture()
        assert active_provider_ledger() is None

    def test_an_empty_ledger_says_no_provider_was_reached(self) -> None:
        assert "would reach no model" in ProviderCaptureLedger().render()

    def test_run_job_attaches_a_ledger_when_the_store_captures(self, tmp_path) -> None:
        seen = {}
        try:
            begin_provider_capture()
            run_job(
                "report",
                lambda ctx: seen.update(ledger=provider_capture_of(ctx)),
                store=capturing(LocalStore(tmp_path / "store")),
                trading_day=TRADING_DAY,
                run_mode="replay",
            )
        finally:
            end_provider_capture()
        assert isinstance(seen["ledger"], ProviderCaptureLedger)

    def test_run_job_attaches_none_on_a_real_run(self, tmp_path) -> None:
        """A ledger left attached would make production refuse every call."""
        seen = {}
        run_job(
            "report",
            lambda ctx: seen.update(ledger=provider_capture_of(ctx)),
            store=LocalStore(tmp_path / "store"),
            trading_day=TRADING_DAY,
            run_mode="replay",
        )
        assert seen["ledger"] is None


def _bare_ctx(ledger: ProviderCaptureLedger):
    """A `RunContext` carrying ``ledger``, for tests of `call` rather than of `run_job`."""
    from crucible.runner import RunContext

    ctx = RunContext(
        run_id="0" * 26,
        job="fault.probe",
        trading_day=TRADING_DAY,
        calendar_date=TRADING_DAY,
        store=None,
        seed=1,
        started=dt.datetime(2026, 9, 11, 12, tzinfo=dt.UTC),
        run_mode="replay",
    )
    ctx.provider_capture = ledger
    return ctx
