"""The `chaos_probe` router group never serves, so it is used to induce an LLM transport failure. It
must be reachable only by a deliberate per-run operator request recorded on the manifest: not
from an arm recipe, a real group's fallback, or a job that ignores the flag. The registry's own
fallback chains are checked in the private registry's validator, not here.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible import fault_probe, llm
from crucible.alerts import sweep
from crucible.cli import FAULT_CAPABILITY_CLASS_JOBS, build_parser
from crucible.manifest import manifest_key, validate
from crucible.runner import RunContext, run_job
from crucible.slots.arms import load_arm_specs
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC)
AFTER_EVERY_DEADLINE = dt.datetime(2026, 8, 29, 23, 30, tzinfo=dt.UTC)
PROBE_CLASS = "chaos_probe"


class _Refusing:
    """The upstream host refusing on the wire, at the surface `krepis.llm.LLMClient` calls.
    Everything above it in `crucible.llm.call` runs unfaked.
    """

    def complete(self, **_kwargs: object) -> None:
        raise RuntimeError("provider_5xx: model not found for the requested deployment")


class _Serving:
    """The upstream host answering, which must never happen."""

    model = "some-real-model"
    fallback_used = False
    served_deployment = None

    class usage:  # noqa: N801 - mirrors krepis' own attribute shape
        input_tokens = 1
        output_tokens = 1
        cache_read_tokens = 0
        cache_create_tokens = 0
        provider_cost_usd = 0.0

    def complete(self, **_kwargs: object) -> _Serving:
        return self


@pytest.fixture
def routed(monkeypatch):
    """Resolve the router without the private registry; return the list of group names it was asked
    for.
    """
    asked: list[str] = []

    def _resolve(group, **_kwargs):
        asked.append(group)
        return (object(), {})

    monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
    monkeypatch.setattr("krepis.router.resolve_group_spec", _resolve)
    monkeypatch.setattr("krepis.router.route_is_degraded", lambda _route: False)
    return asked


class TestTheClassIsAskableAndOnlyDeliberatelySo:
    def test_every_fault_injection_class_is_askable(self) -> None:
        """Fails if `llm_callsites.yaml` drops the class, which would leave no call site able to ask
        for it.
        """
        allowed = llm._capability_classes()
        for name in sorted(llm.FAULT_INJECTION_CAPABILITY_CLASSES):
            assert name in allowed, (
                f"{name!r} is declared a fault-injection target but is not askable, so "
                "fault 3 cannot be induced against any job"
            )

    def test_no_fault_injection_class_is_a_bare_router_tier(self) -> None:
        """A router tier is askable without the allowlist, so it would need no deliberate edit or
        reason.
        """
        from krepis.router import TIER_GROUPS

        tiers = frozenset(TIER_GROUPS) | frozenset(TIER_GROUPS.values())
        assert not (llm.FAULT_INJECTION_CAPABILITY_CLASSES & tiers), (
            "a fault-injection class became a router TIER group; it is now askable "
            "without the deliberate allowlist edit that carries its reason"
        )

    def test_the_allowlist_and_the_constant_agree(self) -> None:
        """The file holds the reason for each name and the constant is what the code checks, so they
        must be equal.
        """
        assert set(llm.load_capability_classes()) == llm.FAULT_INJECTION_CAPABILITY_CLASSES

    def test_nothing_is_redirected_INTO_a_fault_injection_group(self) -> None:
        """A `CAPABILITY_CLASS_GROUPS` row pointing an ordinary class here would send a real call
        site to a group that never serves.
        """
        for declared, group in llm.CAPABILITY_CLASS_GROUPS.items():
            assert group not in llm.FAULT_INJECTION_CAPABILITY_CLASSES, (
                f"capability class {declared!r} is mapped onto fault-injection group "
                f"{group!r}; every call site asking for {declared!r} would be routed into "
                "a group that never serves"
            )

    def test_a_fault_injection_class_resolves_by_identity(self) -> None:
        """A class named after its registry group needs no mapping row, which could drift."""
        for name in sorted(llm.FAULT_INJECTION_CAPABILITY_CLASSES):
            assert llm.capability_group(name) == name


class TestTheRequestMechanism:
    def test_a_fault_injection_class_is_accepted(self) -> None:
        assert llm.parse_fault_capability_class(PROBE_CLASS) == PROBE_CLASS

    @pytest.mark.parametrize("value", ["high", "low", "med", "mid", "ultra"])
    def test_a_real_router_group_is_REFUSED(self, value: str) -> None:
        """If the flag accepted `high`, an operator could choose which model serves a graded run."""
        with pytest.raises(llm.FaultCapabilityClassRefused):
            llm.parse_fault_capability_class(value)

    @pytest.mark.parametrize("value", ["", "  ", "gpt-5", "CHAOS_PROBE", "chaos", "chaos_probe2"])
    def test_a_non_class_is_refused(self, value: str) -> None:
        with pytest.raises(llm.FaultCapabilityClassRefused):
            llm.parse_fault_capability_class(value)

    def test_a_run_with_no_override_asks_for_the_declared_class(self) -> None:
        """A run with no override, or a context without that attribute, uses the call site's own
        class.
        """

        class _Bare:
            pass

        assert llm.effective_capability_class(_Bare(), "high") == "high"

    def test_an_override_planted_outside_the_CLI_is_still_refused(self) -> None:
        """Code can set the attribute without the CLI, so the call itself validates it again."""

        class _Sneaky:
            fault_capability_class = "high"

        with pytest.raises(llm.FaultCapabilityClassRefused):
            llm.effective_capability_class(_Sneaky(), "low")

    def test_the_router_is_asked_for_the_OVERRIDE_not_the_declared_class(
        self, tmp_path, routed, monkeypatch
    ) -> None:
        """If the group came from the declared class, the manifest would claim an induced fault on a
        run that reached a real model.
        """
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Refusing())
        site = llm.CallSite(
            callsite_id="research.thesis",
            purpose="a real, serving call site",
            capability_class="high",
            max_usd_per_call=0.25,
            owner="tests.test_chaos_probe_containment",
        )
        store = LocalStore(tmp_path)

        def body(ctx: RunContext) -> None:
            llm.call(
                ctx,
                callsite_id="research.thesis",
                capability_class="high",
                messages=[{"role": "user", "content": "probe"}],
                cap=llm.SpendCap(cap_usd=5.0),
                estimate_usd=0.01,
                registry={"research.thesis": site},
                client_factory=lambda *a, **k: _Refusing(),
            )

        with pytest.raises(RuntimeError, match="provider_5xx"):
            run_job(
                "experiment.run",
                body,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                run_mode="replay",
                transient_retry=False,
                fault_capability_class=PROBE_CLASS,
            )

        assert routed == [PROBE_CLASS], (
            "the router was asked for the call site's declared class, so the override "
            "changed nothing but the manifest"
        )

    def test_the_manifest_records_the_override(self, tmp_path, routed, monkeypatch) -> None:
        """A reader must be able to tell an arranged transport failure from an observed one."""
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Refusing())
        store = LocalStore(tmp_path)

        with pytest.raises(RuntimeError, match="provider_5xx"):
            run_job(
                fault_probe.FAULT_PROBE_JOB,
                fault_probe.probe_body,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                run_mode="replay",
                transient_retry=False,
                fault_capability_class=PROBE_CLASS,
            )

        document = json.loads(
            store.get_bytes(manifest_key(fault_probe.FAULT_PROBE_JOB, FRIDAY.isoformat()))
        )
        validate(document)
        assert document["fault_capability_class"] == PROBE_CLASS
        assert document["status"] == "failed"

    def test_a_natural_run_carries_no_such_field_at_all(self, tmp_path) -> None:
        """Omitted, not null, so an ordinary run's manifest is unchanged by the field's
        existence.
        """
        store = LocalStore(tmp_path)
        ctx = run_job(
            "heartbeat",
            lambda _ctx: None,
            store=store,
            trading_day=FRIDAY,
            now=NOW,
            run_mode="replay",
        )
        document = json.loads(store.get_bytes(manifest_key("heartbeat", FRIDAY.isoformat())))
        assert "fault_capability_class" not in document
        assert ctx.fault_capability_class is None


class TestTheFlagSurface:
    def test_the_flag_is_required_where_it_is_offered(self) -> None:
        """A default would let the probe induce a fault nobody asked for."""
        with pytest.raises(SystemExit):
            build_parser().parse_args([fault_probe.FAULT_PROBE_JOB])

    def test_the_flag_refuses_a_real_router_group_at_the_parser(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(
                [fault_probe.FAULT_PROBE_JOB, "--fault-capability-class", "high"]
            )

    def test_a_job_that_cannot_reach_a_model_refuses_the_flag(self) -> None:
        """On a job such as `board`, the manifest would record an override that could never take
        effect.
        """
        assert "board" not in FAULT_CAPABILITY_CLASS_JOBS
        with pytest.raises(SystemExit):
            build_parser().parse_args(["board", "--fault-capability-class", PROBE_CLASS])

    def test_every_job_offered_the_flag_can_actually_reach_a_model(self) -> None:
        """Today that is only the probe; another job that gains an LLM call must be added here on
        purpose.
        """
        assert FAULT_CAPABILITY_CLASS_JOBS == frozenset({fault_probe.FAULT_PROBE_JOB})


class TestNoArmCanSelectIt:
    """The containment that matters most: an arm is what gets GRADED."""

    @staticmethod
    def _recipe(directory, *, callsite: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "thesis.yaml").write_text(
            "name: thesis\n"
            "slot: u\n"
            "ranker: momentum_sleeve\n"
            "registered_at: '2026-06-01'\n"
            "params:\n"
            "  top_n: 8\n"
            f"  llm_callsite: {callsite}\n",
            encoding="utf-8",
        )

    def test_an_arm_naming_the_fault_injection_call_site_is_refused_at_load(self, tmp_path) -> None:
        """An arm id is a hash of its spec and cannot be retracted once registered, so the recipe
        must be refused at parse time.
        """
        self._recipe(tmp_path / "arms" / "u", callsite=fault_probe.FAULT_PROBE_CALLSITE_ID)
        with pytest.raises(ValueError, match="FAULT-INJECTION target"):
            load_arm_specs("u", strategy_dir=tmp_path)

    def test_an_arm_naming_an_ordinary_call_site_still_loads(self, tmp_path, monkeypatch) -> None:
        """The guard must not refuse every LLM arm."""
        registry = dict(llm.LLM_CALLSITE_REGISTRY)
        registry["research.thesis"] = llm.CallSite(
            callsite_id="research.thesis",
            purpose="a real, serving call site",
            capability_class="high",
            max_usd_per_call=0.25,
            owner="tests.test_chaos_probe_containment",
        )
        monkeypatch.setattr(llm, "LLM_CALLSITE_REGISTRY", registry)
        self._recipe(tmp_path / "arms" / "u", callsite="research.thesis")
        (spec,) = load_arm_specs("u", strategy_dir=tmp_path)
        assert spec.spec["params"]["llm_callsite"] == "research.thesis"

    def test_no_registered_call_site_but_the_probe_declares_one(self) -> None:
        """A serving call site declaring the class would give an ordinary-looking arm a route into
        it.
        """
        faulty = {
            callsite_id
            for callsite_id, row in llm.LLM_CALLSITE_REGISTRY.items()
            if row.capability_class in llm.FAULT_INJECTION_CAPABILITY_CLASSES
        }
        assert faulty == {fault_probe.FAULT_PROBE_CALLSITE_ID}


class TestTheProbeJob:
    def test_it_fails_with_the_transport_cause_full_telemetry_and_one_page(
        self, tmp_path, routed, transport, monkeypatch
    ) -> None:
        """Against the real runner and alerter: a `failed` manifest naming the transport failure,
        all five signal classes, and exactly one page.
        """
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Refusing())
        store = LocalStore(tmp_path)

        with pytest.raises(RuntimeError, match="provider_5xx"):
            run_job(
                fault_probe.FAULT_PROBE_JOB,
                fault_probe.probe_body,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                run_mode="replay",
                transient_retry=False,
                fault_capability_class=PROBE_CLASS,
            )

        document = json.loads(
            store.get_bytes(manifest_key(fault_probe.FAULT_PROBE_JOB, FRIDAY.isoformat()))
        )
        validate(document)
        assert document["status"] == "failed"
        assert "provider_5xx" in document["reason"]
        assert document["llm_calls"] == [], (
            "the call raised before it could be recorded — nothing was billed for a call "
            "that never completed"
        )
        assert document["cost_usd"] == 0.0
        assert document["resource"]["instance_type"]
        assert isinstance(document["metrics"], list)

        sweep(store, now=AFTER_EVERY_DEADLINE, transport=transport, sweep_run_id="0" * 26)
        failures = sum(
            # The synthetic source, not `crucible-v2/failure`: a probe's page must be
            # distinguishable from a real outage.
            1
            for call in transport.calls
            if call.kwargs.get("source") == "crucible-v2/synthetic/failure"
        )
        assert failures == 1

    def test_a_probe_that_IS_SERVED_fails_rather_than_reporting_ok(
        self, tmp_path, routed, monkeypatch
    ) -> None:
        """If the group ever serves, no fault was induced, so the probe must fail and not record
        `ok`.
        """
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Serving())
        store = LocalStore(tmp_path)

        with pytest.raises(fault_probe.FaultProbeServedError):
            run_job(
                fault_probe.FAULT_PROBE_JOB,
                fault_probe.probe_body,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                run_mode="replay",
                transient_retry=False,
                fault_capability_class=PROBE_CLASS,
                # A served call is recorded, so the ceiling and cap really run; the served probe
                # must be reported even if it also breaches the cap.
            )

        document = json.loads(
            store.get_bytes(manifest_key(fault_probe.FAULT_PROBE_JOB, FRIDAY.isoformat()))
        )
        assert document["status"] == "failed"
        assert "never to serve" in document["reason"]

    def test_the_body_refuses_a_context_that_never_requested_a_class(self, tmp_path) -> None:
        """A context with no request did not come from the CLI; a default would induce an
        unrequested fault.
        """
        store = LocalStore(tmp_path)
        with pytest.raises(ValueError, match="no fault-injection capability class"):
            run_job(
                fault_probe.FAULT_PROBE_JOB,
                fault_probe.probe_body,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                run_mode="replay",
                transient_retry=False,
            )

    def test_a_dry_run_probe_still_fails_and_writes_no_manifest(
        self, tmp_path, routed, monkeypatch
    ) -> None:
        """The probe reaches a provider on every run, so `--dry-run` shows the transport failure
        too. `tests/test_cli_and_alerts.py` excludes this job for that reason.
        """
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _Refusing())
        store = LocalStore(tmp_path)

        with pytest.raises(RuntimeError, match="provider_5xx"):
            run_job(
                fault_probe.FAULT_PROBE_JOB,
                fault_probe.probe_body,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                run_mode="replay",
                transient_retry=False,
                dry_run=True,
                fault_capability_class=PROBE_CLASS,
            )

        assert sorted(store.list_keys()) == []
