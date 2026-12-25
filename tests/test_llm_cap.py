"""The weekly LLM spend cap: a run that would exceed it fails instead of overspending. The tests
check what did not happen (no provider built, no cost recorded) and go through `call()`, the only
way to reach a model.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.config import DEFAULT_LLM_CAP_USD, settings
from crucible.llm import (
    PACE_OVERRUN_MARGIN,
    PACING_PERIOD,
    CallSite,
    LlmCallCeilingExceeded,
    LlmSpendCapExceeded,
    LlmSpendOverrun,
    SpendCap,
    call,
    cap_metric,
    spend_pace,
    week_to_date_llm_spend,
)
from crucible.manifest import manifest_key
from crucible.runner import run_job
from crucible.store import LocalStore

DAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 29, 12, 0, tzinfo=dt.UTC)

SITE = CallSite(
    callsite_id="test.cap_probe",
    purpose="exercise the cap without a provider",
    capability_class="high",
    max_usd_per_call=10.0,
    owner="tests.test_llm_cap",
)


class TestDeclaration:
    def test_the_cap_is_declared_in_config_with_its_provenance(self) -> None:
        resolved = settings()
        assert resolved.llm_cap_usd == DEFAULT_LLM_CAP_USD
        assert resolved.origins["llm_cap_usd"] == "default"
        assert resolved.to_dict()["llm_cap_usd"] == DEFAULT_LLM_CAP_USD

    def test_an_operator_can_move_it_and_the_origin_says_so(self, monkeypatch) -> None:
        monkeypatch.setenv("CRUCIBLE_LLM_CAP_USD", "1.25")
        resolved = settings()
        assert resolved.llm_cap_usd == 1.25
        assert resolved.origins["llm_cap_usd"] == "environ:CRUCIBLE_LLM_CAP_USD"

    def test_the_untouched_default_is_machine_checkably_unmeasured(self) -> None:
        """The default cap is declared, not measured, and a manifest or report can read that from a
        field.
        """
        from crucible.llm import DEFAULT_LLM_CAP_USD_MEASURED

        assert DEFAULT_LLM_CAP_USD_MEASURED is False, (
            "no phase-5 LLM arm has run a full cycle yet — flipping this without one "
            "would be exactly the unmeasured-number-presented-as-measured defect this "
            "flag exists to make impossible"
        )
        resolved = settings()
        assert resolved.llm_cap_usd_measured is False
        assert resolved.to_dict()["llm_cap_usd_measured"] is False

    def test_an_operator_override_does_not_read_as_measured(self, monkeypatch) -> None:
        """An operator's number is not a measurement: the flag tracks only
        `DEFAULT_LLM_CAP_USD_MEASURED`, and the override is recorded in `origins["llm_cap_usd"]`.
        """
        monkeypatch.setenv("CRUCIBLE_LLM_CAP_USD", "1.25")
        resolved = settings()
        assert resolved.llm_cap_usd_measured is False
        assert resolved.origins["llm_cap_usd"] == "environ:CRUCIBLE_LLM_CAP_USD"

    def test_declaring_the_identical_default_through_the_env_var_stays_unmeasured(
        self, monkeypatch
    ) -> None:
        """Setting the same number through `CRUCIBLE_LLM_CAP_USD` is still not a measurement."""
        from crucible.llm import DEFAULT_LLM_CAP_USD

        monkeypatch.setenv("CRUCIBLE_LLM_CAP_USD", f"{DEFAULT_LLM_CAP_USD:.2f}")
        resolved = settings()
        assert resolved.llm_cap_usd == DEFAULT_LLM_CAP_USD
        assert resolved.llm_cap_usd_measured is False

    @pytest.mark.parametrize("bad", ["", "0", "-3", "five dollars"])
    def test_a_malformed_cap_raises_rather_than_falling_back(self, monkeypatch, bad) -> None:
        """A ceiling silently replaced by the default is a ceiling nobody is
        running under, and the environment variable is where the typo lands."""
        monkeypatch.setenv("CRUCIBLE_LLM_CAP_USD", bad)
        if bad == "":
            assert settings().llm_cap_usd == DEFAULT_LLM_CAP_USD
            return
        with pytest.raises(ValueError, match="cap"):
            settings()


class TestEnforcement:
    def test_a_call_that_would_cross_the_cap_is_refused_by_name(self) -> None:
        cap = SpendCap(cap_usd=1.0, spent_usd=0.9)
        with pytest.raises(LlmSpendCapExceeded) as excinfo:
            cap.reserve(0.5, callsite_id="test.cap_probe")
        message = str(excinfo.value)
        assert "test.cap_probe" in message
        assert "$1.00" in message and "0.9000" in message
        assert cap.spent_usd == 0.9, "a refused call books nothing"

    def test_a_call_within_the_cap_is_admitted(self) -> None:
        cap = SpendCap(cap_usd=1.0, spent_usd=0.4)
        reserved = cap.reserve(0.5, callsite_id="test.cap_probe")
        assert reserved == 0.5
        cap.record(0.45, reserved_usd=reserved, callsite_id="test.cap_probe")
        assert cap.headroom_usd() == pytest.approx(0.15)

    def test_record_refuses_to_book_an_overrun_in_silence(self) -> None:
        """The cost is booked, because the money is gone, and then it raises."""
        cap = SpendCap(cap_usd=5.0, spent_usd=0.0)
        reserved = cap.reserve(0.01, callsite_id="test.cap_probe")
        with pytest.raises(LlmSpendOverrun, match="0.0100"):
            cap.record(4.90, reserved_usd=reserved, callsite_id="test.cap_probe")
        assert cap.spent_usd == pytest.approx(4.90), (
            "the ledger tells the truth about what was spent even when the run fails"
        )

    def test_record_raises_when_the_booked_total_crosses_the_cap(self) -> None:
        cap = SpendCap(cap_usd=1.0, spent_usd=0.95)
        with pytest.raises(LlmSpendOverrun, match=r"\$1\.00"):
            cap.record(0.10, reserved_usd=0.50, callsite_id="test.cap_probe")
        assert cap.spent_usd == pytest.approx(1.05)

    def test_the_run_fails_and_the_provider_is_never_reached(self, tmp_path) -> None:
        """The run is `failed` with the cap in its reason, no cost and no llm_calls row; the client
        factory raises if the refusal comes too late.
        """
        store = LocalStore(tmp_path)
        reached: list[str] = []

        def never(*args, **kwargs):
            reached.append("provider")
            raise AssertionError("the provider was constructed after the cap refused the call")

        def body(ctx):
            cap = SpendCap(cap_usd=0.10, spent_usd=0.09)
            call(
                ctx,
                callsite_id="test.cap_probe",
                capability_class="high",
                messages=[{"role": "user", "content": "hello"}],
                cap=cap,
                estimate_usd=0.50,
                client_factory=never,
                registry={SITE.callsite_id: SITE},
            )

        with pytest.raises(LlmSpendCapExceeded):
            run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)

        manifest = json.loads(store.get_bytes(manifest_key("report", DAY.isoformat())).decode())
        assert manifest["status"] == "failed"
        assert "cap" in manifest["reason"] and "0.10" in manifest["reason"]
        assert manifest["cost_usd"] == 0.0
        assert manifest["llm_calls"] == []
        assert reached == []

    def test_a_call_site_absent_from_the_registry_cannot_spend(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def body(ctx):
            call(
                ctx,
                callsite_id="not.registered",
                capability_class="high",
                messages=[],
                cap=SpendCap(cap_usd=100.0),
                estimate_usd=0.0,
            )

        with pytest.raises(KeyError, match="not.registered"):
            run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)

    @pytest.mark.parametrize(
        "asked",
        [
            "claude-opus-4",
            "gpt-5",
            # Model ids a list of forbidden name fragments would let through.
            "grok-4",
            "qwen3-max",
            "command-r-plus",
            "nova-pro",
            "kimi-k2",
            # Not model ids at all: a base URL and a provider name.
            "https://api.example.com/v1",
            "openrouter",
        ],
    )
    def test_only_a_declared_capability_class_is_askable(self, tmp_path, asked) -> None:
        """Principle 8, by ALLOWLIST: a call site names a class the router
        declares; everything else is refused."""
        store = LocalStore(tmp_path)

        def body(ctx):
            call(
                ctx,
                callsite_id="test.cap_probe",
                capability_class=asked,
                messages=[],
                cap=SpendCap(cap_usd=100.0),
                estimate_usd=0.0,
                registry={SITE.callsite_id: SITE},
            )

        with pytest.raises(ValueError, match="not a router capability class"):
            run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)

    def test_the_allowlist_reads_the_router_rather_than_restating_it(self) -> None:
        """Groups come from `krepis.router.registry_groups()`, since a copy would drift; the
        callsite file declares only the extra classes.
        """
        from krepis.router import registry_groups

        from crucible.llm import _capability_classes, load_capability_classes

        allowed = _capability_classes()
        assert frozenset(registry_groups()) <= allowed
        assert frozenset(load_capability_classes()) <= allowed
        assert allowed == (frozenset(registry_groups()) | frozenset(load_capability_classes())), (
            "nothing is askable that neither the registry nor the callsite registry declares"
        )

    def test_ultra_is_askable_and_mid_is_not(self) -> None:
        """`ultra` is a registry group and `mid` is only a tier name; an allowlist built from
        `TIER_GROUPS` gets both wrong.
        """
        from crucible.llm import _capability_classes

        allowed = _capability_classes()
        assert "ultra" in allowed
        assert "mid" not in allowed

    def test_mid_is_refused_at_the_call_boundary(self, tmp_path) -> None:
        """`mid` must be refused here, not admitted and left to fail at the router."""
        store = LocalStore(tmp_path)

        def body(ctx):
            call(
                ctx,
                callsite_id="test.cap_probe",
                capability_class="mid",
                messages=[],
                cap=SpendCap(cap_usd=100.0),
                estimate_usd=0.0,
                registry={SITE.callsite_id: SITE},
            )

        with pytest.raises(ValueError, match="not a router capability class"):
            run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)

    def test_an_unresolvable_registry_degrades_rather_than_crashing_import(
        self, monkeypatch, tmp_path
    ) -> None:
        """The allowlist is read at import, and CI has no registry. It must fall back to the classes
        in `llm_callsites.yaml` and refuse a registry group only when one is asked for.
        """
        import crucible.llm as llm
        from crucible.llm import load_capability_classes

        monkeypatch.delenv("LLM_MODEL_REGISTRY_PATH", raising=False)
        monkeypatch.chdir(tmp_path)  # no private-docs/ walk-up to find
        llm._capability_classes.cache_clear()
        try:
            allowed = llm._capability_classes()
            assert allowed == frozenset(load_capability_classes())
            assert "low" not in allowed
            assert "ultra" not in allowed
        finally:
            llm._capability_classes.cache_clear()

    def test_a_registry_row_naming_an_undeclared_class_is_refused_at_load(self, tmp_path) -> None:
        """Otherwise a row with `capability_class: gpt-5` would pass review and fail only when
        called.
        """
        import crucible.llm as llm

        registry = tmp_path / "llm_callsites.yaml"
        registry.write_text(
            "schema_version: llm_callsite_registry.v1\n"
            "capability_classes: []\n"
            "callsites:\n"
            "  bad.site:\n"
            "    purpose: p\n"
            "    capability_class: gpt-5\n"
            "    max_usd_per_call: 0.01\n"
            "    owner: t\n"
            "    trace_capture: 'off'\n"
            "    trace_capture_reason: t\n",
            encoding="utf-8",
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(llm, "CALLSITE_REGISTRY_PATH", registry)
            llm.load_registry.cache_clear()
            llm.load_capability_classes.cache_clear()
            llm._capability_classes.cache_clear()
            try:
                with pytest.raises(ValueError, match="not a router capability class"):
                    llm.load_registry()
            finally:
                llm.load_registry.cache_clear()
                llm.load_capability_classes.cache_clear()
                llm._capability_classes.cache_clear()

    def test_an_estimate_above_the_site_ceiling_is_REFUSED_not_shrunk(self, tmp_path) -> None:
        """Shrinking the reservation to the ceiling would admit a $100 estimate against $0.05 of
        headroom.
        """
        store = LocalStore(tmp_path)
        cheap = CallSite(
            callsite_id="test.cap_probe",
            purpose="a site whose own ceiling is tighter than the ask",
            capability_class="high",
            max_usd_per_call=0.01,
            owner="tests.test_llm_cap",
        )
        cap = SpendCap(cap_usd=5.00, spent_usd=4.95)
        reached: list[str] = []

        def never(*args, **kwargs):
            reached.append("provider")
            raise AssertionError("the provider was constructed after the ceiling refused")

        def body(ctx):
            call(
                ctx,
                callsite_id="test.cap_probe",
                capability_class="high",
                messages=[{"role": "user", "content": "hello"}],
                cap=cap,
                estimate_usd=100.0,
                client_factory=never,
                registry={cheap.callsite_id: cheap},
            )

        with pytest.raises(LlmCallCeilingExceeded) as excinfo:
            run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)
        assert "0.0100" in str(excinfo.value) and "REFUSED" in str(excinfo.value)
        assert reached == [], "a refused call never reaches a provider"
        assert cap.spent_usd == pytest.approx(4.95), "a refused call books nothing"
        manifest = json.loads(store.get_bytes(manifest_key("report", DAY.isoformat())).decode())
        assert manifest["status"] == "failed"
        assert manifest["cost_usd"] == 0.0
        assert manifest["llm_calls"] == []

    def test_admission_is_on_the_site_ceiling_not_on_the_estimate(self) -> None:
        """The ceiling is the largest bill a call may produce; admitting on the estimate would cross
        the cap whenever an estimate is low.
        """
        site = CallSite("x", "p", "high", max_usd_per_call=0.40, owner="t")
        cap = SpendCap(cap_usd=1.0, spent_usd=0.80)
        with pytest.raises(LlmSpendCapExceeded):
            cap.reserve(site.max_usd_per_call, callsite_id="x")
        assert cap.reserve(0.05, callsite_id="x") == 0.05, (
            "a site whose ceiling fits is still admitted"
        )

    def test_a_bill_above_the_admitted_ceiling_fails_the_run_and_is_recorded(
        self, tmp_path, monkeypatch
    ) -> None:
        """The money is already spent, so the call is recorded in the manifest and the run fails."""
        store = LocalStore(tmp_path)
        site = CallSite("test.cap_probe", "p", "high", max_usd_per_call=0.10, owner="t")
        cap = SpendCap(cap_usd=5.00)

        class _Usage:
            input_tokens = 1000
            output_tokens = 1000
            cache_read_tokens = 0
            cache_create_tokens = 0
            provider_cost_usd = 4.90

        class _Result:
            model = "router:high:primary"
            usage = _Usage()
            # Fields of `krepis.llm.LLMResult` with its own defaults. The adapter reads them as
            # attributes, so a stub without them raises.
            fallback_used = False
            served_deployment = "router:high:primary"

        class _Client:
            def complete(self, **_kw):
                return _Result()

        def factory(*args, **kwargs):
            return _Client()

        # The router is stubbed at the adapter's own imports: this tests the cap, not registry
        # access.
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        monkeypatch.setattr("krepis.router.resolve_group_spec", lambda *a, **k: (object(), {}))
        monkeypatch.setattr("krepis.router.route_is_degraded", lambda _route: False)
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: factory())

        def body(ctx):
            call(
                ctx,
                callsite_id="test.cap_probe",
                capability_class="high",
                messages=[{"role": "user", "content": "hello"}],
                cap=cap,
                estimate_usd=0.05,
                client_factory=factory,
                registry={site.callsite_id: site},
            )

        with pytest.raises(LlmSpendOverrun, match="4.9000"):
            run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)
        assert cap.spent_usd == pytest.approx(4.90)
        manifest = json.loads(store.get_bytes(manifest_key("report", DAY.isoformat())).decode())
        assert manifest["status"] == "failed"
        assert manifest["cost_usd"] == pytest.approx(4.90), (
            "the overrun is in the durable record, not only in the provider's invoice"
        )
        assert [c["usd"] for c in manifest["llm_calls"]] == [pytest.approx(4.90)]


class TestWindow:
    def test_spend_is_summed_from_the_weeks_manifests_not_this_process(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def body(ctx):
            ctx.record_llm_call(
                {
                    "callsite_id": "test.cap_probe",
                    "model_requested": "high",
                    "model_served": "router:high:primary",
                    "route_degraded": False,
                    "fallback_used": False,
                    "served_deployment": "high-1",
                    "tokens_in": 10,
                    "tokens_out": 5,
                    "cache_read": 0,
                    "cache_write": 0,
                    "usd": 0.75,
                }
            )

        run_job("report", body, store=store, trading_day=DAY, now=NOW)
        run_job("drift", body, store=store, trading_day=dt.date(2026, 8, 27), now=NOW)
        run_job("drift", body, store=store, trading_day=dt.date(2026, 6, 1), now=NOW)

        total = week_to_date_llm_spend(store, window_start=dt.date(2026, 8, 24), trading_day=DAY)
        assert total == pytest.approx(1.5), "the June run is outside the window"

    def test_pacing_uses_the_weekly_window_and_catches_a_front_loaded_burst(self) -> None:
        anchor = dt.datetime(2026, 8, 24, tzinfo=dt.UTC)
        assert PACING_PERIOD == dt.timedelta(days=7)
        tuesday = anchor + dt.timedelta(days=2)
        ahead = spend_pace(4.0, cap_usd=5.0, now=tuesday, anchor=anchor)
        assert ahead.exceeded and ahead.overrun > 0
        under = spend_pace(0.5, cap_usd=5.0, now=tuesday, anchor=anchor)
        assert not under.exceeded

    def test_a_zero_cap_is_refused_rather_than_dividing(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            spend_pace(0.0, cap_usd=0.0, now=NOW, anchor=NOW)

    def test_the_cap_metric_breaches_loudly(self) -> None:
        over = cap_metric(SpendCap(cap_usd=1.0, spent_usd=1.4), now=NOW, source_path="runs/")
        assert over["status"] == "BREACH"
        assert over["unit"] == "usd" and over["baseline"] == 1.0
        ok = cap_metric(SpendCap(cap_usd=1.0), now=NOW, source_path="runs/")
        assert ok["status"] == "OK" and ok["value"] == 0.0

    def test_the_cap_metric_publishes_whether_the_cap_was_measured(self) -> None:
        """The run's `llm_spend_usd` metric carries the flag, so it reaches an artifact."""
        declared = cap_metric(SpendCap(cap_usd=5.0), now=NOW, source_path="runs/")
        assert declared["cap_usd_measured"] is False
        assert "declared, not measured" in declared["status_reason"]

        measured = cap_metric(
            SpendCap(cap_usd=5.0, cap_usd_measured=True), now=NOW, source_path="runs/"
        )
        assert measured["cap_usd_measured"] is True
        assert "declared, not measured" not in measured["status_reason"]


class TestPaceAtCallTime:
    """`call` checks spend pace while it can still change the outcome, not after the week is
    billed.
    """

    #: A small per-call ceiling keeps the worst-case spend in each test easy to compute by hand.
    _PACE_SITE = CallSite(
        callsite_id="test.pace_probe",
        purpose="exercise the call-time pace reading without a provider",
        capability_class="high",
        max_usd_per_call=0.01,
        owner="tests.test_llm_cap",
    )
    _ANCHOR = dt.datetime(2026, 8, 24, tzinfo=dt.UTC)  # a Monday, the window start

    @staticmethod
    def _free_client_factory(*_args, **_kwargs):
        """A stub `LLMClient` that bills $0.00 — isolates the pace reading
        from cap enforcement, which `TestEnforcement` already covers."""

        class _Usage:
            input_tokens = 10
            output_tokens = 5
            cache_read_tokens = 0
            cache_create_tokens = 0
            provider_cost_usd = 0.0

        class _Result:
            model = "router:high:primary"
            usage = _Usage()
            fallback_used = False
            served_deployment = "router:high:primary"

        class _Client:
            def complete(self, **_kw):
                return _Result()

        return _Client()

    def _call_once(self, *, cap: SpendCap, now: dt.datetime, tmp_path, monkeypatch) -> list[dict]:
        store = LocalStore(tmp_path)
        # The router is stubbed at the adapter's own imports: this tests the pace reading only.
        monkeypatch.setattr("krepis.router.resolve_group_spec", lambda *a, **k: (object(), {}))
        monkeypatch.setattr("krepis.router.route_is_degraded", lambda _route: False)
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: self._free_client_factory())

        def body(ctx):
            call(
                ctx,
                callsite_id=self._PACE_SITE.callsite_id,
                capability_class="high",
                messages=[{"role": "user", "content": "hello"}],
                cap=cap,
                estimate_usd=0.0,
                client_factory=self._free_client_factory,
                registry={self._PACE_SITE.callsite_id: self._PACE_SITE},
                now=now,
            )

        run_job("report", body, store=store, trading_day=DAY, now=NOW, transient_retry=False)
        manifest = json.loads(store.get_bytes(manifest_key("report", DAY.isoformat())).decode())
        return manifest["metrics"]

    def test_a_front_loaded_burst_is_flagged_early_in_the_window(
        self, tmp_path, monkeypatch
    ) -> None:
        # Worst case 3.49 + 0.01 = 3.50 of $5.00, so used_frac=0.70. One day into 7 gives
        # elapsed_frac~=0.143 and overrun~=0.557, well past PACE_OVERRUN_MARGIN.
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        cap = SpendCap(cap_usd=5.0, spent_usd=3.49, anchor=self._ANCHOR)
        metrics = self._call_once(
            cap=cap,
            now=self._ANCHOR + dt.timedelta(days=1),
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
        )
        pace_rows = [m for m in metrics if m["name"] == "llm_spend_pace_overrun_ratio"]
        assert len(pace_rows) == 1, "an ahead-of-pace reading writes a durable artifact"
        row = pace_rows[0]
        assert row["status"] == "WATCH"
        assert row["value"] > PACE_OVERRUN_MARGIN
        assert row["source_path"] == f"runs/report/{DAY.isoformat()}/run.json"

    def test_the_identical_spend_late_in_the_window_is_not_flagged(
        self, tmp_path, monkeypatch
    ) -> None:
        # The same used_frac=0.70, but 6.5 of 7 days have elapsed (~0.929), so the run is behind
        # pace.
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        cap = SpendCap(cap_usd=5.0, spent_usd=3.49, anchor=self._ANCHOR)
        metrics = self._call_once(
            cap=cap,
            now=self._ANCHOR + dt.timedelta(days=6, hours=12),
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
        )
        pace_rows = [m for m in metrics if m["name"] == "llm_spend_pace_overrun_ratio"]
        assert pace_rows == [], "the same spend late in the window is not ahead of pace"

    def test_a_trivial_spend_seconds_into_the_window_is_not_flagged(
        self, tmp_path, monkeypatch
    ) -> None:
        """Any spend a minute into the week is ahead of a linear pace, so `call` writes the artifact
        only when `pace.overrun` passes `PACE_OVERRUN_MARGIN`.
        """
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        cap = SpendCap(cap_usd=5.0, spent_usd=0.0, anchor=self._ANCHOR)
        now = self._ANCHOR + dt.timedelta(minutes=1)
        raw = spend_pace(0.01, cap_usd=5.0, now=now, anchor=self._ANCHOR)
        assert raw.exceeded and 0 < raw.overrun < PACE_OVERRUN_MARGIN, (
            "the naive reading is technically ahead of pace, and not materially so — "
            "exactly the case this test guards"
        )
        metrics = self._call_once(cap=cap, now=now, tmp_path=tmp_path, monkeypatch=monkeypatch)
        pace_rows = [m for m in metrics if m["name"] == "llm_spend_pace_overrun_ratio"]
        assert pace_rows == [], "a trivial early reading does not clear the materiality margin"

    def test_a_cap_with_no_anchor_gets_no_pace_reading(self, tmp_path, monkeypatch) -> None:
        """With no anchor there is no window to pace against, so no artifact is written; the cap
        still applies.
        """
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        cap = SpendCap(cap_usd=5.0, spent_usd=3.49)
        metrics = self._call_once(
            cap=cap,
            now=self._ANCHOR + dt.timedelta(days=1),
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
        )
        assert [m for m in metrics if m["name"] == "llm_spend_pace_overrun_ratio"] == []
