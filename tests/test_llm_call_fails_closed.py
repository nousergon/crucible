"""`crucible.llm.call` fails when a krepis precondition is unmet, and never completes unrecorded.

These tests use the real `krepis.llm.LLMClient`, because a stub would hide its checks:

* DLP: with no gitleaks config the scan refuses. The config path is resolved at import, so the
  tests patch the module globals, which also makes a laptop with a config behave like CI.
* Cost sink: exactly one of the two variables set raises. With neither set krepis returns no
  sink, which is legitimate.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.llm import CallSite, SpendCap, call
from crucible.manifest import manifest_key
from crucible.runner import run_job
from crucible.store import LocalStore

DAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 29, 12, 0, tzinfo=dt.UTC)

SITE = CallSite(
    callsite_id="tests.fail_closed_probe",
    purpose="prove the door fails closed with no DLP config and no cost sink",
    capability_class="high",
    max_usd_per_call=1.0,
    owner="tests.test_llm_call_fails_closed",
)


def _never_reached(*_a, **_k):
    pytest.fail(
        "a transport client was constructed — the precondition check should have "
        "raised before any client method was reached"
    )


def _body():
    def body(ctx):
        call(
            ctx,
            callsite_id=SITE.callsite_id,
            capability_class="high",
            messages=[{"role": "user", "content": "probe"}],
            cap=SpendCap(cap_usd=5.0),
            estimate_usd=0.01,
            client_factory=_never_reached,
            registry={SITE.callsite_id: SITE},
        )

    return body


class TestNoGitleaksConfigAndNoCostSinkVariables:
    """Neither the DLP config nor the cost sink is set up, as on a fresh spot box."""

    def test_the_call_raises_rather_than_completing(self, tmp_path, monkeypatch) -> None:
        import krepis.session_dlp as session_dlp
        from krepis.llm import LLMError
        from krepis.llm_config import ModelSpec

        # With neither variable set krepis returns no sink without raising, so the missing gitleaks
        # config is what must fail this call.
        monkeypatch.delenv("KREPIS_COST_SINK_BUCKET", raising=False)
        monkeypatch.delenv("KREPIS_COST_SINK_PREFIX", raising=False)
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")

        missing_dir = str(tmp_path / "no-such-gitleaks-config")
        monkeypatch.setattr(session_dlp, "GITLEAKS_DIR", missing_dir)
        monkeypatch.setattr(session_dlp, "GITLEAKS_CONFIG", f"{missing_dir}/gitleaks-egress.toml")

        spec = ModelSpec(provider="openai", model="test-dlp-probe")
        monkeypatch.setattr(
            "krepis.router.resolve_group_spec", lambda *a, **k: (spec, {"degraded": False})
        )

        store = LocalStore(tmp_path)
        with pytest.raises(LLMError, match="DLP scan"):
            run_job("report", _body(), store=store, trading_day=DAY, now=NOW, transient_retry=False)

        manifest = json.loads(store.get_bytes(manifest_key("report", DAY.isoformat())).decode())
        assert manifest["status"] == "failed"
        assert "DLP scan" in manifest["reason"]
        assert manifest["llm_calls"] == [], "a call that never completed billed nothing"
        assert manifest["cost_usd"] == 0.0


class TestHalfConfiguredCostSinkAlsoFailsClosed:
    """One cost-sink variable without the other raises `CostSinkConfigError`.

    DLP is turned off here so that only the cost sink can fail.
    """

    def test_exactly_one_cost_sink_variable_set_raises(self, tmp_path, monkeypatch) -> None:
        from krepis.cost_sink import CostSinkConfigError, reset_default_sink_for_tests
        from krepis.llm_config import ModelSpec

        monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
        monkeypatch.setenv("KREPIS_COST_SINK_BUCKET", "some-bucket")
        monkeypatch.delenv("KREPIS_COST_SINK_PREFIX", raising=False)
        monkeypatch.setenv("KREPIS_EXEC_CONTEXT", "ci")
        reset_default_sink_for_tests()

        spec = ModelSpec(provider="openai", model="test-cost-sink-probe")
        monkeypatch.setattr(
            "krepis.router.resolve_group_spec", lambda *a, **k: (spec, {"degraded": False})
        )

        store = LocalStore(tmp_path)
        try:
            with pytest.raises(CostSinkConfigError, match="KREPIS_COST_SINK_PREFIX"):
                run_job(
                    "report",
                    _body(),
                    store=store,
                    trading_day=DAY,
                    now=NOW,
                    transient_retry=False,
                )
        finally:
            reset_default_sink_for_tests()
