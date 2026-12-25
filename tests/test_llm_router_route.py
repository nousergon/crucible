"""`crucible.llm.call` reaches the model router and never the pre-router SSM lookup.

The behavioural tests patch the pre-router surface to raise. The source-level test also reads
the adapter's imports, because a stub cannot see a call path that reads both.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import pathlib

import pytest

from crucible.llm import (
    EXEC_CONTEXT_ENV,
    CallSite,
    CapabilityClassNotRouted,
    SpendCap,
    call,
    capability_group,
    load_registry,
)
from crucible.manifest import manifest_key
from crucible.runner import run_job
from crucible.store import LocalStore

ADAPTER = pathlib.Path(__file__).resolve().parents[1] / "crucible" / "llm.py"

DAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 29, 12, 0, tzinfo=dt.UTC)

SITE = CallSite(
    callsite_id="tests.router_route",
    purpose="prove the door resolves a group through the router",
    capability_class="high",
    max_usd_per_call=1.0,
    owner="tests.test_llm_router_route",
)


class _Usage:
    input_tokens = 100
    output_tokens = 20
    cache_read_tokens = 0
    cache_create_tokens = 0
    provider_cost_usd = 0.02


class _Result:
    """Stands in for `krepis.llm.LLMResult`, with the real class's defaults for the call-time
    fields.
    """

    model = "some-vendor-model-the-router-picked"
    usage = _Usage()
    fallback_used = False
    served_deployment: str | None = None

    def __init__(self, *, fallback_used: bool = False, served_deployment: str | None = None):
        self.fallback_used = fallback_used
        self.served_deployment = served_deployment


class _Client:
    def __init__(self, *, fallback_used: bool = False, served_deployment: str | None = None):
        self._result = _Result(fallback_used=fallback_used, served_deployment=served_deployment)

    def complete(self, **_kw):
        return self._result


def _asked(
    monkeypatch,
    *,
    degraded: bool = False,
    fallback_used: bool = False,
    served_deployment: str | None = None,
) -> dict:
    """Stub the router edge and return the dict it records the ask into.

    It returns the same `(spec, route)` pair `resolve_group_spec` returns.
    """
    recorded: dict = {}

    def _resolve(group, **kwargs):
        recorded["group"] = group
        recorded.update(kwargs)
        return object(), {"registry_id": "stub", "degraded": degraded}

    monkeypatch.setenv(EXEC_CONTEXT_ENV, "ci")
    monkeypatch.setattr("krepis.router.resolve_group_spec", _resolve)
    monkeypatch.setattr("krepis.router.route_is_degraded", lambda route: route["degraded"])
    monkeypatch.setattr(
        "krepis.llm.LLMClient",
        lambda *a, **k: _Client(fallback_used=fallback_used, served_deployment=served_deployment),
    )
    return recorded


def _body(capability_class: str = "high"):
    def body(ctx) -> None:
        call(
            ctx,
            callsite_id=SITE.callsite_id,
            capability_class=capability_class,
            messages=[{"role": "user", "content": "probe"}],
            cap=SpendCap(cap_usd=5.0),
            estimate_usd=0.01,
            registry={SITE.callsite_id: SITE},
        )

    return body


def _manifest(store: LocalStore, job: str = "report") -> dict:
    return json.loads(store.get_bytes(manifest_key(job, DAY.isoformat())).decode())


class TestTheDoorReachesTheRouter:
    def test_it_asks_the_router_for_a_GROUP_from_a_declared_context(
        self, tmp_path, monkeypatch
    ) -> None:
        """The capability class is a routing decision, not part of a parameter name."""
        recorded = _asked(monkeypatch)
        run_job("report", _body(), store=LocalStore(tmp_path), trading_day=DAY, now=NOW)

        assert recorded["group"] == "high", (
            "the class the call site declared must reach the router as the group it "
            "addresses; the pre-I9969 shape discarded it after validating it"
        )
        assert recorded["exec_context"] == "ci", (
            "R29: where the caller runs is DECLARED, and it is declared per call"
        )
        assert recorded["wire"] == "openai", (
            "this door builds an LLMClient on the openai transport; asking for the "
            "anthropic wire would let a fallback hand it a URL it cannot speak"
        )

    def test_the_pre_router_flip_surface_is_never_reached(self, tmp_path, monkeypatch) -> None:
        """`resolve_model_spec` is patched to raise, so a call to it fails here."""

        def _refuse(**_kw):
            raise AssertionError(
                "crucible.llm reached krepis.llm_config.resolve_model_spec — the "
                "pre-router flip surface I9969 removed"
            )

        _asked(monkeypatch)
        monkeypatch.setattr("krepis.llm_config.resolve_model_spec", _refuse)
        run_job("report", _body(), store=LocalStore(tmp_path), trading_day=DAY, now=NOW)

    def test_the_ADAPTER_SOURCE_cannot_carry_the_resolve_model_spec_shape(self) -> None:
        """`crucible/llm.py` never imports `krepis.llm_config`.

        The package-wide import guard exempts this module, so nothing else checks it.
        """
        tree = ast.parse(ADAPTER.read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        assert "krepis.llm_config" not in imported, (
            "crucible/llm.py imports the pre-router flip surface again"
        )
        assert "krepis.router" in imported, "the adapter must reach the router"

        names = {
            node.attr if isinstance(node, ast.Attribute) else node.id
            for node in ast.walk(tree)
            if isinstance(node, (ast.Attribute, ast.Name))
        }
        aliases = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        assert "resolve_model_spec" not in names | aliases
        assert "resolve_group_spec" in names | aliases

    def test_no_module_in_the_package_still_reads_the_retired_ssm_path(self) -> None:
        """The old parameter path must not stay as a second way to pick a model."""
        package = ADAPTER.parent
        offenders = [
            str(path.relative_to(package.parent))
            for path in package.rglob("*.py")
            if "/crucible/llm/" in path.read_text(encoding="utf-8")
        ]
        assert offenders == [], (
            f"{offenders} still name the retired `/crucible/llm/<class>` SSM path"
        )


class TestDegradationIsRecorded:
    """A call served by a fallback must show in the manifest, not only in a log line."""

    @pytest.mark.parametrize("degraded", [True, False])
    def test_the_manifest_row_says_whether_resolution_fell_past_the_primary(
        self, tmp_path, monkeypatch, degraded: bool
    ) -> None:
        _asked(monkeypatch, degraded=degraded)
        store = LocalStore(tmp_path)
        run_job("report", _body(), store=store, trading_day=DAY, now=NOW)

        row = _manifest(store)["llm_calls"][0]
        assert row["route_degraded"] is degraded
        assert row["model_requested"] == "high"
        assert row["model_served"] == _Result.model, (
            "the two halves are recorded together: `route_degraded` is the "
            "resolve-time answer and `model_served` the call-time one, and on the "
            "router-edge route only the second can say which entry served"
        )


class TestTheCallTimeFactsComeFromTheResult:
    """The manifest records what happened to this call, not what the route said about itself.

    The proxy walks the fallback chain after resolution, so `route_is_degraded` can say `False`
    for a call that a fallback served. The first test below is that case.
    """

    def test_a_fallback_served_call_says_so_even_when_the_route_reads_healthy(
        self, tmp_path, monkeypatch
    ) -> None:
        _asked(
            monkeypatch,
            degraded=False,
            fallback_used=True,
            served_deployment="high-2",
        )
        store = LocalStore(tmp_path)
        run_job("report", _body(), store=store, trading_day=DAY, now=NOW)

        row = _manifest(store)["llm_calls"][0]
        assert row["fallback_used"] is True, (
            "the call was served by a fallback; a manifest saying otherwise grades "
            "a model nobody selected"
        )
        assert row["served_deployment"] == "high-2"
        assert row["route_degraded"] is False, (
            "the resolve-time answer is recorded UNCHANGED beside the call-time one — "
            "this row is exactly the disagreement the two fields exist to expose, and "
            "collapsing either into the other would erase it"
        )

    def test_a_primary_served_call_is_distinguishable_from_a_fallback_served_one(
        self, tmp_path, monkeypatch
    ) -> None:
        _asked(monkeypatch, degraded=False, fallback_used=False, served_deployment="high-1")
        store = LocalStore(tmp_path)
        run_job("report", _body(), store=store, trading_day=DAY, now=NOW)

        row = _manifest(store)["llm_calls"][0]
        assert row["fallback_used"] is False
        assert row["served_deployment"] == "high-1"

    def test_a_route_reporting_no_deployment_records_null_not_a_missing_field(
        self, tmp_path, monkeypatch
    ) -> None:
        """`None` is the router's answer; a missing key would mean the producer does not record
        it.
        """
        _asked(monkeypatch, degraded=False, fallback_used=False, served_deployment=None)
        store = LocalStore(tmp_path)
        run_job("report", _body(), store=store, trading_day=DAY, now=NOW)

        row = _manifest(store)["llm_calls"][0]
        assert "served_deployment" in row
        assert row["served_deployment"] is None

    def test_a_result_without_the_call_time_fields_RAISES(self, tmp_path, monkeypatch) -> None:
        """A krepis that dropped the field must fail loudly, not read as `false` forever."""

        class _Bare:
            model = "m"
            usage = _Usage()

        class _BareClient:
            def complete(self, **_kw):
                return _Bare()

        _asked(monkeypatch)
        monkeypatch.setattr("krepis.llm.LLMClient", lambda *a, **k: _BareClient())
        store = LocalStore(tmp_path)
        with pytest.raises(AttributeError, match="fallback_used"):
            run_job("report", _body(), store=store, trading_day=DAY, now=NOW)

    def test_the_result_contract_this_stub_stands_in_for_is_real(self) -> None:
        """The installed krepis carries the stubbed fields, so a downgrade fails here first."""
        from krepis.llm import LLMResult

        fields = LLMResult.__dataclass_fields__
        assert "fallback_used" in fields
        assert "served_deployment" in fields


class TestAnUnroutedCapabilityClass:
    """A capability class with no router group is refused.

    No real class is unrouted today, so these tests patch in a synthetic one.
    """

    UNROUTED = "synthetic_unrouted_class"

    def test_a_class_with_no_ruled_group_refuses_and_says_what_is_missing(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr("crucible.llm.CAPABILITY_CLASS_GROUPS", {self.UNROUTED: None})
        with pytest.raises(CapabilityClassNotRouted) as excinfo:
            capability_group(self.UNROUTED)
        message = str(excinfo.value)
        assert self.UNROUTED in message
        assert "RULING" in message
        assert "CAPABILITY_CLASS_GROUPS" in message, (
            "the refusal names where the mapping is written down"
        )

    def test_a_class_that_IS_a_group_name_passes_through_unchanged(self) -> None:
        assert capability_group("high") == "high"
        assert capability_group("ultra") == "ultra", (
            "identity needs no entry: whether the registry declares the name is the "
            "ROUTER's question, and it answers it by naming the groups it has"
        )

    def test_the_door_refuses_it_BEFORE_the_router_or_a_provider_is_reached(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr("crucible.llm.CAPABILITY_CLASS_GROUPS", {self.UNROUTED: None})
        # `call()` checks the allowlist before the group mapping, so the synthetic class must be
        # allowed to reach the refusal under test.
        monkeypatch.setattr("crucible.llm._capability_classes", lambda: frozenset({self.UNROUTED}))
        monkeypatch.setenv(EXEC_CONTEXT_ENV, "ci")
        monkeypatch.setattr(
            "krepis.router.resolve_group_spec",
            lambda *a, **k: pytest.fail("the router was asked for an unruled group"),
        )
        monkeypatch.setattr(
            "krepis.llm.LLMClient",
            lambda *a, **k: pytest.fail("a client was constructed for an unruled group"),
        )
        store = LocalStore(tmp_path)
        with pytest.raises(CapabilityClassNotRouted):
            run_job(
                "report",
                _body(self.UNROUTED),
                store=store,
                trading_day=DAY,
                now=NOW,
                transient_retry=False,
            )
        manifest = _manifest(store)
        assert manifest["status"] == "failed"
        assert manifest["llm_calls"] == [], "nothing was billed for a call never made"

    def test_a_REGISTERED_row_declaring_it_fails_when_the_registry_LOADS(
        self, tmp_path, monkeypatch
    ) -> None:
        """A call site on an unmapped class is refused at load, not on the first call of a scheduled
        run.
        """
        monkeypatch.setattr("crucible.llm.CAPABILITY_CLASS_GROUPS", {self.UNROUTED: None})
        registry_file = tmp_path / "llm_callsites.yaml"
        registry_file.write_text(
            "schema_version: llm_callsite_registry.v1\n"
            f"capability_classes:\n  - {self.UNROUTED}\n"
            "callsites:\n"
            "  phase5.arm:\n"
            "    purpose: draft one arm's thesis\n"
            f"    capability_class: {self.UNROUTED}\n"
            "    max_usd_per_call: 0.25\n"
            "    owner: crucible.slots.research\n"
            "    trace_capture: hash_only\n"
            "    trace_capture_reason: t\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("crucible.llm.CALLSITE_REGISTRY_PATH", registry_file)
        import crucible.llm as llm

        load_registry.cache_clear()
        llm.load_capability_classes.cache_clear()
        llm._capability_classes.cache_clear()
        try:
            with pytest.raises(CapabilityClassNotRouted):
                load_registry()
        finally:
            load_registry.cache_clear()
            llm.load_capability_classes.cache_clear()
            llm._capability_classes.cache_clear()


class TestAnUnregisteredGroupFailsByName:
    def test_the_router_refuses_it_and_names_the_groups_the_registry_declares(
        self, tmp_path, monkeypatch
    ) -> None:
        """The real `krepis.router` refuses an unknown group and names the groups its registry
        declares.
        """
        registry = tmp_path / "LLM_MODEL_REGISTRY.yaml"
        registry.write_text(
            "model_groups:\n  high:\n    - stub-high\n  ultra:\n    - stub-ultra\n"
            "models:\n  - id: stub-high\n  - id: stub-ultra\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
        monkeypatch.setenv(EXEC_CONTEXT_ENV, "ci")
        monkeypatch.setattr(
            "krepis.llm.LLMClient",
            lambda *a, **k: pytest.fail("a client was constructed for an unknown group"),
        )

        store = LocalStore(tmp_path)
        with pytest.raises(ValueError) as excinfo:
            run_job(
                "report",
                _body("med"),
                store=store,
                trading_day=DAY,
                now=NOW,
                transient_retry=False,
            )
        message = str(excinfo.value)
        assert "med" in message
        assert "high" in message and "ultra" in message, (
            "the refusal must name the groups that DO exist; a bare 'not found' "
            "leaves a reader guessing at the vocabulary"
        )


class TestTheExecutionContextIsDeclared:
    def test_an_undeclared_context_is_refused_rather_than_defaulted(
        self, tmp_path, monkeypatch
    ) -> None:
        """krepis defaults an undeclared context to `laptop` with a warning, which could hand a spot
        box an endpoint only a laptop can reach. This package refuses instead.
        """
        monkeypatch.delenv(EXEC_CONTEXT_ENV, raising=False)
        monkeypatch.setattr(
            "krepis.router.resolve_group_spec",
            lambda *a, **k: pytest.fail("the router was asked from an undeclared context"),
        )
        with pytest.raises(ValueError) as excinfo:
            run_job(
                "report",
                _body(),
                store=LocalStore(tmp_path),
                trading_day=DAY,
                now=NOW,
                transient_retry=False,
            )
        assert EXEC_CONTEXT_ENV in str(excinfo.value)
