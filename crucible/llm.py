"""The one way this package reaches a model: the cap, the registry, the audit.

Normative source: plan §2 row 3 (cost), §2 row 7 (transparency), §4.8 (LLM access), §9.2
class 2 (token and cost telemetry).

1. **A spend cap.** A call that could carry the weekly run past its cap raises before the
   provider is touched. The bill is checked again after the call, so an overrun fails the
   run instead of passing in silence.
2. **A call-site registry.** :func:`call` refuses an id that is not in
   ``llm_callsites.yaml``. The id joins spend to the code that caused it.
3. **An audit that reads the code.** :func:`audit_call_sites` finds every way to reach a
   model that goes around the first two.

No call site names a provider, a base url, a model id or an SDK client (principle 8). It
names a capability class and the router decides what serves it. The manifest records both
the class that was asked for and the model that answered.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from krepis.usage_pacing import PaceStatus, pace_check
from pydantic import ValidationError

from crucible.documents import load_store_document
from crucible.keys import RUNS_ROOT, is_manifest_key
from crucible.models import CostSinkRow, LlmCallsiteRegistryDocument
from crucible.store import Store

__all__ = [
    "CALLSITE_REGISTRY_PATH",
    "CAPABILITY_CLASS_GROUPS",
    "EXEC_CONTEXT_ENV",
    "CallSite",
    "CapabilityClassNotRouted",
    "CostSinkReconciliationError",
    "DEFAULT_LLM_CAP_USD",
    "DEFAULT_LLM_CAP_USD_MEASURED",
    "FAULT_CAPABILITY_CLASS_ATTR",
    "FAULT_INJECTION_CAPABILITY_CLASSES",
    "FaultCapabilityClassRefused",
    "Finding",
    "LLM_CALLSITE_REGISTRY",
    "LlmCallCeilingExceeded",
    "LlmSpendCapExceeded",
    "LlmSpendOverrun",
    "PACE_OVERRUN_MARGIN",
    "PACING_PERIOD",
    "PROVIDER_CAPTURE_ATTR",
    "PROVIDER_MODULES",
    "DryRunProviderCallRefused",
    "ProviderCallRecord",
    "ProviderCaptureLedger",
    "RECONCILIATION_METRIC",
    "RECONCILIATION_TOLERANCE_USD",
    "RegistryPreflightFailed",
    "SpendCap",
    "active_provider_ledger",
    "audit_call_sites",
    "begin_provider_capture",
    "call",
    "end_provider_capture",
    "provider_capture_of",
    "provider_methods",
    "capability_group",
    "effective_capability_class",
    "load_capability_classes",
    "parse_fault_capability_class",
    "load_registry",
    "pace_metric",
    "reconcile_manifests_cost",
    "reconcile_run_cost",
    "reconciliation_unmeasurable",
    "registry_preflight",
    "spend_pace",
    "week_to_date_llm_spend",
]

#: The ceiling on LLM spend per weekly run, in USD. Declared, not measured: there was no LLM
#: arm to size it against. It is small on purpose, so that the first arm's first cycle hits
#: it and someone has to look.
DEFAULT_LLM_CAP_USD = 5.00

#: Whether the cap above comes from a measured cycle. A constant and not a setting: change it
#: to `True` only in the pull request that sets the cap from the first full weekly cycle's
#: `llm_spend_usd` metric (`alpha-engine-config-I9778`).
DEFAULT_LLM_CAP_USD_MEASURED = False

#: The window the cap is paced across: one weekly cycle.
PACING_PERIOD = dt.timedelta(days=7)

#: Modules through which a process can reach a model. Importing one anywhere but here is a
#: finding of :func:`audit_call_sites`.
#:
#: ``krepis.llm_config`` is listed because its ``resolve_model_spec`` names a vendor endpoint
#: directly, without the router, its fallback chain or the egress proxy
#: (`alpha-engine-config-I9969`). `tests/test_llm_router_route.py` refuses it in this module
#: too.
PROVIDER_MODULES: frozenset[str] = frozenset(
    {
        "krepis.llm",
        "krepis.llm_config",
        "krepis.llm_search",
        "krepis.router",
        "litellm",
        "openai",
        "anthropic",
        "cohere",
        "mistralai",
        "ollama",
        "google.generativeai",
    }
)

CALLSITE_REGISTRY_PATH = Path(__file__).parent / "llm_callsites.yaml"

#: This module: the one place where a provider module may be imported.
_ADAPTER_PATH = Path(__file__).resolve()


class LlmSpendCapExceeded(RuntimeError):
    """A call was refused because it could carry the run past its cap.

    Raised before the provider is reached. It propagates, so the run fails instead of
    overspending. The two subclasses name the other two ways past a declared ceiling.
    """


class LlmCallCeilingExceeded(LlmSpendCapExceeded):
    """An estimate above the call site's own declared per-call ceiling.

    A refusal, never a smaller reservation: reserving ``min(estimate, ceiling)`` would lower
    what is booked while the call still costs the full estimate.
    """


class LlmSpendOverrun(LlmSpendCapExceeded):
    """A completed call billed more than the ceiling it was admitted under.

    The money is spent, so this is raised after the cost and the call are booked: the record
    is true, and the run then fails.
    """


@dataclass(frozen=True)
class CallSite:
    """One registered place this package can reach a model from."""

    callsite_id: str
    purpose: str
    capability_class: str
    max_usd_per_call: float
    owner: str
    #: The row's declared `llm_trace.v1` capture level (`hash_only` or `off`). The default is
    #: for hand-built test registries; every row in the file must declare it.
    trace_capture: str = "off"


# --------------------------------------------------------------------------
# Capability class -> router model group.
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _capability_classes() -> frozenset[str]:
    """Every capability class this package may ask the router for.

    An allowlist, because a denylist of vendor names misses every new vendor. It joins the
    registry's own model groups with the ``capability_classes`` that ``llm_callsites.yaml``
    declares.

    This runs at import, and CI and most laptops have no model registry to read. There the
    allowlist holds only the declared classes. A bare group name is then refused, as it would
    be at the router.
    """
    from krepis.router import registry_groups

    try:
        groups: frozenset[str] = frozenset(registry_groups())
    except FileNotFoundError:
        groups = frozenset()
    return groups | frozenset(load_capability_classes())


def _require_capability_class(value: str, *, callsite_id: str) -> None:
    allowed = _capability_classes()
    if value in allowed:
        return
    raise ValueError(
        f"call site {callsite_id!r} asked for {value!r}, which is not a router capability "
        f"class. The router declares {sorted(allowed)}; anything else — a vendor model id, "
        "a base url, a provider name — is the lock-in principle 8 forbids, and is refused "
        "by membership rather than by a list of model-name fragments that a new vendor "
        "walks through."
    )


class CapabilityClassNotRouted(RuntimeError):
    """A declared capability class for which nobody has chosen a router group.

    Raised before a provider, an endpoint or a credential is reached. A default group would
    attribute a graded result to a class that never served it.
    """


#: Declared capability class -> the registry model group it addresses.
#:
#: A class whose name is a group name needs no row. A row holds the chosen group, or
#: ``None`` for a class whose group is still undecided, which :func:`capability_group`
#: refuses. Empty is correct today: every declared class is a group name
#: (`alpha-engine-config-I9970`).
CAPABILITY_CLASS_GROUPS: dict[str, str | None] = {}


def capability_group(capability_class: str) -> str:
    """The router model group *capability_class* addresses.

    Reads two dicts and nothing else, so it can run when the registry loads. The order is
    :data:`CAPABILITY_CLASS_GROUPS`, then the router's own ``TIER_GROUPS`` (`mid` -> `med`),
    then the class name itself. Whether the group exists is the router's question; see
    :func:`registry_preflight`.
    """
    from krepis.router import TIER_GROUPS

    if capability_class in CAPABILITY_CLASS_GROUPS:
        group = CAPABILITY_CLASS_GROUPS[capability_class]
        if group is None:
            # The message names no tracker: `tests/test_no_stale_tracker_literals.py` refuses those.
            raise CapabilityClassNotRouted(
                f"capability class {capability_class!r} addresses no router model group. "
                "Which group it maps to is an open RULING — see the tracker named in "
                "`crucible.llm.CAPABILITY_CLASS_GROUPS`'s documentation — and until that "
                "ruling is made this class REFUSES rather than resolving: a default here "
                "would ship a model nobody chose, and the manifest would attribute the "
                "result to a class that never served it. Rule the group, then write it "
                f"beside {capability_class!r} in `crucible.llm.CAPABILITY_CLASS_GROUPS`."
            )
        return group
    return TIER_GROUPS.get(capability_class, capability_class)


# --------------------------------------------------------------------------
# Fault injection: the one capability class that is contracted NEVER to serve.
# --------------------------------------------------------------------------

#: The capability classes whose router group never serves a request, for plan §10.7 fault 3.
#: Only these may be named by a run-scoped override (:func:`parse_fault_capability_class`),
#: and no production arm may ask for one (:mod:`crucible.slots.arms`).
#:
#: `chaos_probe` is a real group whose members carry a model name that its host never
#: serves, so a call fails at the provider and not at the router.
#:
#: Listed here because the private registry holds that contract. Each member must also be in
#: `llm_callsites.yaml`'s `capability_classes` and must not be a router tier group;
#: `tests/test_chaos_probe_containment.py` checks both.
FAULT_INJECTION_CAPABILITY_CLASSES: frozenset[str] = frozenset({"chaos_probe"})


class FaultCapabilityClassRefused(ValueError):
    """A run-scoped capability-class override that is not a fault-injection target.

    A real router group is refused as well: an operator flag that chose which model serves a
    graded run would be a second routing plane.
    """


#: The :class:`~crucible.runner.RunContext` attribute that carries the override.
FAULT_CAPABILITY_CLASS_ATTR = "fault_capability_class"


def parse_fault_capability_class(raw: str) -> str:
    """Validate an operator's ``--fault-capability-class`` value, or refuse it.

    Pure and offline, so a bad value is a usage error before anything else is touched.
    """
    value = raw.strip()
    if value in FAULT_INJECTION_CAPABILITY_CLASSES:
        return value
    raise FaultCapabilityClassRefused(
        f"{raw!r} is not a fault-injection capability class. This override may name only "
        f"{sorted(FAULT_INJECTION_CAPABILITY_CLASSES)} — classes whose router group is "
        "contracted NEVER to serve, so a run that names one is deliberately inducing plan "
        "§10.7 fault 3. A real router group is refused here even though it is a legal "
        "capability class everywhere else: an operator flag that could choose which model "
        "serves a graded run is a second routing plane, and which model serves a class is "
        "a registry decision resolved above this package."
    )


def effective_capability_class(ctx: Any, declared: str) -> str:
    """The class this call asks the router for: ``declared``, or the run's override.

    The override applies to every call of the run, so a job can be faulted without knowing
    about it. Read with a default because ``ctx`` is duck-typed and no override is the normal
    state. The same attribute lands on the manifest, so a requested override is never lost.
    """
    override = getattr(ctx, FAULT_CAPABILITY_CLASS_ATTR, None)
    if override is None:
        return declared
    return parse_fault_capability_class(str(override))


#: The fleet's one name for "where is this code running". `krepis.router` reads it too.
EXEC_CONTEXT_ENV = "KREPIS_EXEC_CONTEXT"


def _exec_context() -> str:
    """Where this process is running: declared, never inferred, never defaulted.

    Which models are reachable depends on it (`model-router-policy` R28/R29). A wrong guess
    would show up as a provider failure. krepis still falls back to `laptop`; this package
    refuses instead.
    """
    declared = (os.environ.get(EXEC_CONTEXT_ENV) or "").strip()
    if not declared:
        from krepis.router import EXEC_CONTEXTS

        raise ValueError(
            f"{EXEC_CONTEXT_ENV} is not set, so this process has not said where it is "
            f"running. Which models are reachable depends on it (model-router-policy "
            f"R28/R29) and it may not be inferred — a guess hands a spot box an endpoint "
            f"only a laptop can reach and reports it as a health failure. Set it to one of "
            f"{list(EXEC_CONTEXTS)} in this job's launcher or deploy config."
        )
    return declared


# --------------------------------------------------------------------------
# The model registry reaches this process, or the process says so up front.
# --------------------------------------------------------------------------


class RegistryPreflightFailed(RuntimeError):
    """The model registry is absent, or declares nothing this process can route to.

    Raised by :func:`registry_preflight` while the box boots, so that the first paying job is
    not what finds out (`alpha-engine-config-I10346`).
    """


def registry_preflight() -> str:
    """Prove that the router's registry is reachable and routable. No LLM call.

    It proves, offline, that the execution context is declared, that the registry resolves
    and parses the way `krepis.router` would read it, and that every capability class this
    package can ask for has a live member reachable from here. That the file exists would not
    be enough: a stale published copy exists too (`alpha-engine-config-I6183`).

    It does not prove that a provider, the router or a credential works. The fault-injection
    classes are left out, because their groups never serve.

    Returns one line naming the registry, the context and each group, for the boot log.

    Raises :class:`RegistryPreflightFailed` when the registry is missing, does not parse or
    leaves a class without a reachable member, and :class:`ValueError` when
    ``KREPIS_EXEC_CONTEXT`` is not set.
    """
    from krepis import model_registry as _mr

    # krepis' own rule for reachability, called and not copied: an entry that declares no
    # `reachable_from` is reachable from nowhere.
    entry_reachable_from = _mr.entry_reachable_from

    exec_context = _exec_context()

    try:
        registry = _mr.load_registry()
    except FileNotFoundError as exc:
        raise RegistryPreflightFailed(
            "the LLM model registry is not reachable from this process: "
            f"{exc}. A crucible-v2 box checks out no repository, so the "
            "walk-up for `private-docs/LLM_MODEL_REGISTRY.yaml` cannot "
            "succeed there — `LLM_MODEL_REGISTRY_PATH` must name the copy "
            "the bootstrap fetched from the store."
        ) from exc

    classes = sorted(_capability_classes() - FAULT_INJECTION_CAPABILITY_CLASSES)
    if not classes:
        raise RegistryPreflightFailed(
            "this package declares no capability class outside "
            f"{sorted(FAULT_INJECTION_CAPABILITY_CLASSES)}, so the preflight "
            "would assert nothing at all. A check that passes vacuously is "
            "worse than an absent one: it reports coverage of nothing."
        )

    summary: list[str] = []
    for capability_class in classes:
        group = capability_group(capability_class)
        live = registry.live_group_ids(group)
        reachable = [
            member for member in live if entry_reachable_from(registry.models[member], exec_context)
        ]
        if not reachable:
            rejections = registry.capability_rejections(group)
            unreachable = [
                f"{member}: not reachable from {exec_context!r} "
                f"(reachable_from={registry.models[member].get('reachable_from')!r})"
                for member in live
            ]
            raise RegistryPreflightFailed(
                f"capability class {capability_class!r} addresses registry group "
                f"{group!r}, which has no live member reachable from "
                f"{exec_context!r}. Registry: {registry.path}. Declared members: "
                f"{registry.groups.get(group)}. "
                + "; ".join([f"{mid}: {why}" for mid, why in rejections] + unreachable)
                + ". A published registry that has fallen behind the repository "
                "is the likeliest cause, and it is the failure this runs before "
                "the job to catch."
            )
        summary.append(f"{capability_class}->{group} ({len(reachable)} reachable)")

    return (
        f"registry preflight: {registry.path} loaded, exec_context={exec_context!r}, "
        + ", ".join(summary)
        + " — no LLM call was made."
    )


def _read_registry_document() -> LlmCallsiteRegistryDocument:
    """Parse and validate `llm_callsites.yaml` as one document. A missing file is a broken build,
    not an empty registry.
    """
    if not CALLSITE_REGISTRY_PATH.is_file():
        raise FileNotFoundError(
            f"the LLM call-site registry is missing at {CALLSITE_REGISTRY_PATH}. It "
            "ships inside the package; its absence is a broken build, not an empty "
            "registry."
        )
    raw = yaml.safe_load(CALLSITE_REGISTRY_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{CALLSITE_REGISTRY_PATH} is not a mapping; got {type(raw).__name__}")
    try:
        return LlmCallsiteRegistryDocument.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{CALLSITE_REGISTRY_PATH}: {exc}") from exc


@lru_cache(maxsize=1)
def load_registry() -> dict[str, CallSite]:
    """``LLM_CALLSITE_REGISTRY``, read from ``llm_callsites.yaml``.

    A missing or malformed file raises: read as empty, it would report full coverage of
    nothing.
    """
    document = _read_registry_document()
    registry: dict[str, CallSite] = {}
    for callsite_id, row in document.callsites.items():
        _require_capability_class(row.capability_class, callsite_id=callsite_id)
        # Refuses a class without a chosen group when the registry loads, not on the first call.
        capability_group(row.capability_class)
        registry[callsite_id] = CallSite(
            callsite_id=callsite_id,
            purpose=row.purpose,
            capability_class=row.capability_class,
            max_usd_per_call=row.max_usd_per_call,
            owner=row.owner,
            trace_capture=row.trace_capture,
        )
    return registry


@lru_cache(maxsize=1)
def load_capability_classes() -> tuple[str, ...]:
    """``capability_classes`` from ``llm_callsites.yaml``.

    A missing key raises: read as empty, it would refuse every call and look like a broken
    router. An empty list is written ``capability_classes: []``.
    """
    return tuple(_read_registry_document().capability_classes)


#: Call-site id -> :class:`CallSite`.
LLM_CALLSITE_REGISTRY: dict[str, CallSite] = load_registry()


# --------------------------------------------------------------------------
# The cap.
# --------------------------------------------------------------------------


def week_to_date_llm_spend(store: Store, *, window_start: dt.date, trading_day: dt.date) -> float:
    """LLM spend already recorded between ``window_start`` and ``trading_day``.

    Summed from the run manifests, not from a counter in this process, so that the cap covers
    every job of the weekly run.
    """
    total = 0.0
    for key in store.list_keys(RUNS_ROOT):
        if not is_manifest_key(key):
            continue
        # The strict reader: skipping an unreadable manifest would under-count the spend.
        manifest = load_store_document(store, key)
        day = dt.date.fromisoformat(manifest["trading_day"])
        if not window_start <= day <= trading_day:
            continue
        for record in manifest.get("llm_calls", []):
            total += float(record.get("usd", 0.0))
    return total


def spend_pace(
    spent_usd: float, *, cap_usd: float, now: dt.datetime, anchor: dt.datetime
) -> PaceStatus:
    """Where this run's spend sits against a straight line through the week.

    A fixed threshold only fires once most of the budget is gone; a pace catches a burst at
    any point in the week.
    """
    if cap_usd <= 0:
        raise ValueError(
            f"the LLM cap must be positive; got {cap_usd}. A cap of zero is spelled by "
            "registering no call sites, not by a ceiling no call can clear."
        )
    return pace_check(used_frac=spent_usd / cap_usd, now=now, anchor=anchor, period=PACING_PERIOD)


#: How far ahead of pace a reading must be before `call` records it. In the first minutes of
#: a week almost any spend is ahead of a straight line, so without this margin every week
#: would start with a warning (`alpha-engine-config-I9977`).
PACE_OVERRUN_MARGIN = 0.05


def pace_metric(
    pace: PaceStatus, *, cap: SpendCap, now: dt.datetime, source_path: str
) -> dict[str, Any]:
    """The MetricRecord of an ahead-of-pace reading, taken at call time.

    The same metric the weekly `report` job publishes, read earlier. `status` is always
    `"WATCH"`, because it is only built past :data:`PACE_OVERRUN_MARGIN`.
    """
    return {
        "name": "llm_spend_pace_overrun_ratio",
        "module": "crucible.llm",
        "metric_type": "ratio",
        "value": round(pace.overrun, 6),
        "unit": "ratio",
        "n_floor": 1,
        "status": "WATCH",
        "status_reason": (
            f"{pace.used_frac:.1%} of the ${cap.cap_usd:.2f} weekly LLM cap spent "
            f"(worst case, including this call's own ceiling) against {pace.elapsed_frac:.1%} "
            f"of the window elapsed — {pace.overrun:.1%} past the {PACE_OVERRUN_MARGIN:.0%} "
            "materiality margin, ahead of a straight-line pace at call time, days before "
            "the terminal report job would otherwise have taken this reading first"
        ),
        "source_path": source_path,
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": 0.0,
    }


@dataclass
class SpendCap:
    """The enforcement point: nothing is spent that this has not admitted.

    ``spent_usd`` starts from the week's manifests, so the cap belongs to the weekly run and
    not to one process.
    """

    cap_usd: float
    spent_usd: float = 0.0
    anchor: dt.datetime | None = None
    #: Whether ``cap_usd`` was measured (:data:`DEFAULT_LLM_CAP_USD_MEASURED`). :func:`cap_metric`
    #: publishes it with every run (`alpha-engine-config-I9823`).
    cap_usd_measured: bool = False

    def headroom_usd(self) -> float:
        return self.cap_usd - self.spent_usd

    def reserve(self, ceiling_usd: float, *, callsite_id: str) -> float:
        """Admit a call that may cost up to ``ceiling_usd``, or refuse it.

        Admission is on the worst case, the call site's `max_usd_per_call`: a cap that admits on
        an estimate is crossed whenever the estimate is low. :meth:`record` then books the real
        cost. Returns the admitted ceiling, to hand back to :meth:`record`.
        """
        if ceiling_usd < 0:
            raise ValueError(f"a call ceiling cannot be negative; got {ceiling_usd}")
        if self.spent_usd + ceiling_usd > self.cap_usd:
            raise LlmSpendCapExceeded(
                f"call site {callsite_id!r} was refused: it would carry this weekly run to "
                f"${self.spent_usd + ceiling_usd:.4f} against a declared cap of "
                f"${self.cap_usd:.2f} (already spent ${self.spent_usd:.4f}). The run fails "
                "rather than overspending; raise `llm_cap_usd` deliberately in config, or "
                "cut what the run asks for."
            )
        return ceiling_usd

    def record(self, usd: float, *, reserved_usd: float, callsite_id: str) -> None:
        """Book what a completed call cost, and check it again.

        The cost is booked first, because the money is gone. Then a bill above ``reserved_usd``,
        or a total above the cap, raises :class:`LlmSpendOverrun`.
        """
        usd = float(usd)
        if usd < 0:
            raise ValueError(f"a completed call cannot have cost {usd}")
        self.spent_usd += usd
        if usd > reserved_usd:
            raise LlmSpendOverrun(
                f"call site {callsite_id!r} was admitted under a per-call ceiling of "
                f"${reserved_usd:.4f} and billed ${usd:.4f}. The cost is booked and in the "
                "run manifest — the money is spent — and the run now fails rather than "
                "continuing on top of an overrun. Either the provider's price moved or the "
                "site's `max_usd_per_call` is wrong; both are edits somebody makes on "
                "purpose."
            )
        if self.spent_usd > self.cap_usd:
            raise LlmSpendOverrun(
                f"call site {callsite_id!r} carried this weekly run to "
                f"${self.spent_usd:.4f} against a declared cap of ${self.cap_usd:.2f}. The "
                "cost is booked and in the run manifest; the run fails rather than "
                "reporting `ok` over a breached cap."
            )


def cap_metric(cap: SpendCap, *, now: dt.datetime, source_path: str) -> dict[str, Any]:
    """The MetricRecord that makes the cap observable (principle 7).

    Emitted on every run that holds a cap, also when nothing was spent: zero is a
    measurement. ``cap_usd_measured`` tells a measured cap from the declared default.
    """
    fraction = cap.spent_usd / cap.cap_usd if cap.cap_usd else 0.0
    status = "BREACH" if cap.spent_usd > cap.cap_usd else "OK"
    measured_phrase = "measured" if cap.cap_usd_measured else "declared, not measured"
    return {
        "name": "llm_spend_usd",
        "module": "crucible.llm",
        "metric_type": "count",
        "value": round(cap.spent_usd, 6),
        "unit": "usd",
        "n_floor": 0,
        "status": status,
        "status_reason": (
            f"${cap.spent_usd:.4f} of a {measured_phrase} ${cap.cap_usd:.2f} per-weekly-run "
            f"cap ({fraction:.1%}); a call that would exceed it is refused before the "
            "provider is reached, so the run fails rather than overspending"
        ),
        "source_path": source_path,
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": cap.cap_usd,
        "cap_usd_measured": cap.cap_usd_measured,
    }


# --------------------------------------------------------------------------
# The manifest-vs-sink reconciliation (`alpha-engine-config-I9986`).
# --------------------------------------------------------------------------

#: A rounding allowance. The two ledgers round to six decimals at different times.
RECONCILIATION_TOLERANCE_USD = 0.01


class CostSinkReconciliationError(RuntimeError):
    """A cost-sink object under the run's own key exists and could not be read.

    Leaving it out of the sum would make it look like a run that spent nothing.
    """


def _cost_sink_client() -> Any:
    """A boto3 S3 client, built on first use, so that importing this module needs no `boto3` and
    no credentials.
    """
    import boto3  # noqa: PLC0415 - lazy on purpose; see the docstring

    return boto3.client("s3")


def _cost_sink_jsonl_keys(
    s3_client: Any, *, bucket: str, prefix: str, date: dt.date, run_id: str
) -> list[str]:
    """Every `.jsonl` key under `{prefix}/{date}/{run_id}/`, where `S3JsonlCostSink` writes."""
    key_prefix = f"{prefix.rstrip('/')}/{date.isoformat()}/{run_id}/"
    keys: list[str] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=key_prefix):
        for obj in page.get("Contents") or []:
            key = obj.get("Key", "")
            if key.endswith(".jsonl"):
                keys.append(key)
    return keys


def _cost_sink_row_usd(s3_client: Any, *, bucket: str, key: str) -> float:
    """The summed `cost_usd` of every row in one cost-sink JSONL object.

    A row that does not parse or has no numeric `cost_usd` raises. krepis writes `None` when a
    provider reported no usage, and counting that as zero would hide the gap this looks for.
    """
    body = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    total = 0.0
    for lineno, line in enumerate(body.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CostSinkReconciliationError(
                f"s3://{bucket}/{key} line {lineno} is not valid JSON: {exc}"
            ) from exc
        try:
            row = CostSinkRow.model_validate(parsed)
        except ValidationError as exc:
            raise CostSinkReconciliationError(
                f"s3://{bucket}/{key} line {lineno} does not conform to a cost-sink row: {exc}"
            ) from exc
        usd = row.cost_usd
        if not isinstance(usd, (int, float)) or isinstance(usd, bool):
            raise CostSinkReconciliationError(
                f"s3://{bucket}/{key} line {lineno} carries no numeric `cost_usd` "
                f"(got {usd!r}). A row that cannot be priced is not a row that cost "
                "nothing, and summing it as zero would hide exactly the gap this "
                "reconciliation exists to catch."
            )
        total += float(usd)
    return total


def reconcile_run_cost(
    manifest: dict[str, Any],
    *,
    bucket: str,
    prefix: str,
    s3_client: Any = None,
    dates: list[dt.date] | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """The MetricRecord that compares one run's manifest with the fleet's cost sink.

    Both ledgers must give the same total within :data:`RECONCILIATION_TOLERANCE_USD`
    (`alpha-engine-config-I9986`). A mismatch is a metric with `status: FAIL`, for the caller
    to pass to `ctx.record_metric`; it does not raise. An unreadable cost-sink object raises
    :class:`CostSinkReconciliationError`.

    ``dates`` defaults to the run's `calendar_date` and the day after, because the sink files
    a row under the UTC day its call finished. Pass it for a job that runs longer than a day.
    ``s3_client`` lets a test avoid AWS.
    """
    run_id = manifest["run_id"]
    manifest_usd = round(sum(float(c.get("usd", 0.0)) for c in manifest.get("llm_calls", [])), 6)
    calendar_date = dt.date.fromisoformat(manifest["calendar_date"])
    search_dates = (
        dates if dates is not None else [calendar_date, calendar_date + dt.timedelta(days=1)]
    )
    client = s3_client if s3_client is not None else _cost_sink_client()

    keys: list[str] = []
    for date in search_dates:
        keys.extend(
            _cost_sink_jsonl_keys(client, bucket=bucket, prefix=prefix, date=date, run_id=run_id)
        )
    sink_usd = round(sum(_cost_sink_row_usd(client, bucket=bucket, key=key) for key in keys), 6)

    discrepancy = round(manifest_usd - sink_usd, 6)
    ok = abs(discrepancy) <= RECONCILIATION_TOLERANCE_USD
    finished = now or dt.datetime.now(dt.UTC)
    prefix_display = f"s3://{bucket}/{prefix.rstrip('/')}"
    if ok:
        reason = (
            f"manifest llm_calls[].usd=${manifest_usd:.6f} agrees with "
            f"{prefix_display}/.../{run_id}/ (${sink_usd:.6f} across {len(keys)} "
            f"object(s)) within the ${RECONCILIATION_TOLERANCE_USD:.2f} rounding tolerance"
        )
    else:
        reason = (
            f"MANIFEST-VS-SINK MISMATCH for run {run_id!r}: manifest "
            f"llm_calls[].usd=${manifest_usd:.6f} vs {prefix_display}/.../{run_id}/ "
            f"=${sink_usd:.6f} across {len(keys)} object(s) — a ${discrepancy:.6f} "
            f"discrepancy, past the ${RECONCILIATION_TOLERANCE_USD:.2f} rounding "
            "tolerance. The two spend ledgers have diverged."
        )
    return {
        "name": "llm_cost_reconciliation_usd",
        "module": "crucible.llm",
        "metric_type": "count",
        "value": manifest_usd,
        "unit": "usd",
        "n_floor": 0,
        "status": "OK" if ok else "FAIL",
        "status_reason": reason,
        "source_path": f"{prefix_display}/",
        "last_updated_utc": finished.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": manifest_usd,
        "run_id": run_id,
        "sink_usd": sink_usd,
        "sink_objects_read": len(keys),
        "discrepancy_usd": discrepancy,
    }


#: The aggregate row the weekly heartbeat files. A mismatch fails that run.
RECONCILIATION_METRIC = "llm_cost_reconciliation_usd"


def reconciliation_unmeasurable(reason: str, *, now: dt.datetime) -> dict[str, Any]:
    """The aggregate row when the sink could not be read at all: `unmeasurable`, never `OK`."""
    return {
        "name": RECONCILIATION_METRIC,
        "module": "crucible.llm",
        "metric_type": "count",
        "value": 0.0,
        "unit": "usd",
        "n_floor": 0,
        "status": "unmeasurable",
        "status_reason": reason,
        "source_path": "runs/{job}/{trading_day}/run.json:llm_calls",
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def reconcile_manifests_cost(
    manifests: list[dict[str, Any]],
    *,
    bucket: str,
    prefix: str,
    s3_client: Any = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """One aggregate MetricRecord over a set of run manifests, normally one week's.

    Runs that recorded no LLM call are compared too: cost-sink rows under such a run are the
    other half of a divergence. A manifest without `run_id` or `calendar_date` fails the
    aggregate and is named in the reason.

    Raises when a sink object cannot be read or an S3 call fails; `crucible.alerts.heartbeat`
    records those as access faults.
    """
    finished = now or dt.datetime.now(dt.UTC)
    client = s3_client if s3_client is not None else _cost_sink_client()
    mismatched: list[str] = []
    malformed: list[str] = []
    checked = 0
    manifest_total = 0.0
    sink_total = 0.0
    for manifest in manifests:
        run_id = manifest.get("run_id")
        calendar_date = manifest.get("calendar_date")
        if not isinstance(run_id, str) or not isinstance(calendar_date, str):
            malformed.append(f"{manifest.get('job', '?')}@{manifest.get('trading_day', '?')}")
            continue
        row = reconcile_run_cost(
            manifest, bucket=bucket, prefix=prefix, s3_client=client, now=finished
        )
        checked += 1
        manifest_total += float(row["value"])
        sink_total += float(row["sink_usd"])
        if row["status"] != "OK":
            mismatched.append(f"{run_id}: {row['status_reason']}")
    prefix_display = f"s3://{bucket}/{prefix.rstrip('/')}"
    if mismatched:
        reason = (
            f"{len(mismatched)} of {checked} run(s) this week disagree between their "
            f"manifest llm_calls ledger and {prefix_display}: " + " | ".join(mismatched[:3])
        )
    else:
        reason = (
            f"{checked} run(s) this week reconcile: manifests ${manifest_total:.6f}, "
            f"{prefix_display} ${sink_total:.6f}, within "
            f"${RECONCILIATION_TOLERANCE_USD:.2f} per run."
        )
    if malformed:
        reason += (
            f" {len(malformed)} manifest(s) carried no run_id/calendar_date and could not "
            f"be reconciled: {', '.join(malformed[:3])}."
        )
    return {
        "name": RECONCILIATION_METRIC,
        "module": "crucible.llm",
        "metric_type": "count",
        "value": round(manifest_total, 6),
        "unit": "usd",
        "n_floor": 0,
        "status": "FAIL" if mismatched or malformed else "OK",
        "status_reason": reason,
        "source_path": f"{prefix_display}/",
        "last_updated_utc": finished.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": round(sink_total, 6),
        "runs_reconciled": checked,
        "runs_mismatched": len(mismatched),
    }


# --------------------------------------------------------------------------
# The one call.
# --------------------------------------------------------------------------


def _system_and_user_content(messages: list[dict[str, str]]) -> tuple[str, str]:
    """Translate a ``messages`` list into the ``(system, user_content)`` pair that
    `krepis.llm.LLMClient.complete` takes.

    Any number of system messages plus exactly one user message. A longer conversation is
    refused, because flattening it would send a prompt nobody wrote.
    """
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    if len(rest) != 1 or rest[0].get("role") != "user":
        raise ValueError(
            f"crucible.llm.call only translates a single optional system message plus "
            f"exactly one user message into krepis.llm.LLMClient.complete's "
            f"(system, user_content) pair; got {len(messages)} message(s) with roles "
            f"{[m.get('role') for m in messages]!r}. A multi-turn conversation needs a "
            "translation this adapter does not yet implement, not a silently flattened one."
        )
    return "\n\n".join(system_parts), rest[0]["content"]


# ── The provider-call capture (alpha-engine-config-I11012) ─────────────────
#
# A `--dry-run` never reaches a provider and never spends. Under capture, :func:`call` gets
# a client without a transport, so no flag decides it later, and no route is resolved,
# because that is an authenticated request too.
#
# The request is recorded and then refused. A store can serve a captured write back
# truthfully; a completion has no such answer, and an invented one would send the rest of
# the job down a path no real run takes.


class DryRunProviderCallRefused(RuntimeError):
    """A job body tried to reach a model during a `--dry-run`.

    Raised after the request is recorded and never caught inside this package. It is not in
    `crucible.backfill.SESSION_REFUSALS`, because skipping such a session would hide exactly
    what the operator is checking.
    """


@dataclass(frozen=True)
class ProviderCallRecord:
    """One provider call a dry run would have made, recorded instead."""

    callsite_id: str
    capability_class: str
    capability_group: str
    method: str
    messages: int
    prompt_chars: int
    #: The call site's declared per-call ceiling: the worst case this call was admitted for.
    admitted_usd: float
    #: What the caller estimated, as passed to :func:`call`.
    estimate_usd: float


class ProviderCaptureLedger:
    """The ordered record of the provider calls a dry run would have made.

    One per invocation, like `crucible.store.CaptureLedger`: `crucible weekly --dry-run`
    enters the CLI once per stage in one process and must report once.
    """

    def __init__(self) -> None:
        self._calls: list[ProviderCallRecord] = []

    def record(self, record: ProviderCallRecord) -> None:
        self._calls.append(record)

    @property
    def calls(self) -> tuple[ProviderCallRecord, ...]:
        return tuple(self._calls)

    def render(self) -> str:
        if not self._calls:
            return "dry_run: no provider calls captured — this command would reach no model."
        lines = [
            f"dry_run: {len(self._calls)} provider call(s) captured, NONE issued "
            "(the run stopped at the first one):"
        ]
        for record in self._calls:
            lines.append(
                f"  {record.callsite_id}  (capability {record.capability_class} "
                f"-> group {record.capability_group}, {record.method}, "
                f"{record.messages} message(s), {record.prompt_chars} prompt chars, "
                f"admitted up to ${record.admitted_usd:.4f})"
            )
        return "\n".join(lines)


_ACTIVE_PROVIDER_LEDGER: ProviderCaptureLedger | None = None


def begin_provider_capture() -> ProviderCaptureLedger:
    """This invocation's provider ledger, created on first use. The outermost caller renders and
    resets it.
    """
    global _ACTIVE_PROVIDER_LEDGER
    if _ACTIVE_PROVIDER_LEDGER is None:
        _ACTIVE_PROVIDER_LEDGER = ProviderCaptureLedger()
    return _ACTIVE_PROVIDER_LEDGER


def active_provider_ledger() -> ProviderCaptureLedger | None:
    """This invocation's provider ledger, or ``None`` outside a capture."""
    return _ACTIVE_PROVIDER_LEDGER


def end_provider_capture() -> None:
    """Clear the invocation provider ledger. Idempotent."""
    global _ACTIVE_PROVIDER_LEDGER
    _ACTIVE_PROVIDER_LEDGER = None


def provider_methods() -> tuple[str, ...]:
    """Every public callable on `krepis.llm.LLMClient` that can reach a model.

    Derived from the class itself, so that a method krepis adds later is refused too.
    """
    from krepis.llm import LLMClient

    return tuple(
        sorted(
            name
            for name in dir(LLMClient)
            if not name.startswith("_") and callable(getattr(LLMClient, name, None))
        )
    )


def _refuse_provider_call(method: str) -> Callable[..., Any]:
    """The body every captured provider method gets: record, then raise."""

    def _refuse(self: Any, *, system: str = "", user_content: str = "", **kwargs: Any) -> Any:
        record = ProviderCallRecord(
            callsite_id=self._callsite_id,
            capability_class=self._capability_class,
            capability_group=self._capability_group,
            method=method,
            messages=self._messages,
            prompt_chars=len(system) + len(user_content),
            admitted_usd=self._admitted_usd,
            estimate_usd=self._estimate_usd,
        )
        self._ledger.record(record)
        raise DryRunProviderCallRefused(
            f"--dry-run: refusing to call a model for call site {self._callsite_id!r} "
            f"(capability class {self._capability_class!r}, router group "
            f"{self._capability_group!r}, {method}, {record.prompt_chars} prompt chars, "
            f"admitted up to ${self._admitted_usd:.4f}). A rehearsal that reached a "
            "provider would spend real money and make a real outbound request; one that "
            "answered with a synthetic completion would send the rest of this job down a "
            "path no real run takes. The request is recorded and the run stops here — "
            "this is the rehearsal's honest end, not a failure of the job."
        )

    return _refuse


def _build_capturing_client_class() -> type:
    """The capturing client class, refusing every method krepis can call out on.

    Built on each use, so that the refused set matches the krepis imported in this process.
    """
    methods = provider_methods()
    if not methods:
        raise RuntimeError(
            "krepis.llm.LLMClient exposes no public callable — crucible.llm's provider "
            "capture derives its refusal set from that surface, and an empty derivation "
            "is a blind guard, not a client that cannot call out."
        )
    namespace: dict[str, Any] = {name: _refuse_provider_call(name) for name in methods}
    namespace["__doc__"] = (
        "A client with no transport. It does not subclass `krepis.llm.LLMClient` "
        "and holds no spec, no credential and no session: there is no code path "
        "from here to a provider, which is what makes a dry run's zero-egress "
        "guarantee structural rather than a flag nobody re-reads."
    )
    return type("_CapturingLLMClient", (object,), namespace)


def _capturing_client(
    ledger: ProviderCaptureLedger,
    *,
    callsite_id: str,
    capability_class: str,
    capability_group: str,
    messages: int,
    admitted_usd: float,
    estimate_usd: float,
) -> Any:
    client = object.__new__(_build_capturing_client_class())
    client._ledger = ledger
    client._callsite_id = callsite_id
    client._capability_class = capability_class
    client._capability_group = capability_group
    client._messages = messages
    client._admitted_usd = admitted_usd
    client._estimate_usd = estimate_usd
    return client


#: The :class:`RunContext` attribute that holds the ledger. `crucible.runner.run_job` sets it
#: when the run's store is a capturing one, never a job body.
PROVIDER_CAPTURE_ATTR = "provider_capture"


def provider_capture_of(ctx: Any) -> ProviderCaptureLedger | None:
    """``ctx``'s provider ledger, or ``None`` on a real run."""
    ledger = getattr(ctx, PROVIDER_CAPTURE_ATTR, None)
    return ledger if isinstance(ledger, ProviderCaptureLedger) else None


def trace_capture_for(site: CallSite, environ: Any = None) -> str:
    """The ``trace_capture=`` this door passes to `krepis.llm.LLMClient`.

    The call site's declared level whenever a trace sink is configured, because krepis would
    otherwise capture whole prompts, and ours carry vendor data. ``off`` when no sink is
    configured, because krepis refuses `hash_only` without one. With only one of the two
    sink variables set, the declared level is passed and krepis raises before any spend
    (`alpha-engine-config-I12312`).
    """
    if site.trace_capture == "off":
        return "off"
    from krepis.trace_sink import BUCKET_ENV_VAR, PREFIX_ENV_VAR

    env = os.environ if environ is None else environ
    if not any((env.get(name) or "").strip() for name in (BUCKET_ENV_VAR, PREFIX_ENV_VAR)):
        return "off"
    return site.trace_capture


def call(
    ctx: Any,
    *,
    callsite_id: str,
    capability_class: str,
    messages: list[dict[str, str]],
    cap: SpendCap,
    estimate_usd: float,
    client_factory: Any = None,
    registry: dict[str, CallSite] | None = None,
    now: dt.datetime | None = None,
    **kwargs: Any,
) -> Any:
    """Reach a model, once, through the router: the only door in this package.

    ``ctx`` is the :class:`~crucible.runner.RunContext`. The call's tokens, cost, requested
    class and served model land in its manifest (§9.2 class 2).

    ``capability_class`` is a router group, or a declared class that :func:`capability_group`
    maps to one. Anything else, such as a vendor's model id, is refused (principle 8). On a
    run launched with a fault-injection override, that class is asked for instead
    (`alpha-engine-config-I10343`).

    Which model serves the group, where, and in what fallback order is decided by the
    registry and resolved through `krepis.router` (`alpha-engine-config-I9969`).

    Once the cap admits the call, and before the provider is reached, the worst-case spend is
    compared with a straight line through the week. A reading past
    :data:`PACE_OVERRUN_MARGIN` is recorded on the calling job's manifest. A cap without an
    ``anchor`` gets no pace reading; the cap itself always applies.

    ``registry``, ``client_factory`` and ``now`` are for tests. None of them weakens the
    audit, which reads the code.
    """
    known = load_registry() if registry is None else registry
    site = known.get(callsite_id)
    if site is None:
        raise KeyError(
            f"call site {callsite_id!r} is not in LLM_CALLSITE_REGISTRY "
            f"({CALLSITE_REGISTRY_PATH}). Register it — with its purpose, capability "
            "class, per-call ceiling and owner — before it can spend; an unregistered "
            "call site is spend nobody can attribute."
        )
    _require_capability_class(capability_class, callsite_id=callsite_id)
    # Resolved here so that a job can be faulted without knowing about it. Validated again,
    # because a context can be built without the CLI.
    asked = effective_capability_class(ctx, capability_class)
    if asked != capability_class:
        _require_capability_class(asked, callsite_id=callsite_id)
    if estimate_usd < 0:
        raise ValueError(f"a call estimate cannot be negative; got {estimate_usd}")
    if estimate_usd > site.max_usd_per_call:
        raise LlmCallCeilingExceeded(
            f"call site {callsite_id!r} estimates ${estimate_usd:.4f} against its own "
            f"declared ceiling of ${site.max_usd_per_call:.4f}. The call is REFUSED. A "
            "ceiling that reserved the smaller of the two would admit this call and then "
            "let it bill the estimate, which is a cap that binds the bookkeeping and not "
            "the spend; raise `max_usd_per_call` in llm_callsites.yaml deliberately, or "
            "ask for less."
        )
    reserved_usd = cap.reserve(site.max_usd_per_call, callsite_id=callsite_id)

    # The worst case, like `reserve`: a pace based on estimates is wrong when they are low.
    if cap.anchor is not None:
        pace_now = now if now is not None else dt.datetime.now(dt.UTC)
        pace = spend_pace(
            cap.spent_usd + reserved_usd,
            cap_usd=cap.cap_usd,
            now=pace_now,
            anchor=cap.anchor,
        )
        if pace.overrun > PACE_OVERRUN_MARGIN:
            ctx.record_metric(
                pace_metric(
                    pace,
                    cap=cap,
                    now=pace_now,
                    source_path=f"runs/{ctx.job}/{ctx.trading_day.isoformat()}/run.json",
                )
            )

    # `wire="openai"` below matches the transport of the `LLMClient` built here. Asking for the
    # anthropic wire could return a URL this transport cannot speak.
    from krepis.llm import LLMClient
    from krepis.router import resolve_group_spec, route_is_degraded

    group = capability_group(asked)
    # Decided once, here: after this the client can reach a provider or cannot. A rehearsal
    # resolves no route, because that is itself an authenticated request.
    provider_capture = provider_capture_of(ctx)
    try:
        if provider_capture is not None:
            route = None
            client = _capturing_client(
                provider_capture,
                callsite_id=callsite_id,
                capability_class=asked,
                capability_group=group,
                messages=len(messages),
                admitted_usd=reserved_usd,
                estimate_usd=estimate_usd,
            )
        else:
            spec, route = resolve_group_spec(
                group,
                exec_context=_exec_context(),
                wire="openai",
            )
            client = LLMClient(
                spec,
                callsite_id=callsite_id,
                client_factory=client_factory,
                trace_capture=trace_capture_for(site),
            )
        system, user_content = _system_and_user_content(messages)
        result = client.complete(system=system, user_content=user_content, **kwargs)
    except DryRunProviderCallRefused:
        # Declining to call is not a router failure and must not be recorded as fault 3 below.
        raise
    except Exception as exc:
        # Any job on a fault-injection run gets its failure classified, not only `fault.probe`
        # (`alpha-engine-config-I10446`). Not `BaseException`, so that a spot interruption is never
        # recorded as a router fault.
        if getattr(ctx, FAULT_CAPABILITY_CLASS_ATTR, None) is not None:
            from crucible.fault_probe import FaultProbeFailure, classify_probe_failure

            raise FaultProbeFailure(classify_probe_failure(exc), exc) from exc
        raise
    usage = result.usage
    usd = float(usage.provider_cost_usd or 0.0)
    # Recorded before the cap check below, so that an overrun still lands in the manifest.
    ctx.record_llm_call(
        {
            "callsite_id": callsite_id,
            # The class the router was asked for, which is the override on a fault-injection run.
            "model_requested": asked,
            "model_served": result.model,
            # Whether resolution had already fallen past the group's primary. It says nothing about
            # the call itself: behind the router, the chain is walked at call time.
            "route_degraded": bool(route_is_degraded(route)),
            # Whether this call was served by a fallback (`alpha-engine-config-I10006`). Read as an
            # attribute, without a default: if krepis dropped the field, a default would record
            # `false` for ever.
            "fallback_used": bool(result.fallback_used),
            # Which deployment answered, or `None` when the router named none. Two deployments can
            # share one model id, so it cannot be derived from `model_served`.
            "served_deployment": result.served_deployment,
            "tokens_in": int(usage.input_tokens),
            "tokens_out": int(usage.output_tokens),
            "cache_read": int(usage.cache_read_tokens),
            "cache_write": int(usage.cache_create_tokens),
            "usd": usd,
        }
    )
    cap.record(usd, reserved_usd=reserved_usd, callsite_id=callsite_id)
    return result


# --------------------------------------------------------------------------
# The enumerator.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One place a model can be reached that the registry does not cover."""

    path: str
    lineno: int
    kind: str
    detail: str

    def describe(self) -> str:
        return f"{self.path}:{self.lineno}: {self.kind} — {self.detail}"


def audit_call_sites(root: Path, *, registry: dict[str, CallSite] | None = None) -> list[Finding]:
    """Every unregistered way to reach a model under ``root``, read from the code itself.

    ``unregistered_callsite``
        a :func:`call` whose ``callsite_id`` is missing, computed, or absent from the
        registry. An id a reader cannot resolve cannot be joined to spend either.

    ``adapter_bypass``
        another module importing a provider or router module.

    A file that does not parse is a finding too, or a syntax error would hide a call site.
    """
    known = load_registry() if registry is None else registry
    findings: list[Finding] = []
    for path in sorted(Path(root).rglob("*.py")):
        if any(part in {"__pycache__", ".venv", "build", "dist"} for part in path.parts):
            continue
        source = path.read_text(encoding="utf-8")
        display = str(path)
        try:
            tree = ast.parse(source, filename=display)
        except SyntaxError as exc:
            findings.append(
                Finding(display, exc.lineno or 0, "unparseable", f"cannot be audited: {exc.msg}")
            )
            continue
        is_adapter = path.resolve() == _ADAPTER_PATH
        findings.extend(_audit_module(tree, display, known, is_adapter=is_adapter))
    return findings


def _audit_module(
    tree: ast.Module, display: str, known: dict[str, CallSite], *, is_adapter: bool
) -> list[Finding]:
    findings: list[Finding] = []
    door_names: set[str] = set()
    module_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not is_adapter and _is_provider_module(alias.name):
                    findings.append(
                        Finding(
                            display,
                            node.lineno,
                            "adapter_bypass",
                            f"imports {alias.name!r}; every model call goes through "
                            "crucible.llm.call, which is where the cap and the registry are",
                        )
                    )
                if alias.name == "crucible.llm":
                    module_aliases.add(alias.asname or "crucible.llm")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if not is_adapter and _is_provider_module(module):
                findings.append(
                    Finding(
                        display,
                        node.lineno,
                        "adapter_bypass",
                        f"imports from {module!r}; every model call goes through "
                        "crucible.llm.call, which is where the cap and the registry are",
                    )
                )
            if module in ("crucible.llm", "llm"):
                for alias in node.names:
                    if alias.name == "call":
                        door_names.add(alias.asname or "call")
            if module == "crucible" and any(a.name == "llm" for a in node.names):
                module_aliases.update(a.asname or "llm" for a in node.names if a.name == "llm")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_door_call(
            node.func, door_names, module_aliases
        ):
            continue
        literal = _literal_callsite_id(node)
        if literal is None:
            findings.append(
                Finding(
                    display,
                    node.lineno,
                    "unregistered_callsite",
                    "reaches a model with no literal `callsite_id=`; an id a static reader "
                    "cannot resolve is an id the spend join cannot resolve either",
                )
            )
        elif literal not in known:
            findings.append(
                Finding(
                    display,
                    node.lineno,
                    "unregistered_callsite",
                    f"callsite_id {literal!r} is absent from {CALLSITE_REGISTRY_PATH.name}",
                )
            )
    return findings


def _is_provider_module(name: str) -> bool:
    return any(name == module or name.startswith(f"{module}.") for module in PROVIDER_MODULES)


def _is_door_call(func: ast.expr, door_names: set[str], module_aliases: set[str]) -> bool:
    if isinstance(func, ast.Name):
        return func.id in door_names
    if isinstance(func, ast.Attribute) and func.attr == "call":
        return _dotted(func.value) in module_aliases | {"crucible.llm"}
    return False


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _literal_callsite_id(node: ast.Call) -> str | None:
    for keyword in node.keywords:
        if keyword.arg != "callsite_id":
            continue
        if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            return keyword.value.value
        return None
    return None
