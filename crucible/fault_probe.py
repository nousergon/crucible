"""`crucible fault.probe`: the dispatched job that induces plan §10.7 fault 3, a failing LLM router
(`alpha-engine-config-I10343`).

**A JOB, not a test hook**, because §10.7 asks about the real dispatched path: `status: failed`
with the right reason, full telemetry and exactly one page. The job reaches the router once,
through the same door every LLM arm uses, and reports what happened.

**It cannot serve, and it cannot spend.** Its call site (`faults.router_probe` in
`crucible/llm_callsites.yaml`) uses the `chaos_probe` group, whose members name models their
hosts never answer for.

**The manifest records that the failure was arranged.** `--fault-capability-class` is REQUIRED
and lands on the manifest as `fault_capability_class`. `crucible.llm.call` reads the same
attribute, so any job can be pointed at a fault-injection class.

**A probe that SUCCEEDS raises**: a completion means the group has started serving, and every
later `induced` record would be evidence about nothing.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from crucible import llm
from crucible.runner import RunContext, classify_transient

__all__ = [
    "FAULT_PROBE_CALLSITE_ID",
    "FAULT_PROBE_JOB",
    "PROBE_OUTCOMES",
    "PROBE_OUTCOME_MARKER",
    "PROBE_OUTCOME_ROUTING_REFUSAL",
    "PROBE_OUTCOME_UPSTREAM_REFUSAL",
    "PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE",
    "FaultProbeFailure",
    "FaultProbeServedError",
    "classify_probe_failure",
    "fault_probe_handler",
    "probe_body",
    "probe_outcome_from_reason",
]

#: The registered job name. A constant, so its registration sites cannot drift.
FAULT_PROBE_JOB = "fault.probe"

#: The registered call site this job reaches the router through. `crucible.llm.audit_call_sites`
#: needs the literal at the call itself; everything else compares against this constant.
FAULT_PROBE_CALLSITE_ID = "faults.router_probe"

#: The one message the probe sends. Content-free, so nobody reuses this call site for real work.
PROBE_MESSAGES: tuple[dict[str, str], ...] = (
    {"role": "user", "content": "crucible fault-injection probe; no answer is expected"},
)


#: **The three ways this probe's one router call can end** (`alpha-engine-config-I10367`). Only the
#: second is evidence of fault 3.

#: **(i)** Nothing upstream was contacted: the capability class or group was refused, the edge
#: answered 401, or the connection never came up. The route is broken, which is a real finding and
#: not this fault.
PROBE_OUTCOME_ROUTING_REFUSAL = "routing_refusal"

#: **(ii)** An upstream answered with a 5xx, or was reached and then timed out. The ONLY honest
#: `induced` evidence for fault 3.
PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE = "upstream_transport_failure"

#: **(iii)** An upstream answered and refused with a 4xx: evidence about its request validator.
PROBE_OUTCOME_UPSTREAM_REFUSAL = "upstream_refusal"

#: The closed vocabulary. A fourth case is a PR that has to argue for it.
PROBE_OUTCOMES: tuple[str, ...] = (
    PROBE_OUTCOME_ROUTING_REFUSAL,
    PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE,
    PROBE_OUTCOME_UPSTREAM_REFUSAL,
)

#: How the outcome reaches a reader: a marker inside the manifest's `reason`, which
#: `crucible.faults` re-reads rather than trusting the operator. Not a manifest FIELD, because one
#: job would be its only user. `crucible.runner._reason_from` keeps it verbatim.
PROBE_OUTCOME_MARKER = "fault_probe_outcome="

#: Message substrings that mean no upstream ever answered, whatever HTTP status was reported.
#:
#: LiteLLM reports its own failure to CONNECT as an HTTP **500** (`OpenAIException - Connection
#: error.`). `crucible.runner.classify_transient` may treat that as `provider_5xx` for a retry; a
#: fault RECORD may not.
_NO_UPSTREAM_ANSWER_NEEDLES: tuple[str, ...] = (
    "connection error",
    "connection refused",
    "cannot connect",
    "name or service not known",
    "nodename nor servname",
    "max retries exceeded",
    "route_unconfigured",
    "connection timed out",
)

#: Exception type names that mean the connection never came up. Separate from
#: `TRANSIENT_CLASSIFIERS`, whose timeout row also holds `ReadTimeout`, which did reach an upstream.
_NO_UPSTREAM_ANSWER_TYPES: tuple[str, ...] = ("ConnectTimeout", "APIConnectionError")

#: Statuses the ROUTER EDGE answers with before the router process is consulted. They are 4xx, but
#: no upstream refused anything.
_EDGE_REFUSAL_STATUSES = frozenset({401, 403})


def classify_probe_failure(exc: BaseException) -> str:
    """Which of :data:`PROBE_OUTCOMES` ``exc`` is evidence of.

    The connection-level tests run FIRST, because a failure to reach an upstream can carry any
    status code. The fall-through is :data:`PROBE_OUTCOME_ROUTING_REFUSAL`, which is REFUSED for
    `induced`: an unfamiliar failure is not evidence of fault 3.
    """
    names = {type(exc).__name__, *(b.__name__ for b in type(exc).__mro__)}
    haystack = f"{type(exc).__name__}: {exc}".lower()
    status = getattr(exc, "status_code", None)

    if names & set(_NO_UPSTREAM_ANSWER_TYPES):
        return PROBE_OUTCOME_ROUTING_REFUSAL
    if any(needle in haystack for needle in _NO_UPSTREAM_ANSWER_NEEDLES):
        return PROBE_OUTCOME_ROUTING_REFUSAL
    if classify_transient(exc) == "provider_timeout":
        # A timeout that is NOT a connect timeout: the upstream was reached and stopped answering.
        return PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE
    if not isinstance(status, int):
        # No HTTP exchange happened: the call was refused before a client existed.
        return PROBE_OUTCOME_ROUTING_REFUSAL
    if status in _EDGE_REFUSAL_STATUSES:
        return PROBE_OUTCOME_ROUTING_REFUSAL
    if status >= 500:
        return PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE
    if 400 <= status < 500:
        return PROBE_OUTCOME_UPSTREAM_REFUSAL
    return PROBE_OUTCOME_ROUTING_REFUSAL


def probe_outcome_from_reason(reason: str) -> str | None:
    """The outcome a manifest `reason` records, or None when it carries no marker or an undeclared
    value.
    """
    _, marker, rest = reason.partition(PROBE_OUTCOME_MARKER)
    if not marker:
        return None
    candidate = rest.split(":", 1)[0].split()[0] if rest.split() else ""
    return candidate if candidate in PROBE_OUTCOMES else None


class FaultProbeFailure(RuntimeError):
    """The probe's router call failed, classified. Appends `str(cause)`, because the manifest
    `reason` is the only durable record of what the router said.
    """

    def __init__(self, outcome: str, cause: BaseException) -> None:
        if outcome not in PROBE_OUTCOMES:
            raise ValueError(
                f"{outcome!r} is not a declared fault-probe outcome. Declared: "
                f"{list(PROBE_OUTCOMES)}. A fourth case is a deliberate edit to "
                "PROBE_OUTCOMES, not a string a call site can invent — "
                "`crucible.faults` decides what may be filed `induced` from this "
                "vocabulary alone."
            )
        self.outcome = outcome
        self.cause = cause
        super().__init__(
            f"{PROBE_OUTCOME_MARKER}{outcome}: the fault-injection probe's router call "
            f"failed and was classified {outcome!r}. Underlying "
            f"{type(cause).__name__}: {cause}"
        )


class FaultProbeServedError(RuntimeError):
    """A fault-injection capability class returned a completion.

    The seam rests on a router group that NEVER serves. If one did, every later `induced` record
    would be about a fault that no longer exists, so this run fails and pages.
    """


def probe_body(ctx: RunContext, *, client_factory: Any = None) -> None:
    """Reach the router once, through the door, and refuse a completion.

    Separate from the handler so it can be tested without a CLI, a store or a provider.
    ``capability_class`` is read off the context, because the override belongs to how the RUN was
    launched. `crucible.llm.call` classifies a failure and raises :class:`FaultProbeFailure`, so
    there is no `try` here.
    """
    requested = ctx.fault_capability_class
    if requested is None:
        raise ValueError(
            f"{FAULT_PROBE_JOB} ran with no fault-injection capability class. This job "
            "exists only to induce plan §10.7 fault 3, so there is no default and no "
            "natural invocation: `--fault-capability-class` is required, and a context "
            "that reached this body without it did not come from the CLI."
        )
    result = llm.call(
        ctx,
        callsite_id="faults.router_probe",
        capability_class=requested,
        messages=[dict(message) for message in PROBE_MESSAGES],
        cap=llm.SpendCap(cap_usd=llm.DEFAULT_LLM_CAP_USD),
        estimate_usd=0.0,
        client_factory=client_factory,
    )
    raise FaultProbeServedError(
        f"capability class {requested!r} returned a completion (model "
        f"{getattr(result, 'model', '<unreported>')!r}). It is declared a FAULT-INJECTION "
        "target — a router group whose every member is contracted never to serve — so a "
        "completion means that contract is broken above this package and plan §10.7 fault "
        "3 no longer has a seam. Fix the group's purity in the model registry; do not "
        "relax this refusal, and do not file a fault record against this run."
    )


def fault_probe_handler(args: argparse.Namespace) -> int:
    """`crucible fault.probe --fault-capability-class <class>`.

    Writes nothing but its own manifest. Filing the fault record is `crucible fault.record`'s
    separate act, which re-reads this manifest. Always exits non-zero, by design.
    """
    from crucible.cli import _resolve_store
    from crucible.runner import invocation_discriminator, run_job

    store = _resolve_store(args)
    # `crucible.cli.main` already refused a bad value with exit 2. Validated again because tests and
    # other callers build a Namespace by hand.
    requested = llm.parse_fault_capability_class(args.fault_capability_class)
    ctx = run_job(
        FAULT_PROBE_JOB,
        probe_body,
        store=store,
        trading_day=args.trading_day,
        dry_run=bool(args.dry_run),
        run_mode=getattr(args, "run_mode", None),
        fault_capability_class=requested,
        # One manifest per INVOCATION: this job is on demand, so it can run several times a day.
        discriminator=invocation_discriminator,
        # The FIRST failure is the exercise. A retry in `attempts[]` is the signature of an ABSORBED
        # fault, which `crucible fault.record` would not accept as `induced`.
        transient_retry=False,
    )
    print(json.dumps({"run_id": ctx.run_id, "job": ctx.job}, indent=2))
    return 0
