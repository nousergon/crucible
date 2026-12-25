"""The fourteen-state classifier. Total, with no fall-through (`observability-policy.md` §8.3; plan
§9.2).

Every component registered in `components.yaml` resolves to exactly one state. One the classifier
cannot place renders `UNREPORTED`, which is loud. **There is no `else: HEALTHY` and no fifteenth
state**: absence of evidence is never green.

**`DISABLED`, `DEPRECATED` and `RETIRED` are read from the registry**, never inferred from
silence, which looks the same as a broken job.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NotRequired, TypedDict, cast

from crucible.calendar import resolve_trading_day
from crucible.components import Component

__all__ = ["NOT_YET_DUE_STATES", "STATES", "Classification", "classify", "not_yet_due"]

#: The closed vocabulary, in §8.3's order.
STATES: tuple[str, ...] = (
    "HEALTHY",
    "RUNNING",
    "DEGRADED",
    "FAILED",
    "STALLED",
    "MISSED",
    "NEVER_RAN",
    "DISABLED",
    "DEPRECATED",
    "RETIRED",
    "ABSENT",
    "UNREGISTERED",
    "UNREPORTED",
    "ARMED",
)

#: The states that are SCHEDULE PHASE rather than a reading: `RUNNING` is "the deadline has not
#: passed", `ARMED` is "on-demand, silence claims nothing". A row entering one of them has not
#: changed.
NOT_YET_DUE_STATES: tuple[str, ...] = ("RUNNING", "ARMED")


class _Metric(TypedDict):
    name: NotRequired[str]
    status: NotRequired[str]


class _Manifest(TypedDict):
    status: NotRequired[str]
    run_id: NotRequired[str]
    trading_day: NotRequired[str]
    attempts: NotRequired[list[object]]
    reason: NotRequired[str | None]
    metrics: NotRequired[list[_Metric]]


def not_yet_due(*component_states: str | None) -> bool:
    """True when any of the given classifier states is not yet due.

    The ONE predicate every board-to-board comparison uses (`crucible.board.board_delta`,
    `crucible.morning`). `None` is never not-yet-due: an unknown is counted, never excused.
    """
    return any(state in NOT_YET_DUE_STATES for state in component_states)


@dataclass(frozen=True)
class Classification:
    """A state plus why: what is broken, who owns it and what happens next (§8.3)."""

    component: str
    state: str
    reason: str
    trading_day: str | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(
                f"{self.state!r} is not in the closed vocabulary {STATES}. A fifteenth "
                "state is the fall-through §8.3 exists to remove."
            )
        if not self.reason.strip():
            raise ValueError(f"{self.component} classified {self.state} with no reason")


def classify(
    component: Component,
    manifest: Mapping[str, object] | None,
    *,
    now: dt.datetime,
    history: bool = True,
    unreadable: str | None = None,
) -> Classification:
    """Place one component in exactly one state.

    ``manifest`` is the component's manifest for the current trading day, or None. ``unreadable``
    is set instead when one EXISTS and could not be read, naming the key: that is a producer we
    cannot trust, not "no run today". ``history`` says whether the component has ever produced a
    manifest, which is the difference between `MISSED` and `NEVER_RAN`.

    The branch order is load-bearing: declared lifecycle, because a DISABLED component has no
    deadline; then unreadable, which outranks both evidence and absence; then evidence; then
    absence; then `UNREPORTED` for everything left.
    """
    # 1. Declared dispositions. Read, never inferred.
    if component.lifecycle == "DISABLED":
        return Classification(
            component.name,
            "DISABLED",
            "declared DISABLED in components.yaml — a decision, not a defect. Its "
            "deadline is deliberately not evaluated.",
        )
    if component.lifecycle == "RETIRED":
        return Classification(
            component.name,
            "RETIRED",
            "declared RETIRED in components.yaml — removed on purpose; the row persists "
            "so the absence is stated rather than silent.",
        )

    # 2. An artifact exists and we could not read it. Ahead of every evidence and absence branch:
    #   something was filed and we do not know what it says.
    if unreadable:
        return Classification(
            component.name,
            "UNREPORTED",
            f"a manifest for this trading day exists and could not be read: {unreadable}. "
            "Distinct from MISSED: something was filed, so the failure is in the "
            "artifact or in our access to it, not in the trigger.",
        )

    # 3. Evidence. A manifest exists, so the run's own record decides.
    if manifest is not None:
        # JSON boundary: the manifest is parsed but not schema-validated; these are the fields
        # classify reads.
        typed_manifest = cast(_Manifest, manifest)
        status = typed_manifest.get("status")
        run_id = typed_manifest.get("run_id")
        day = typed_manifest.get("trading_day")
        retried = len(typed_manifest.get("attempts", [])) > 1
        if status == "failed":
            return Classification(
                component.name,
                "FAILED",
                f"ran and ended failed: {typed_manifest.get('reason') or '(no reason recorded)'}",
                trading_day=day,
                run_id=run_id,
            )
        if status == "ok":
            note = " after one transient-class retry" if retried else ""
            # The run's exit status is not the whole story: a run can succeed while its metrics
            # carry no value, and that must not render HEALTHY.
            metrics = typed_manifest.get("metrics") or []
            unreported_metrics = [
                m.get("name", "?") for m in metrics if m.get("status") == "UNREPORTED"
            ]
            # A `status: ok` manifest can also carry a metric whose OWN status is `BREACH`, which
            # must not render HEALTHY either.
            breached_metrics = [m.get("name", "?") for m in metrics if m.get("status") == "BREACH"]
            if metrics and len(unreported_metrics) == len(metrics):
                # Total blindness: the run reports OK and none of its metrics carries a value.
                # UNREPORTED, never green. `drift_metrics` refuses this at the producer; this is the
                # backstop for every other component.
                return Classification(
                    component.name,
                    "UNREPORTED",
                    f"ran and ended ok, but all {len(metrics)} of its declared "
                    f"metric(s) carry no value ({', '.join(unreported_metrics)}). A "
                    "run that measured nothing is not evidence of health, whatever "
                    "its own exit status claims.",
                    trading_day=day,
                    run_id=run_id,
                )
            if breached_metrics or unreported_metrics:
                # Partial blindness, a breached ceiling, or both: something was measured, but this
                # is not a clean HEALTHY.
                clauses: list[str] = []
                if breached_metrics:
                    clauses.append(
                        f"{len(breached_metrics)} declared metric(s) breached their "
                        f"ceiling ({', '.join(breached_metrics)})"
                    )
                if unreported_metrics:
                    clauses.append(
                        f"{len(unreported_metrics)} of its {len(metrics)} declared "
                        f"metric(s) carry no value ({', '.join(unreported_metrics)})"
                    )
                return Classification(
                    component.name,
                    "DEGRADED",
                    f"ran inside its declared window and ended ok{note}, but "
                    + "; and ".join(clauses)
                    + ".",
                    trading_day=day,
                    run_id=run_id,
                )
            return Classification(
                component.name,
                "HEALTHY",
                f"ran inside its declared window and ended ok{note}.",
                trading_day=day,
                run_id=run_id,
            )
        # A status outside the closed set comes from a producer we cannot trust. UNREPORTED, not a
        # guess.
        return Classification(
            component.name,
            "UNREPORTED",
            f"manifest carries status {status!r}, which is outside the schema's closed "
            "set. The producer is not conformant, so its outcome is unknown — and "
            "unknown renders as a finding, never as green.",
            trading_day=day,
            run_id=run_id,
        )

    # 4. No manifest. The four absence branches, each distinct on the surface.
    if not component.scheduled:
        # An on-demand job's silence is not a fact about the system. It is ARMED when the CLI's job
        # table contains it.
        return Classification(
            component.name,
            "ARMED",
            "on-demand (schedule: null); its trigger is the CLI job table, which still "
            "carries it. Silence here carries no claim of a recent run.",
        )

    assert component.deadline is not None  # Component.__post_init__ guarantees it
    trading_day = resolve_trading_day(now)
    due = component.deadline.due_at(trading_day)
    if now < due:
        return Classification(
            component.name,
            "RUNNING" if history else "NEVER_RAN",
            (
                f"scheduled, deadline {component.deadline.describe(trading_day)} has not "
                f"passed ({due.strftime('%Y-%m-%dT%H:%M:%SZ')}); no manifest yet."
            )
            if history
            else (
                "registered and in service with no run in its history. It has never "
                "executed, so its first failure is still ahead of it."
            ),
            trading_day=trading_day.isoformat(),
        )
    if not history:
        return Classification(
            component.name,
            "NEVER_RAN",
            "registered and in service, no run in its history, and its deadline has "
            "passed. Distinct from MISSED: a component that has never executed has "
            "never been tested.",
            trading_day=trading_day.isoformat(),
        )
    return Classification(
        component.name,
        "MISSED",
        f"its schedule fired or should have and no run started; deadline "
        f"{component.deadline.describe(trading_day)} passed at "
        f"{due.strftime('%Y-%m-%dT%H:%M:%SZ')}. The failure is upstream of the "
        "component, in the trigger.",
        trading_day=trading_day.isoformat(),
    )
