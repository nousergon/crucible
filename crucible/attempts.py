"""Every attempted configuration, registered before it runs (`alpha-engine-config-I12563`).

The trial ledger (:mod:`crucible.ledger`) holds GRADED arm-cycles only. A configuration whose fit
raised or whose worker was killed never reaches it, so a selection correction over the ledger
alone would price only the survivors.

An **attempt** is one configuration of one family dispatched for one decision date. It has two
immutable events, each its own create-only object (:func:`crucible.keys.attempt_event_key`):

* ``dispatched``: written BEFORE the work starts, with the family and config identity, the data,
  code and recipe provenance, and the committed allocation;
* ``terminal``: written when the work ends, with the outcome, its reason, the actual cost and
  links to what it produced.

An attempt with no ``terminal`` event is **unterminated** (killed, or still running) and is
reported as such.

**The identity is deterministic**, a digest of (family, config, as_of), so a replay is the SAME
attempt. A replay that reaches a DIFFERENT terminal outcome raises :class:`AttemptConflictError`.

**Create-only, never read-modify-write**, so two workers cannot lose each other's events. An
attempt LINKS to an arena cycle through ``arena_cycle_key``; it is not one.

**Unknown is named, never guessed**: ``{"status": "unavailable", "reason": ...}``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from crucible.documents import load_store_document
from crucible.keys import ATTEMPTS_PREFIX, attempt_event_key
from crucible.store import ETAG_ABSENT, PointerConflictError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from crucible.store import Store

__all__ = [
    "ATTEMPT_SCHEMA",
    "DISPATCH_IMMUTABLE",
    "TERMINAL_IMMUTABLE",
    "OUTCOMES",
    "OUTCOME_EARLY_STOPPED",
    "OUTCOME_FAILED",
    "OUTCOME_KILLED",
    "OUTCOME_SUCCEEDED",
    "STATE_UNTERMINATED",
    "Attempt",
    "AttemptConflictError",
    "AttemptLifecycle",
    "attempt_id",
    "dispatch_attempt",
    "family_attempts",
    "n_attempts",
    "read_attempts",
    "terminate_attempt",
    "unavailable",
]

ATTEMPT_SCHEMA = "attempt_event.v1"

OUTCOME_SUCCEEDED = "succeeded"
OUTCOME_FAILED = "failed"
OUTCOME_EARLY_STOPPED = "early_stopped"
OUTCOME_KILLED = "killed"
OUTCOMES = (OUTCOME_SUCCEEDED, OUTCOME_FAILED, OUTCOME_EARLY_STOPPED, OUTCOME_KILLED)

#: Event fields a replay must reproduce exactly; only the writer's bookkeeping (`run_id`,
#: `written_at_utc`) may differ.
DISPATCH_IMMUTABLE = (
    "family",
    "config_id",
    "as_of",
    "control",
    "provenance",
    "committed_cost",
)
TERMINAL_IMMUTABLE = ("outcome", "reason", "actual_cost", "links")

#: The state of an attempt that was dispatched and never reported an end.
STATE_UNTERMINATED = "unterminated"


class AttemptConflictError(RuntimeError):
    """A second, DIFFERENT event for a phase that has already landed."""


def unavailable(reason: str) -> dict[str, str]:
    """The explicit marker for a value this process cannot measure."""
    return {"status": "unavailable", "reason": reason}


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def attempt_id(*, family: str, config_id: str, as_of: str) -> str:
    """The deterministic identity of one configuration attempted for one date. A digest, not a fresh
    ULID, or every replay would add a hypothesis.
    """
    for name, value in (("family", family), ("config_id", config_id), ("as_of", as_of)):
        if not value:
            raise ValueError(f"an attempt's {name} is required")
    canonical = json.dumps(
        {"family": family, "config_id": config_id, "as_of": as_of},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _create_once(
    store: Store, key: str, event: Mapping[str, object], *, same: tuple[str, ...]
) -> bool:
    """Create ``key`` with ``event``; True if this call wrote it. An existing object is accepted
    only when it agrees on the ``same`` fields, which is a replay; any disagreement raises.
    """
    payload = json.dumps(event, sort_keys=True).encode("utf-8")
    try:
        store.compare_and_swap(key, ETAG_ABSENT, payload)
    except PointerConflictError:
        prior = load_store_document(store, key)
        disagree = {f: (prior.get(f), event.get(f)) for f in same if prior.get(f) != event.get(f)}
        if disagree:
            raise AttemptConflictError(
                f"{key!r} already records a different event; this call would change "
                f"{sorted(disagree)} ({disagree}). An attempt's lifecycle events are "
                "immutable once written — a replay that reaches a different outcome is a "
                "finding to investigate, not a correction to apply."
            ) from None
        return False
    return True


def dispatch_attempt(
    store: Store,
    *,
    family: str,
    config_id: str,
    as_of: str,
    run_id: str,
    control: bool = False,
    provenance: Mapping[str, object] | None = None,
    committed_cost: Mapping[str, object] | None = None,
) -> str:
    """Record that ``config_id`` of ``family`` is about to run. Returns its id.

    Call it BEFORE the work: an attempt registered afterwards is registered only if it survived.
    Idempotent for the same (family, config, as_of).
    """
    aid = attempt_id(family=family, config_id=config_id, as_of=as_of)
    event = {
        "schema_version": ATTEMPT_SCHEMA,
        "phase": "dispatched",
        "attempt_id": aid,
        "family": family,
        "config_id": config_id,
        "as_of": as_of,
        "control": bool(control),
        "provenance": dict(provenance) if provenance is not None else {},
        "committed_cost": (
            dict(committed_cost)
            if committed_cost is not None
            else unavailable("no allocation is declared for this attempt")
        ),
        "run_id": run_id,
        "written_at_utc": _utc_now(),
    }
    _create_once(
        store,
        attempt_event_key(aid, "dispatched"),
        event,
        same=DISPATCH_IMMUTABLE,
    )
    return aid


def terminate_attempt(
    store: Store,
    aid: str,
    *,
    outcome: str,
    reason: str,
    run_id: str,
    actual_cost: Mapping[str, object] | None = None,
    links: Mapping[str, object] | None = None,
) -> bool:
    """Record how attempt ``aid`` ended. True if this call wrote the event. Refuses an attempt that
    was never dispatched.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"an attempt's outcome is one of {OUTCOMES}, not {outcome!r}")
    if not reason:
        raise ValueError("an attempt's terminal event carries a reason")
    if not store.exists(attempt_event_key(aid, "dispatched")):
        raise AttemptConflictError(
            f"attempt {aid} has no dispatched event; register it with dispatch_attempt "
            "before the work starts, not after it ends"
        )
    event = {
        "schema_version": ATTEMPT_SCHEMA,
        "phase": "terminal",
        "attempt_id": aid,
        "outcome": outcome,
        "reason": reason,
        "actual_cost": (
            dict(actual_cost)
            if actual_cost is not None
            else unavailable("this process did not measure the attempt's cost")
        ),
        "links": dict(links) if links is not None else {},
        "run_id": run_id,
        "written_at_utc": _utc_now(),
    }
    return _create_once(store, attempt_event_key(aid, "terminal"), event, same=TERMINAL_IMMUTABLE)


@dataclass(frozen=True)
class Attempt:
    """One attempt, folded from its events."""

    attempt_id: str
    dispatched: dict[str, object]
    terminal: dict[str, object] | None = field(default=None)

    @property
    def family(self) -> str:
        return str(self.dispatched["family"])

    @property
    def config_id(self) -> str:
        return str(self.dispatched["config_id"])

    @property
    def control(self) -> bool:
        return bool(self.dispatched.get("control"))

    @property
    def state(self) -> str:
        """The terminal outcome, or :data:`STATE_UNTERMINATED`."""
        if self.terminal is None:
            return STATE_UNTERMINATED
        return str(self.terminal["outcome"])


def read_attempts(store: Store) -> list[Attempt]:
    """Every attempt in the store, ordered by id, unterminated ones included. A terminal event with
    no dispatched one is refused.
    """
    events: dict[str, dict[str, dict[str, object]]] = {}
    for key in store.list_keys(ATTEMPTS_PREFIX):
        rest = key[len(ATTEMPTS_PREFIX) :]
        aid, _, leaf = rest.partition("/")
        phase = leaf.removesuffix(".json")
        if phase not in ("dispatched", "terminal") or key != attempt_event_key(aid, phase):
            raise ValueError(f"{key!r} is not an attempt event key")
        events.setdefault(aid, {})[phase] = load_store_document(store, key)
    out: list[Attempt] = []
    for aid in sorted(events):
        phases = events[aid]
        if "dispatched" not in phases:
            raise ValueError(
                f"attempt {aid} has a terminal event and no dispatched event; the family "
                "and config it ended cannot be counted"
            )
        out.append(Attempt(aid, phases["dispatched"], phases.get("terminal")))
    return out


def family_attempts(store: Store, family: str, *, include_controls: bool = False) -> list[Attempt]:
    """The COMPLETE declared family a selection correction consumes: every attempt dispatched for
    ``family``, whatever its outcome.
    """
    return [
        a
        for a in read_attempts(store)
        if a.family == family and (include_controls or not a.control)
    ]


def n_attempts(store: Store, *, family: str | None = None, include_controls: bool = False) -> int:
    """Distinct configurations ATTEMPTED: distinct (family, config), so one attempted on forty dates
    counts once, as in :func:`crucible.ledger.n_trials`. Controls are excluded unless asked for.
    """
    return len(
        {
            (a.family, a.config_id)
            for a in read_attempts(store)
            if (family is None or a.family == family) and (include_controls or not a.control)
        }
    )


class AttemptLifecycle:
    """The attempts one job dispatched, so it can end all of them in one place: :meth:`succeed` on
    the way out, :meth:`end_open` from an exception handler. Whatever a job never ends stays
    unterminated in the store.
    """

    def __init__(self, store: Store, *, family: str, as_of: str, run_id: str) -> None:
        self.store = store
        self.family = family
        self.as_of = as_of
        self.run_id = run_id
        self._open: dict[str, str] = {}

    @property
    def open_attempts(self) -> dict[str, str]:
        """config_id -> attempt_id for every attempt not yet ended here."""
        return dict(self._open)

    def dispatch(
        self,
        config_ids: Iterable[str],
        *,
        control_ids: Iterable[str] = (),
        provenance: Mapping[str, object] | None = None,
        committed_cost: Mapping[str, object] | None = None,
    ) -> dict[str, str]:
        controls = set(control_ids)
        for config_id in sorted(set(config_ids)):
            if config_id in self._open:
                continue
            self._open[config_id] = dispatch_attempt(
                self.store,
                family=self.family,
                config_id=config_id,
                as_of=self.as_of,
                run_id=self.run_id,
                control=config_id in controls,
                provenance=provenance,
                committed_cost=committed_cost,
            )
        return self.open_attempts

    def _end(self, config_id: str, outcome: str, reason: str, links: Mapping[str, object]) -> None:
        aid = self._open.pop(config_id)
        terminate_attempt(
            self.store,
            aid,
            outcome=outcome,
            reason=reason,
            run_id=self.run_id,
            # Named unavailable, not guessed. The job's timings are on its run manifest, and a
            # number here would make a replay's bytes differ.
            actual_cost=unavailable(
                "per-attempt cost is not metered; the job's timings are on the run "
                "manifest this event's run_id names"
            ),
            links=links,
        )

    def succeed(self, reason: str, *, links: Mapping[str, object] | None = None) -> None:
        for config_id in sorted(self._open):
            self._end(config_id, OUTCOME_SUCCEEDED, reason, links or {})

    def end_open(self, outcome: str, reason: str) -> None:
        """End every attempt still open with ``outcome``. Never raises over the cause: an attempt
        whose end could not be recorded stays unterminated.
        """
        for config_id in sorted(self._open):
            try:
                self._end(config_id, outcome, reason, {})
            except Exception:  # noqa: BLE001 - see docstring: the original error wins
                self._open.pop(config_id, None)
