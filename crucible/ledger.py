"""The fleet trial ledger: everything ever tried, in one append-only log (plan §9.1 row 2).

A Deflated Sharpe Ratio needs `n_trials` across **everything tried**; a per-run count is always
small and always flattering.

**One row per (slot, arm, cycle date).** :func:`append_trials` de-duplicates on those three
fields, so a replay does not inflate the count.

**Controls carry `control: true` and are counted separately**: a planted control is not a
hypothesis anyone tried.

**JSONL, appended by rewrite**, because S3 has no append. Nothing here rewrites or drops an
existing row, and every write is a strict extension of the file it replaces.

**The rewrite is a conditional write** (`alpha-engine-config-I12562`). An unconditional PUT would
silently drop another writer's trial, so :func:`append_trials` takes the version token BEFORE it
reads and writes with :meth:`Store.compare_and_swap`; on a lost race it re-reads and re-decides,
a bounded number of times, then raises.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from crucible.keys import ledger_key
from crucible.models import TrialRow
from crucible.store import PointerConflictError

if TYPE_CHECKING:
    from nousergon_lib.arena.engine import ArenaCycle
    from nousergon_lib.arena.window import ArmSeries

    from crucible.store import Store

__all__ = [
    "APPEND_ATTEMPTS",
    "LedgerAppendError",
    "append_trials",
    "n_selection_trials",
    "n_trials",
    "read_trials",
    "trial_rows",
]

#: How many times :func:`append_trials` retries after losing the conditional write. Each loss means
#: another append LANDED, so running out means contention no grading cadence produces, and it
#: raises.
APPEND_ATTEMPTS = 8


class LedgerAppendError(RuntimeError):
    """A write that would drop or rewrite an existing trial row."""


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return (row["slot"], row["arm_id"], row["as_of"])


def trial_rows(
    cycle: ArenaCycle,
    *,
    slot: str,
    as_of: str,
    run_id: str,
    control_ids: set[str],
    series_by_arm: dict[str, ArmSeries],
    arena_cycle_key: str,
) -> list[dict[str, Any]]:
    """One row per arm scored in ``cycle``.

    `n_dates_scored` is carried because a trial over two dates and one over forty are not equally
    informative.

    ``lineage`` is the slot's own provenance for the series this row counts, verbatim from
    :attr:`ArmSeries.lineage`. An OLDER row has no `lineage` key at all, which is distinct from
    `{}`, "this slot declares none".
    """
    written = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[dict[str, Any]] = []
    for arm_id in sorted(cycle.scored_arms):
        series = series_by_arm.get(arm_id)
        scores = dict(series.scores) if series is not None else {}
        rows.append(
            {
                "schema_version": "trial.v1",
                "slot": slot,
                "arm_id": arm_id,
                "as_of": as_of,
                "control": arm_id in control_ids,
                "active": arm_id in cycle.active_arms,
                "benchmark": cycle.benchmark,
                "n_dates_scored": len(scores),
                "first_date": min(scores) if scores else None,
                "last_date": max(scores) if scores else None,
                "mean_score_ratio": (sum(scores.values()) / len(scores)) if scores else None,
                "lineage": (
                    {k: list(v) for k, v in sorted(series.lineage.items())}
                    if series is not None
                    else {}
                ),
                "run_id": run_id,
                "arena_cycle_key": arena_cycle_key,
                "written_at_utc": written,
            }
        )
    # Validated against `crucible.models.TrialRow` only to catch a malformed CORE field here. The
    # model allows extra fields and the dicts returned are UNCHANGED, so the append-only guard
    # compares plain dicts.
    for row in rows:
        try:
            TrialRow.model_validate(row)
        except ValidationError as exc:
            raise ValueError(
                f"trial row for arm {row['arm_id']!r} does not conform: {exc}"
            ) from exc
    return rows


def read_trials(store: Store) -> list[dict[str, Any]]:
    """Every row in the ledger, in write order. An absent ledger is empty."""
    key = ledger_key()
    if not store.exists(key):
        return []
    lines = store.get_bytes(key).decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def append_trials(store: Store, rows: list[dict[str, Any]]) -> int:
    """Append rows the ledger does not already carry. Returns how many landed.

    Idempotent on (slot, arm_id, as_of), and atomic against concurrent writers: the write is a
    :meth:`Store.compare_and_swap` against the token read BEFORE the ledger body. A lost race is
    retried up to :data:`APPEND_ATTEMPTS` times, then raises :class:`LedgerAppendError`.
    """
    key = ledger_key()
    for _attempt in range(APPEND_ATTEMPTS):
        # The token is read FIRST, so a write conditioned on it can only land on the version the
        # body below was decided from. The other order could hand us ITS token for a writer that
        # landed in between, and our write would succeed over a row we never read.
        token = store.etag(key)
        existing = read_trials(store)
        seen = {_identity(row) for row in existing}
        fresh = [row for row in rows if _identity(row) not in seen]
        if not fresh:
            return 0
        # Append-only in substance: no row read above may be dropped, reordered or rewritten. This
        # re-read refuses a change it can SEE; the conditional write below closes the window it
        # cannot.
        current = read_trials(store)
        if current != existing:
            raise LedgerAppendError(
                f"the ledger changed between read and write: {len(current)} row(s) present "
                f"now, {len(existing)} when this call read it. Writing `existing + fresh` on "
                "top of that would drop or reorder whatever the concurrent writer just "
                "appended. Re-read the ledger and retry."
            )
        combined = existing + fresh
        payload = ("\n".join(json.dumps(row, sort_keys=True) for row in combined) + "\n").encode(
            "utf-8"
        )
        try:
            store.compare_and_swap(key, token, payload)
        except PointerConflictError:
            # A retry, not a swallow: another writer's append landed. The loop re-decides `fresh`
            # against it.
            continue
        return len(fresh)
    raise LedgerAppendError(
        f"lost the conditional write of {key!r} to a concurrent writer {APPEND_ATTEMPTS} "
        f"times in a row; {len(rows)} row(s) were NOT recorded. Each loss means another "
        "writer appended, so the ledger itself is intact — re-run this append."
    )


def n_trials(store: Store, *, slot: str | None = None, include_controls: bool = False) -> int:
    """The DSR multiplicity denominator: distinct (slot, arm) pairs ever tried. Distinct ARMS, not
    rows: an arm graded for forty cycles is one hypothesis. Controls are excluded unless asked
    for.
    """
    pairs = {
        (row["slot"], row["arm_id"])
        for row in read_trials(store)
        if (slot is None or row["slot"] == slot) and (include_controls or not row.get("control"))
    }
    return len(pairs)


def n_selection_trials(store: Store, *, slot: str | None = None) -> int:
    """The selection-correction denominator: the COMPLETE attempted family
    (`alpha-engine-config-I12563`).

    :func:`n_trials` counts what graded, which is the survivors. This is the union of distinct
    (slot, arm) pairs over the attempt registry, failed and unterminated attempts included, and
    the graded ledger, whose history predates the registry. Controls are excluded.
    """
    from crucible.attempts import read_attempts  # noqa: PLC0415 - keeps import graph one-way

    pairs = {
        (a.family, a.config_id)
        for a in read_attempts(store)
        if not a.control and (slot is None or a.family == slot)
    }
    pairs |= {
        (row["slot"], row["arm_id"])
        for row in read_trials(store)
        if not row.get("control") and (slot is None or row["slot"] == slot)
    }
    return len(pairs)
