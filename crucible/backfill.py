"""`crucible experiment.backfill --slot --arm --from --to`: one arm's history
(`alpha-engine-config-I10696`).

**Why it exists.** A stacked M arm reads `predictions[<base>]` on EVERY row of its training
window and is refused until the base has produced for every session. The weekly arc produces ONE
session a week, so it could never get there from the schedule alone.

**It is evidence, not leakage.** Each session comes from the SAME per-arm fitting path
`experiment.run` uses, through ``produce`` (`crucible.slots.history_producer`), and sees nothing
after that session. This module holds no fitting code, and `experiment.grade` scores a backfilled
session like any other.

**It produces, and it serves nothing**: the champion pointer is neither resolved nor required, or
no challenger could ever build a track record.

**In region, or it refuses**, with `crucible data.heal`'s guard, allowance and override
(`crucible.data.heal.in_region`, :data:`~crucible.data.heal.LAPTOP_SESSION_ALLOWANCE`).

**One manifest for the whole range**, keyed to ``--to``. The per-session telemetry lands on it.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any, Protocol

from crucible.data.heal import (
    LAPTOP_SESSION_ALLOWANCE,
    NotInRegionError,
    in_region,
    sessions_in_range,
)
from crucible.keys import arm_predictions_key, backfill_key, cross_section_key, shadow_key
from crucible.runner import rebind_trading_day
from crucible.slots.inputs import BasePredictionsUnavailableError, SlotUnservableError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from crucible.runner import RunContext

__all__ = [
    "BackfillProducedNothingError",
    "SESSION_REFUSALS",
    "UnknownArmError",
    "NotInRegionError",
    "arm_id_for",
    "assert_in_region",
    "run_backfill",
]


class UnknownArmError(KeyError):
    """The named arm is not registered in the slot, so there is nothing to backfill."""


class BackfillProducedNothingError(RuntimeError):
    """Every session in the range refused, so the range was not backfilled."""


#: The per-session refusals a backfill RECORDS and continues past, exhaustively. Both mean this
#: arm's declared inputs do not exist for THIS session yet, as in the early part of a range that
#: starts before a base's history.
#:
#: Not here, on purpose: `TrainingIntegrityError`, a defective feature layer, a non-finite
#: prediction. Those mean the inputs are compromised and fail the whole job.
#:
#: Each refused session is a `rows_rejected` row on the manifest, with the full reason in the
#: `backfill.v1` document. A range that refuses ENTIRELY raises
#: :class:`BackfillProducedNothingError`.
SESSION_REFUSALS: tuple[type[BaseException], ...] = (
    SlotUnservableError,
    BasePredictionsUnavailableError,
)

#: `record_rejected` RAISES over the schema's length, so the row carries the session and the
#: exception class; the prose reason is in the result document.
_REJECTED_REASON = "{session}: {kind} — this arm's declared inputs are not satisfiable yet"


class _Produce(Protocol):
    def __call__(self, ctx: Any, *, settings: Any, **kwargs: Any) -> dict[str, Any]: ...


def arm_id_for(specs: Sequence[Any], *, slot: str, arm: str) -> str:
    """The registered id of ``arm``, or a refusal naming what the slot carries.

    Resolved ONCE, before any session runs, because the per-session keys are built from it.
    Public because `--dry-run` resolves the arm through it too.
    """
    for spec in specs:
        if spec.name == arm:
            return str(spec.arm_id)
    raise UnknownArmError(
        f"no arm named {arm!r} is registered in slot {slot!r}; the slot registered "
        f"{sorted(s.name for s in specs)}. Backfilling nothing and exiting 0 would be "
        "indistinguishable from backfilling a range that was already complete."
    )


def _session_keys(arm_id: str, session: str) -> tuple[str, str, str]:
    """The three artifacts one produced session leaves behind. All three: the stacked arm reads the
    first and `experiment.grade` the other two, so a session holding only one is not done.
    """
    return (
        arm_predictions_key(arm_id, session),
        shadow_key(arm_id, session),
        cross_section_key(arm_id, session),
    )


def assert_in_region(
    sessions: Sequence[dt.date],
    *,
    slot: str,
    arm: str,
    start: dt.date,
    end: dt.date,
    i_am_in_region: bool = False,
) -> tuple[bool, str]:
    """``(on_ec2, evidence)``, or :class:`NotInRegionError` for a laptop range. Called by the job
    AND by ``--dry-run``.
    """
    on_ec2, evidence = in_region()
    if len(sessions) > LAPTOP_SESSION_ALLOWANCE and not on_ec2 and not i_am_in_region:
        raise NotInRegionError(
            f"refusing to backfill {len(sessions)} session(s) ({start}..{end}) of "
            f"{slot}:{arm} from this host: {evidence}. Each session is a full "
            "point-in-time fit against the store, so the range is dominated by S3 "
            "round-trip latency the same way a heal is. Run it in region:\n"
            f"    crucible experiment.backfill --slot {slot} --arm {arm} "
            f"--from {start} --to {end} --run-mode replay\n"
            f"Ranges of up to {LAPTOP_SESSION_ALLOWANCE} sessions are allowed locally "
            "as a diagnostic. `--i-am-in-region` overrides this and nothing else does."
        )
    return on_ec2, evidence


def run_backfill(
    ctx: RunContext,
    *,
    produce: _Produce,
    specs: Sequence[Any],
    settings: Any,
    slot: str,
    arm: str,
    start: dt.date,
    end: dt.date,
    force: bool = False,
    i_am_in_region: bool = False,
    rehearsal: bool = False,
) -> dict[str, Any]:
    """Produce ``arm`` for every NYSE session in ``[start, end]``. Idempotent.

    ``produce`` is the slot's per-session HISTORY producer
    (:func:`crucible.slots.history_producer`), passed in so this job cannot become a second
    fitting path. **Never the slot's ``produce``**: that is a serving cycle, which refuses when
    the champion produced nothing, as it always does while a challenger is backfilled
    (`alpha-engine-config-I11005`).

    ``rehearsal`` is set by `--dry-run`, whose store RECORDS writes instead of performing them.
    It changes one thing: the in-region guard is REPORTED in the returned `in_region_verdict`
    instead of raised, because a laptop rehearsal of an in-region dispatch is normal. Every other
    refusal still raises.
    """
    sessions = sessions_in_range(start, end)
    if not sessions:
        raise ValueError(
            f"the range {start}..{end} contains no NYSE sessions; there is nothing to "
            "backfill, and a backfill that reported success over an empty range would "
            "be a no-op wearing a completed job's clothes"
        )
    arm_id = arm_id_for(specs, slot=slot, arm=arm)

    try:
        _on_ec2, evidence = assert_in_region(
            sessions, slot=slot, arm=arm, start=start, end=end, i_am_in_region=i_am_in_region
        )
        in_region_verdict = f"would proceed on this host ({evidence})"
    except NotInRegionError as exc:
        if not rehearsal:
            raise
        evidence = str(exc)
        in_region_verdict = f"WOULD REFUSE on this host — {exc}"

    produced: list[str] = []
    already: list[str] = []
    refused: list[dict[str, str]] = []
    for day in sessions:
        session = day.isoformat()
        if not force and all(ctx.store.exists(k) for k in _session_keys(arm_id, session)):
            already.append(session)
            continue
        try:
            produce(rebind_trading_day(ctx, day), settings=settings, arm_name=arm)
        except SESSION_REFUSALS as exc:
            # A record, not a swallow: see SESSION_REFUSALS.
            refused.append({"session": session, "reason": str(exc)})
            ctx.record_rejected(
                _REJECTED_REASON.format(session=session, kind=type(exc).__name__), 1
            )
            continue
        produced.append(session)

    if not produced and not already:
        raise BackfillProducedNothingError(
            f"every one of the {len(sessions)} session(s) in {start}..{end} refused for "
            f"{slot}:{arm}: first {refused[0]['session'] if refused else '<none>'}. A "
            "backfill that produced nothing did not have nothing to do — the range is "
            "still missing. First reason: "
            f"{refused[0]['reason'] if refused else '<none>'}"
        )

    ctx.record_rows(rows_in=len(sessions), rows_out=len(produced) + len(already))
    ctx.record_metric(
        {
            "name": "sessions_backfilled",
            "module": "crucible.backfill",
            "metric_type": "repair",
            "value": float(len(produced)),
            "unit": "sessions",
            "n_floor": 1,
            "status": "OK",
            "status_reason": (
                f"{slot}:{arm} ({arm_id}): {len(produced)} session(s) produced over "
                f"{start}..{end}, {len(already)} already present, {len(refused)} "
                f"refused. Host: {evidence}."
            ),
            "source_path": f"predictions/{arm_id}/*.json ({start}..{end})",
            "last_updated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    result = {
        "schema_version": "backfill.v1",
        "slot": slot,
        "arm": arm,
        "arm_id": arm_id,
        "from": start.isoformat(),
        "to": end.isoformat(),
        "host": evidence,
        "in_region_verdict": in_region_verdict,
        "forced": bool(force),
        "sessions": [d.isoformat() for d in sessions],
        "produced": produced,
        "already_present": already,
        "refused": refused,
    }
    ctx.record_output(
        backfill_key(ctx.trading_day.isoformat(), ctx.run_id),
        json.dumps(result, indent=2, sort_keys=True).encode("utf-8"),
        schema_version="backfill.v1",
    )
    return result
