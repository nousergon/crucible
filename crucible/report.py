"""`crucible report`: the five-row attribution table, and nothing else (plan §2 row 5, §4.5).

    report/{trading_day}/attribution.json

One row per layer the verdict passes through: data coverage, the R slot's signal, the M
slot's prediction, the S slot's portfolio alpha, and execution shortfall. Each is a
`krepis.metrics.MetricRecord`.

**A row is never absent and never zero-by-default.** A layer that has not run carries one
of `MetricRecord`'s ``N/A-*`` states and a ``status_reason`` naming the missing artifact.

**Every row declares its own window** (``window_trading_days``, ``window_start``,
``window_end``), because the layers settle at different rates. The header's window is row
1's.

**The reducer computes nothing a producer already computes.** Coverage comes from
`data.daily`'s own MetricRecords and the slot rows from the arena's verdicts.

The R and M rows are a rank IC from the settled cross-sections of `shadow.v2`
(`alpha-engine-config-I9778`). The S row is realized excess return, because portfolio alpha
is a claim about return and not a ranking.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import dataclass
from typing import TypedDict, cast

from krepis.metrics import MetricRecord, MetricTypeLiteral, StatusLiteral, derive_status
from pydantic import ValidationError

from crucible.aggregation import MemberRow, member_dicts, worst_member
from crucible.calendar import previous_trading_day
from crucible.data.daily import COVERAGE_FLOOR_RATIO
from crucible.documents import load_store_document
from crucible.execution import (
    DECISION_PRICE_BASIS,
    EXECUTION_N_FLOOR,
    EXECUTION_SHORTFALL_SCHEMA_VERSION,
    TRADER_EXECUTION_SHORTFALL_PREFIX,
    reduce_execution_window,
    weighted_shortfall_ci,
)
from crucible.keys import arena_cycle_key, attribution_key, champion_key, experiments_prefix
from crucible.manifest import manifest_key
from crucible.models import ArenaCycleDocument, ChampionPointerDocument
from crucible.slots.cycle import MIN_ACTIVE_ARMS_FINDING_METRIC
from crucible.slots.grading import CROSS_SECTION_MIN_NAMES, RankICSkip, spearman_ic
from crucible.store import Store

__all__ = [
    "ATTRIBUTION_SCHEMA_VERSION",
    "GRADE_RANK",
    "ROWS",
    "REPORT_WINDOW_TRADING_DAYS",
    "SLOT_WINDOW_TRADING_DAYS",
    "RowSpec",
    "attribution_grade",
    "attribution_key",
    "attribution_members",
    "build_attribution",
    "rows_complete_metric",
]

ATTRIBUTION_SCHEMA_VERSION = "attribution.v1"

#: The DATA-FRESHNESS window, in TRADING days (§4.12), for row 1 only. The report is weekly:
#: a shorter window would leave sessions no report looked at, a longer one would hide a dead
#: day.
REPORT_WINDOW_TRADING_DAYS = 5

#: The window the SLOT rows are graded over: twelve trading weeks.
#:
#: Not five sessions, because verdicts settle on a 21-trading-day horizon and none of the last
#: five could have. Not the champion's whole history, because then no regime ever leaves its
#: score. :data:`SLOT_N_FLOOR` weekly decision dates are 30 trading days, doubled so that a
#: missed cycle does not drop the row below its floor.
SLOT_WINDOW_TRADING_DAYS = 60

#: Settled decision dates a slot row needs before its value counts as a measurement. Below
#: half of it the row is ``N/A-LOW-N``; between half and the floor it is WATCH.
SLOT_N_FLOOR = 6

#: Bootstrap resamples behind every confidence interval here, and a fixed seed so that a
#: replay gives the same interval.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260901

#: Settled decision DATES a rank-IC row needs. Its own name because it counts something else
#: than :data:`SLOT_N_FLOOR`: dates that cleared
#: :data:`~crucible.slots.grading.CROSS_SECTION_MIN_NAMES`.
RANK_IC_N_FLOOR = SLOT_N_FLOOR


#: The rank each row's status is reduced under, HIGHER IS WORSE
#: (`alpha-engine-config-I10417`). Every `N/A-*` ranks WORSE than `RED`: "we could not verify
#: this layer" must never look better than "it failed". `worst_member` refuses a status that
#: is not here.
GRADE_RANK: dict[str, int] = {
    "GREEN": 0,
    "WATCH": 1,
    "RED": 2,
    "N/A-NOT-IMPL": 3,
    "N/A-NOT-RUN": 3,
    "N/A-LOW-N": 3,
    "N/A-MISSING-INPUT": 3,
}


@dataclass(frozen=True)
class RowSpec:
    """One row of the §4.5 table: what it answers, and where it reads."""

    name: str
    module: str
    unit: str
    metric_type: MetricTypeLiteral
    #: The arena slot whose champion this row grades, or None for the data and trader rows.
    slot: str | None
    #: True for R and M: a Spearman rank IC, not a realized excess return.
    rank_ic: bool = False


class AttributionDocument(TypedDict):
    schema_version: str
    trading_day: str
    generated_utc: str
    run_id: str
    window_scope: str
    window_trading_days: int
    window_sessions: list[str]
    rows: list[dict[str, object]]
    members: list[dict[str, object]]
    grade: str
    grade_reason: str


#: The five rows, frozen and ordered.
ROWS: tuple[RowSpec, ...] = (
    RowSpec(
        name="data_coverage_ratio",
        module="crucible.data",
        unit="ratio",
        metric_type="ratio",
        slot=None,
    ),
    RowSpec(
        name="signal_rank_ic_r",
        module="crucible.slots.research",
        unit="ic",
        metric_type="ic",
        slot="r",
        rank_ic=True,
    ),
    RowSpec(
        name="prediction_rank_ic_m",
        module="crucible.slots.model",
        unit="ic",
        metric_type="ic",
        slot="m",
        rank_ic=True,
    ),
    RowSpec(
        name="portfolio_excess_return_s_ratio",
        module="crucible.slots.strategy",
        unit="ratio",
        metric_type="ratio",
        slot="s",
    ),
    RowSpec(
        name="execution_shortfall_bps",
        module="crucible_trader.execution_shortfall",
        unit="bps",
        metric_type="ratio",
        slot=None,
    ),
)


def attribution_members(rows: list[dict[str, object]]) -> list[MemberRow]:
    """The five attribution rows as members, with the row's own `name` as ``id``
    (`alpha-engine-config-I10417`).
    """
    return [
        MemberRow(id=str(r["name"]), value=r.get("value"), status=str(r["status"])) for r in rows
    ]


def attribution_grade(rows: list[dict[str, object]]) -> tuple[str, str]:
    """The table's headline grade, and why: never greener than the worst row
    (`alpha-engine-config-I10417`).

    Callers run this again over the artifact's `rows` instead of trusting its `grade` field.
    """
    members = attribution_members(rows)
    worst = worst_member(members, rank=GRADE_RANK)
    grade = "UNVERIFIED" if worst.status.startswith("N/A") else worst.status
    reason = f"worst row: {worst.id} ({worst.status})"
    return grade, reason


def build_attribution(
    store: Store,
    *,
    trading_day: dt.date,
    now: dt.datetime,
    run_id: str,
) -> tuple[AttributionDocument, list[str]]:
    """Reduce the store into the five-row table. Returns (document, sources).

    ``sources`` is every artifact key read, which the caller records as manifest inputs.
    """
    sessions = _window(trading_day)
    sources: list[str] = []
    rows: list[dict[str, object]] = []

    for spec in ROWS:
        if spec.slot is None and spec.name == "data_coverage_ratio":
            row = _coverage_row(store, spec, sessions=sessions, now=now, sources=sources)
        elif spec.rank_ic:
            row = _rank_ic_row(store, spec, trading_day=trading_day, now=now, sources=sources)
        elif spec.slot is not None:
            row = _slot_row(store, spec, trading_day=trading_day, now=now, sources=sources)
        else:
            row = _execution_row(store, spec, trading_day=trading_day, now=now, sources=sources)
        rows.append(row)

    if len(rows) != len(ROWS):
        raise AssertionError(
            f"the attribution table produced {len(rows)} rows against {len(ROWS)} declared. "
            "A report card that grades fewer layers than it declares is the shape this "
            "table exists to make impossible."
        )

    grade, grade_reason = attribution_grade(rows)
    document: AttributionDocument = {
        "schema_version": ATTRIBUTION_SCHEMA_VERSION,
        "trading_day": trading_day.isoformat(),
        "generated_utc": _utc(now),
        "run_id": run_id,
        # Row 1's window, and the anchor `crucible.track_e` paces the LLM cap across. Each row
        # carries its own.
        "window_scope": "per-row",
        "window_trading_days": REPORT_WINDOW_TRADING_DAYS,
        "window_sessions": [d.isoformat() for d in sessions],
        "rows": rows,
        # What `grade` was reduced from, so a reader can recompute it.
        "members": member_dicts(attribution_members(rows)),
        "grade": grade,
        "grade_reason": grade_reason,
    }
    return document, sorted(set(sources))


def rows_complete_metric(
    document: AttributionDocument, *, now: dt.datetime, source_path: str
) -> dict[str, object]:
    """`report`'s outcome signal in `components.yaml`.

    It counts the rows PRESENT, not the rows measured: an honest ``N/A-NOT-RUN`` row is
    complete, and a missing row means a layer is no longer graded. The reason states how many
    were measured.
    """
    rows = document["rows"]
    measured = [r for r in rows if not str(r["status"]).startswith("N/A")]
    return {
        "name": "attribution_rows_complete",
        "module": "crucible.report",
        "metric_type": "count",
        "value": float(len(rows)),
        "unit": "rows",
        "n_floor": len(ROWS),
        "status": "OK" if len(rows) == len(ROWS) else "FAIL",
        "status_reason": (
            f"{len(rows)} of {len(ROWS)} declared attribution rows written; "
            f"{len(measured)} carry a measured value and "
            f"{len(rows) - len(measured)} declare a not-measured state naming the "
            "artifact they are waiting on"
        ),
        "source_path": source_path,
        "last_updated_utc": _utc(now),
        "baseline": float(len(ROWS)),
    }


# -- the rows ---------------------------------------------------------------


def _coverage_row(
    store: Store,
    spec: RowSpec,
    *,
    sessions: list[dt.date],
    now: dt.datetime,
    sources: list[str],
) -> dict[str, object]:
    """Freshness and coverage in one number.

    **An absent session is absent, not an observation of zero.** The mean is over the sessions
    that RAN, and the absent ones lower ``n_samples`` against a floor of the whole window, so
    the row cannot be GREEN until the window is whole. Zero-filling would count samples nobody
    measured (§4.3).

    A run that FAILED contributes 0.0: it ran and covered nothing. When NO session has a
    manifest the row is ``N/A-NOT-RUN``.
    """
    observed: list[float] = []
    ran: list[dt.date] = []
    missing: list[dt.date] = []
    for day in sessions:
        key = manifest_key("data.daily", day.isoformat())
        manifest = _read_json(store, key)
        if manifest is None:
            missing.append(day)
            continue
        sources.append(key)
        ran.append(day)
        if manifest["status"] != "ok":
            observed.append(0.0)
            continue
        ratio = _metric_value(manifest, "universe_coverage_ratio")
        observed.append(0.0 if ratio is None else float(ratio))

    if not ran:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=COVERAGE_FLOOR_RATIO,
            now=now,
            source_path=manifest_key("data.daily", sessions[-1].isoformat()),
            ran=False,
            window=sessions,
            reason=(
                f"no data.daily manifest exists for any of the {len(sessions)} sessions "
                f"{sessions[0]}..{sessions[-1]}; the data layer has not run, which is an "
                "absence rather than a coverage of zero"
            ),
        )

    mean = sum(observed) / len(observed)
    low, high = _bootstrap_ci(observed)
    detail = (
        f"mean universe coverage {mean:.3f} over the {len(ran)} session(s) that ran, of "
        f"{len(sessions)} in {sessions[0]}..{sessions[-1]}, against a floor of "
        f"{COVERAGE_FLOOR_RATIO:.2f}"
    )
    if missing:
        detail += (
            f"; {len(missing)} session(s) have no data.daily manifest and are ABSENT rather "
            f"than zero ({', '.join(d.isoformat() for d in missing)}) — they are what holds "
            f"n_samples at {len(observed)} against a floor of {len(sessions)}, so this row "
            "cannot read GREEN until the window is whole"
        )
    return _row(
        spec,
        value=mean,
        ci=(low, high),
        n_samples=len(observed),
        baseline=COVERAGE_FLOOR_RATIO,
        now=now,
        source_path=manifest_key("data.daily", ran[-1].isoformat()),
        reason=detail,
        n_floor=len(sessions),
        target=COVERAGE_FLOOR_RATIO,
        red_line=COVERAGE_FLOOR_RATIO * 0.5,
        window=sessions,
    )


def _slot_row(
    store: Store,
    spec: RowSpec,
    *,
    trading_day: dt.date,
    now: dt.datetime,
    sources: list[str],
) -> dict[str, object]:
    """One slot's champion, graded on its own settled verdicts IN A WINDOW
    (:data:`SLOT_WINDOW_TRADING_DAYS`).

    A verdict's ``score_ratio`` is the selection's realized return minus the equal-weight
    return of the population it drew from, so an arm with no edge scores zero and the baseline
    is 0.0.

    **Status is two-state, deliberately**: RED for any champion whose bootstrap CI reaches zero,
    GREEN when the whole interval clears it. An amber band would need a minimum detectable
    effect per slot, which the plan does not declare.
    """
    pointer_key = champion_key(spec.slot or "")
    window = _window(trading_day, SLOT_WINDOW_TRADING_DAYS)
    floor_note = _min_active_arms_note(store, spec.slot, window) if spec.slot else None
    pointer = _read_champion_pointer(store, pointer_key)
    if pointer is None:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=0.0,
            now=now,
            source_path=pointer_key,
            ran=False,
            window=window,
            reason=(
                f"slot {spec.slot!r} has no champion pointer at {pointer_key}; the slot has "
                "not run an arena cycle, so there is no champion whose alpha this row could "
                "report"
            )
            + (f" [{floor_note}]" if floor_note else ""),
        )
    sources.append(pointer_key)
    arm_id = cast(str, pointer["arm_id"])

    first, last = window[0], window[-1]
    prefix = experiments_prefix(arm_id)
    scores: list[float] = []
    horizons: set[int] = set()
    outside = 0
    for key in sorted(store.list_keys(prefix)):
        if not key.endswith("/verdict.json"):
            continue
        verdict = load_store_document(store, key)
        day = dt.date.fromisoformat(verdict["trading_day"])
        if not first <= day <= last:
            outside += 1
            continue
        sources.append(key)
        scores.append(float(verdict["score_ratio"]))
        horizons.add(int(verdict["horizon_trading_days"]))

    if not scores:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=0.0,
            now=now,
            source_path=prefix,
            input_present=False,
            window=window,
            reason=(
                f"champion {arm_id} holds no settled verdict in the {len(window)}-session "
                f"window {first}..{last} under {prefix} ({outside} verdict(s) exist outside "
                "it); a decision date's verdict does not exist until its horizon settles, "
                "so this is a horizon that has not passed, not an arm with no edge"
            )
            + (f" [{floor_note}]" if floor_note else ""),
        )
    if len(horizons) != 1:
        raise ValueError(
            f"champion {arm_id} carries verdicts at {sorted(horizons)} horizons. Averaging "
            "scores measured over different horizons produces a number that is not a "
            "measurement of anything (§4.12)."
        )

    mean = sum(scores) / len(scores)
    low, high = _bootstrap_ci(scores)
    return _row(
        spec,
        value=mean,
        ci=(low, high),
        n_samples=len(scores),
        baseline=0.0,
        now=now,
        source_path=prefix,
        horizon_trading_days=next(iter(horizons)),
        window=window,
        reason=(
            f"champion {arm_id}: mean realized excess return {mean:+.5f} against its own "
            f"population over {len(scores)} settled decision date(s) in the "
            f"{len(window)}-session window {first}..{last}, {_ci_phrase(low, high)}; the "
            "baseline is 0.0 because the benchmark is the equal-weight population the "
            "selection drew from"
        )
        + (f" [{floor_note}]" if floor_note else ""),
        n_floor=SLOT_N_FLOOR,
        target=0.0,
        red_line=0.0,
    )


def _rank_ic_row(
    store: Store,
    spec: RowSpec,
    *,
    trading_day: dt.date,
    now: dt.datetime,
    sources: list[str],
) -> dict[str, object]:
    """R and M: the champion's rank IC, reduced from `shadow.v2`'s settled cross-sections at
    ``experiments/{arm}/{day}/cross_section_settled.json`` (`alpha-engine-config-I9778`).

    **One IC per settled date, then aggregated across the window**, so that a date with a large
    population does not dominate the mean. ``n_samples`` counts the DATES that gave an IC.

    `crucible.slots.grading.spearman_ic` skips a date for one of two reasons
    (:class:`~crucible.slots.grading.RankICSkip`): too few paired names, or a constant score or
    return, whose correlation is undefined rather than zero. A skipped date adds no value and
    does not count in ``n_samples``. ``status_reason`` reports the two separately.

    There is no backfill: cycles before `shadow.v2` have no settled cross-section.
    """
    pointer_key = champion_key(spec.slot or "")
    window = _window(trading_day, SLOT_WINDOW_TRADING_DAYS)
    pointer = _read_champion_pointer(store, pointer_key)
    if pointer is None:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=0.0,
            now=now,
            source_path=pointer_key,
            ran=False,
            window=window,
            reason=(
                f"slot {spec.slot!r} has no champion pointer at {pointer_key}; the slot has "
                "not run an arena cycle, so there is no champion whose rank IC this row "
                "could report"
            ),
        )
    sources.append(pointer_key)
    arm_id = cast(str, pointer["arm_id"])

    first, last = window[0], window[-1]
    prefix = experiments_prefix(arm_id)
    ics: list[float] = []
    horizons: set[int] = set()
    outside = 0
    skipped_low_names = 0
    skipped_degenerate = 0
    for key in sorted(store.list_keys(prefix)):
        if not key.endswith("/cross_section_settled.json"):
            continue
        document = load_store_document(store, key)
        day = dt.date.fromisoformat(document["trading_day"])
        if not first <= day <= last:
            outside += 1
            continue
        score_by_ticker = {row["ticker"]: row["score"] for row in document["ranks"]}
        return_by_ticker = {
            row["ticker"]: row["realized_forward_return_ratio"]
            for row in document["ranks"]
            if row["realized_forward_return_ratio"] is not None
        }
        result = spearman_ic(score_by_ticker, return_by_ticker)
        if result is RankICSkip.TOO_FEW_NAMES:
            skipped_low_names += 1
            continue
        if result is RankICSkip.DEGENERATE:
            # An undefined correlation carries NO information, so it must not count toward
            # n_samples.
            skipped_degenerate += 1
            continue
        sources.append(key)
        ic, _n_names = result
        ics.append(ic)
        horizons.add(int(document["horizon_trading_days"]))

    if not ics:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=0.0,
            now=now,
            source_path=prefix,
            input_present=False,
            window=window,
            n_floor=RANK_IC_N_FLOOR,
            reason=(
                f"champion {arm_id} holds no settled cross-section with at least "
                f"{CROSS_SECTION_MIN_NAMES} paired names in the {len(window)}-session window "
                f"{first}..{last} under {prefix} ({outside} settled cross-section(s) exist "
                f"outside it, {skipped_low_names} inside it were skipped for too few paired "
                f"names, {skipped_degenerate} inside it were skipped for an undefined "
                "correlation — a constant score or a constant realized return). No backfill "
                "was performed for shadow.v2, so this is expected in the weeks immediately "
                "after rollout, not an arm with no edge"
            ),
        )
    if len(horizons) != 1:
        raise ValueError(
            f"champion {arm_id} carries settled cross-sections at {sorted(horizons)} "
            "horizons. Averaging rank ICs measured over different horizons produces a "
            "number that is not a measurement of anything (§4.12)."
        )

    mean = sum(ics) / len(ics)
    low, high = _bootstrap_ci(ics)
    return _row(
        spec,
        value=mean,
        ci=(low, high),
        n_samples=len(ics),
        baseline=0.0,
        now=now,
        source_path=prefix,
        horizon_trading_days=next(iter(horizons)),
        window=window,
        n_floor=RANK_IC_N_FLOOR,
        reason=(
            f"champion {arm_id}: mean Spearman rank IC {mean:+.5f} of score against realized "
            f"forward return over {len(ics)} settled decision date(s) (each clearing "
            f"{CROSS_SECTION_MIN_NAMES}+ paired names) in the {len(window)}-session window "
            f"{first}..{last}, {_ci_phrase(low, high)}; {skipped_low_names} date(s) inside the "
            f"window were skipped for too few paired names, {skipped_degenerate} were skipped "
            "for an undefined correlation (a constant score or a constant realized return — "
            f"not counted as an observation), and {outside} settled cross-section(s) exist "
            "outside it; the baseline is 0.0 because that is the expectation of a random "
            "ranking's correlation with the realized return"
        ),
        target=0.0,
        red_line=0.0,
    )


def _execution_row(
    store: Store,
    spec: RowSpec,
    *,
    trading_day: dt.date,
    now: dt.datetime,
    sources: list[str],
) -> dict[str, object]:
    """Execution shortfall, reduced from the `execution_shortfall.v1` the trader files per session
    (`alpha-engine-config-I10652`). The harness never reaches into the trader.

    * No artifact for any session: ``N/A-NOT-RUN``, the trader is switched off (plan §3).
    * Every one says ``no_orders``: ``N/A-LOW-N``, a fact and not a failure.
    * Any session says ``not_computed``: ``RED``. Orders were placed and not measured.
    * A ``simulated_close`` session (staging, `alpha-engine-config-I12685`) is NAMED and never
      pooled.
    * Otherwise the NOTIONAL-WEIGHTED shortfall in bps with a weighted bootstrap CI, lower is
      better. The notional and the dollars ride on the row, because a ratio alone looks healthy
      on a book that has collapsed.
    """
    window = _window(trading_day)
    days = [d.isoformat() for d in window]
    reading = reduce_execution_window(store, days)
    sources.extend(reading.sources)
    first, last = days[0], days[-1]
    extra: dict[str, object] = {
        "decision_price_basis": DECISION_PRICE_BASIS,
        "notional_usd": reading.notional_usd,
        "shortfall_usd": reading.shortfall_usd,
        "n_orders_filled": reading.n_filled,
        "band": reading.band,
        "sessions_missing": list(reading.missing),
        "sessions_no_orders": list(reading.no_orders),
        "sessions_not_computed": [d for d, _ in reading.not_computed],
        "sessions_simulated": list(reading.simulated),
    }
    if not reading.filed_any:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=0.0,
            now=now,
            source_path=TRADER_EXECUTION_SHORTFALL_PREFIX,
            ran=False,
            window=window,
            n_floor=EXECUTION_N_FLOOR,
            extra=extra,
            reason=(
                f"the trader filed no {EXECUTION_SHORTFALL_SCHEMA_VERSION} artifact under "
                f"{TRADER_EXECUTION_SHORTFALL_PREFIX} for any of the {len(days)} sessions "
                f"{first}..{last}; the trader is a separate system and is not running into "
                "this store, and the row is declared rather than omitted so the table's "
                "shape does not change with which systems happen to be running"
            ),
        )
    band = reading.band or {}
    baseline = float(band["baseline_bps"])
    upper = float(band["upper_bps"])
    band_phrase = f"band [{baseline:+.2f}, {upper:+.2f}] bps" + (
        " (PLACEHOLDER band, not a calibrated tolerance)" if reading.placeholder_band else ""
    )
    missing_phrase = (
        f"; no artifact for session(s) {list(reading.missing)}" if reading.missing else ""
    )
    if reading.simulated:
        missing_phrase += (
            f"; fills on session(s) {list(reading.simulated)} were simulated at the close "
            "(fill_source simulated_close) and are never pooled as measured shortfall"
        )
    weighted = reading.weighted_bps
    low, high = weighted_shortfall_ci(reading.order_bps, reading.order_notional, reading.order_day)
    if reading.not_computed:
        failures = "; ".join(f"{d}: {why}" for d, why in reading.not_computed)
        return _row(
            spec,
            value=weighted,
            ci=(low, high),
            n_samples=reading.n_filled,
            baseline=baseline,
            now=now,
            source_path=TRADER_EXECUTION_SHORTFALL_PREFIX,
            window=window,
            n_floor=EXECUTION_N_FLOOR,
            target=baseline,
            red_line=upper,
            forced_status="RED",
            extra=extra,
            reason=(
                f"orders were placed and shortfall was NOT computed on "
                f"{len(reading.not_computed)} session(s) in {first}..{last} — a producer "
                f"failure, not an absence: {failures}; {band_phrase}{missing_phrase}"
            ),
        )
    if weighted is None:
        return _row(
            spec,
            value=None,
            ci=(None, None),
            n_samples=0,
            baseline=baseline,
            now=now,
            source_path=TRADER_EXECUTION_SHORTFALL_PREFIX,
            window=window,
            n_floor=EXECUTION_N_FLOOR,
            extra=extra,
            reason=(
                f"the trader placed no filled order in {first}..{last} "
                f"(no_orders on {list(reading.no_orders)}); there is no execution to "
                f"measure, which is a fact rather than a producer failure; "
                f"{band_phrase}{missing_phrase}"
            ),
        )
    return _row(
        spec,
        value=weighted,
        ci=(low, high),
        n_samples=reading.n_filled,
        baseline=baseline,
        now=now,
        source_path=TRADER_EXECUTION_SHORTFALL_PREFIX,
        window=window,
        n_floor=EXECUTION_N_FLOOR,
        target=baseline,
        red_line=upper,
        extra=extra,
        reason=(
            f"notional-weighted implementation shortfall {weighted:+.3f} bps against the "
            f"sizing-decision price over {reading.n_filled} filled order(s), "
            f"${reading.notional_usd:,.0f} notional (${reading.shortfall_usd:+,.2f}), in "
            f"{first}..{last}, {_ci_phrase(low, high)}; lower is better; "
            f"{band_phrase}{missing_phrase}"
        ),
    )


# -- shared shape -----------------------------------------------------------


def _row(
    spec: RowSpec,
    *,
    value: float | None,
    ci: tuple[float | None, float | None],
    n_samples: int,
    baseline: float,
    now: dt.datetime,
    source_path: str,
    reason: str,
    n_floor: int = SLOT_N_FLOOR,
    target: float | None = None,
    red_line: float | None = None,
    horizon_trading_days: int | None = None,
    implemented: bool = True,
    ran: bool = True,
    input_present: bool = True,
    window: list[dt.date] | None = None,
    forced_status: StatusLiteral | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Assemble one row, and REFUSE to emit one that is not a MetricRecord.

    ``forced_status`` is only for a producer that says it FAILED, because `derive_status` grades
    a value and a failure is not one. ``extra`` carries a row's absolute companions.
    """
    low, high = ci
    status = derive_status(
        value=value,
        n_samples=n_samples,
        n_floor=n_floor,
        target=target,
        red_line=red_line,
        ci_low=low,
        ci_high=high,
        implemented=implemented,
        ran=ran,
        input_present=input_present,
    )
    if forced_status is not None:
        status = forced_status
    record = MetricRecord(
        name=spec.name,
        module=spec.module,
        metric_type=spec.metric_type,
        value=value,
        unit=spec.unit if value is not None else None,
        ci_low=low,
        ci_high=high,
        ci_method=None if low is None else f"bootstrap-percentile-{BOOTSTRAP_RESAMPLES}",
        n_samples=n_samples,
        n_floor=n_floor,
        target=target,
        red_line=red_line,
        status=status,
        status_reason=reason,
        criticality="critical",
        source_path=source_path,
        last_updated_utc=now.astimezone(dt.UTC),
    )
    row = cast(dict[str, object], json.loads(record.model_dump_json()))
    row["baseline"] = baseline
    # Every row declares the span it was reduced over.
    row["window_trading_days"] = None if window is None else len(window)
    row["window_start"] = None if window is None else window[0].isoformat()
    row["window_end"] = None if window is None else window[-1].isoformat()
    row["last_updated_utc"] = _utc(now)
    if horizon_trading_days is not None:
        row["horizon_trading_days"] = horizon_trading_days
    if extra:
        for name, extra_value in extra.items():
            if name in row:
                raise ValueError(f"extra field {name!r} would overwrite the row's own field")
            row[name] = extra_value
    return row


def _window(trading_day: dt.date, length: int = REPORT_WINDOW_TRADING_DAYS) -> list[dt.date]:
    """The ``length`` trading sessions ending at ``trading_day``, inclusive (§4.12)."""
    if length < 1:
        raise ValueError(f"a window is a count of sessions and is at least 1; got {length}")
    days = [trading_day]
    for _ in range(length - 1):
        days.append(previous_trading_day(days[-1]))
    return sorted(days)


def _min_active_arms_note(store: Store, slot: str, window: list[dt.date]) -> str | None:
    """Folds the arena's minimum-active-arms finding into the row's reason, so a reader learns
    that a slot cannot produce a comparison (§10.1, `alpha-engine-config-I10636`).

    Reads the row's own window, most recent day first. None when the slot clears the floor or
    ran no graded cycle.
    """
    for day in reversed(window):
        key = arena_cycle_key(slot, day.isoformat())
        if not store.exists(key):
            continue
        cycle = _read_json(store, key)
        # Validated, because a malformed cycle would otherwise read as "no finding".
        if cycle is not None:
            try:
                ArenaCycleDocument.model_validate(cycle)
            except ValidationError as exc:
                raise ValueError(f"{key} does not conform to arena_cycle: {exc}") from exc
        finding = cast(dict[str, object] | None, (cycle or {}).get(MIN_ACTIVE_ARMS_FINDING_METRIC))
        if finding and finding.get("status") == "BELOW_FLOOR":
            return (
                f"min_active_arms: {finding.get('reason', 'below the floor')} "
                f"(as of {day.isoformat()})"
            )
        return None
    return None


def _read_json(store: Store, key: str) -> dict[str, object] | None:
    """One artifact, or None when it is absent. A corrupt one RAISES."""
    if not store.exists(key):
        return None
    # STRICT face of the one reader: corrupt RAISES, with the key named.
    return cast(dict[str, object], load_store_document(store, key))


def _read_champion_pointer(store: Store, key: str) -> dict[str, object] | None:
    """The champion pointer at ``key``, or None when absent. A corrupt one RAISES.

    Validated against `ChampionPointerDocument` and not read through `crucible.champion`, whose
    promotion GATES do not apply here: a champion that fails them is still the one described.
    """
    pointer = _read_json(store, key)
    if pointer is None:
        return None
    try:
        ChampionPointerDocument.model_validate(pointer)
    except ValidationError as exc:
        raise ValueError(f"{key} does not conform to a champion pointer: {exc}") from exc
    return pointer


def _metric_value(manifest: dict[str, object], name: str) -> float | None:
    metrics = cast(list[dict[str, object]], manifest.get("metrics", []))
    for metric in metrics:
        if metric.get("name") == name:
            return cast(float | None, metric.get("value"))
    return None


def _ci_phrase(low: float | None, high: float | None) -> str:
    """The interval in words, or why there is none."""
    if low is None or high is None:
        return (
            "no confidence interval — a single observation has none, identical "
            "observations give a bootstrap nothing to resample, and a zero-width interval "
            "would read as certainty"
        )
    return f"95% bootstrap CI [{low:+.5f}, {high:+.5f}]"


def _bootstrap_ci(values: list[float]) -> tuple[float | None, float | None]:
    """A seeded 95% percentile bootstrap interval over ``values``.

    None for a single observation, because a zero-width interval would read as certainty.
    """
    if len(values) < 2:
        return (None, None)
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(values)
    means: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(0.025 * BOOTSTRAP_RESAMPLES)]
    high = means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    if low == high:
        # Identical observations leave the bootstrap nothing to resample, and a zero-width interval
        # would put GREEN on the row.
        return (None, None)
    return (low, high)


def _utc(now: dt.datetime) -> str:
    return now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
