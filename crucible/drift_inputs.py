"""`drift`'s three inputs, COMPUTED from the store (plan §10 component 5). `crucible.drift` holds
the arithmetic; this module holds the reads.

* ``features``: the current day against the trailing :data:`REFERENCE_SESSIONS` compiled days,
  per catalogue column. `FeatureSpec.market_wide` picks one of **two comparisons**. A
  **cross-sectional** column uses PSI: today's cross-section against the pooled trailing ones. A
  **market-wide** column has one value a day, for which PSI reads BREACH whatever the market did,
  so it is compared **along time** as a z-score on the same scale (:func:`_along_time_ratio`).
  Below :data:`ALONG_TIME_MIN_REFERENCE_SESSIONS` sessions it is listed in
  ``columns_awaiting_reference`` and not scored. ``method_by_feature`` names the comparison used.
* ``predictions``: PSI of each produced arm's scored cross-section against that arm's earlier
  ones. The WORST arm is reported and every arm is named; an arm with no earlier cross-section
  says so.
* ``ic``: per horizon, the fraction of baseline rank IC lost: the latest settled date against the
  mean of the earlier ones, per arm, worst arm reported.

**Honest absence, not silence.** An input the store cannot yet support has empty measured fields
and an ``unmeasured_reason``; `crucible.drift.drift_metrics` renders it `UNREPORTED` and refuses
a cycle in which all three are. An absent feature layer for the day itself raises.

The three `drift/{day}/input_*.json` documents are written as OUTPUTS, so `crucible explain` can
walk a drift row back to what it read.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Buffer, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    SupportsFloat,
    SupportsIndex,
    TypedDict,
    cast,
)

from crucible.documents import load_store_document
from crucible.drift import BANDS, DEFAULT_BINS, feature_psi, ic_decay, psi
from crucible.features import DEFAULT_FEATURE_VERSION, FeatureSpec, read_features
from crucible.keys import experiments_prefix, features_key, features_prefix
from crucible.slots.arms import read_register
from crucible.slots.grading import RankICSkip, spearman_ic

if TYPE_CHECKING:
    from crucible.store import Store

__all__ = [
    "DRIFT_INPUT_SCHEMA_VERSION",
    "DRIFT_SLOTS",
    "REFERENCE_SESSIONS",
    "DriftInputs",
    "compute_drift_inputs",
    "feature_days",
]

DRIFT_INPUT_SCHEMA_VERSION = "drift_input.v1"

#: Trailing compiled feature days used as the reference window: one trading month, the shortest
#: horizon in use. A store with fewer days measures against what it has and SAYS how many.
REFERENCE_SESSIONS = 20

#: The slots whose arms' cross-sections and settled IC feed the prediction and IC rows. Both rank a
#: cross-section.
DRIFT_SLOTS: tuple[str, ...] = ("u", "r")

_CROSS_SECTION = "/cross_section.json"
_SETTLED = "/cross_section_settled.json"


class _FeatureColumn(Protocol):
    """One column of a compiled feature frame: only its values are read."""

    def tolist(self) -> list[object]: ...


class _FeatureFrame(Protocol):
    """What this module reads of a compiled feature frame
    (`crucible.features.read_features`' `pandas.DataFrame`)."""

    @property
    def columns(self) -> Container[object]: ...

    def __getitem__(self, key: str, /) -> _FeatureColumn: ...


class FeaturesDriftInput(TypedDict):
    """The `features` drift input document (:data:`DRIFT_INPUT_SCHEMA_VERSION`)."""

    schema_version: str
    trading_day: str
    current_session: str
    reference_sessions: list[str]
    reference_sessions_requested: int
    feature_version: str
    method: str
    psi_by_feature: dict[str, float]
    method_by_feature: dict[str, str]
    unmeasured_reason: NotRequired[str]
    columns_not_comparable: NotRequired[list[str]]
    columns_awaiting_reference: NotRequired[dict[str, str]]
    reference_rows_by_feature: NotRequired[dict[str, int]]


class PredictionsDriftInput(TypedDict):
    """The `predictions` drift input document (:data:`DRIFT_INPUT_SCHEMA_VERSION`)."""

    schema_version: str
    trading_day: str
    method: str
    psi: float | None
    worst_arm: str | None
    psi_by_arm: dict[str, float]
    reference_dates_by_arm: dict[str, list[str]]
    arms_without_a_cross_section_today: list[str]
    arms_without_an_earlier_cross_section: list[str]
    unmeasured_reason: NotRequired[str]


class IcDriftInput(TypedDict):
    """The `ic` drift input document (:data:`DRIFT_INPUT_SCHEMA_VERSION`)."""

    schema_version: str
    trading_day: str
    method: str
    decay_by_horizon: dict[str, float]
    worst_arm_by_horizon: dict[str, str]
    decay_by_arm: dict[str, dict[str, float]]
    current_ic_by_arm: dict[str, dict[str, float]]
    baseline_ic_by_arm: dict[str, dict[str, float]]
    settled_dates_too_few_by_arm: dict[str, dict[str, int]]
    unmeasured_reason: NotRequired[str]


@dataclass(frozen=True)
class DriftInputs:
    """The three documents `drift_handler` files and then reads, plus the
    store keys they were derived from (for the manifest's lineage)."""

    features: FeaturesDriftInput
    predictions: PredictionsDriftInput
    ic: IcDriftInput
    sources: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Mapping[str, object]]:
        return {"features": self.features, "predictions": self.predictions, "ic": self.ic}

    def unmeasured_reasons(self) -> dict[str, str]:
        """Per input, the producer's own statement of why its value is absent,
        for each input that carries one."""
        reasons = (
            ("features", self.features.get("unmeasured_reason")),
            ("predictions", self.predictions.get("unmeasured_reason")),
            ("ic", self.ic.get("unmeasured_reason")),
        )
        return {name: reason for name, reason in reasons if reason}


def feature_days(store: Store, version: str) -> list[dt.date]:
    """Every trading day ``version`` has a compiled feature layer for, ascending."""
    prefix = features_prefix(version)
    days: list[dt.date] = []
    for key in store.list_keys(prefix):
        leaf = key[len(prefix) :]
        if not leaf.endswith(".parquet") or "/" in leaf:
            continue
        try:
            days.append(dt.date.fromisoformat(leaf[: -len(".parquet")]))
        except ValueError:
            # Anything parquet-shaped and undated here is a writer defect.
            raise ValueError(
                f"{key} sits under the feature layer prefix and is not a dated frame; "
                "every compiled frame is `{trading_day}.parquet`"
            ) from None
    return sorted(days)


def _finite(values: Iterable[object]) -> list[float]:
    out: list[float] = []
    for v in values:
        # Exactly what `float()` accepts; anything else would raise TypeError below.
        if not isinstance(v, (float, int, str, Buffer, SupportsFloat, SupportsIndex)):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def _read_frame(payload: bytes) -> _FeatureFrame:
    # pandas ships no usable type information, so the protocol is asserted here, once.
    return cast("_FeatureFrame", read_features(payload))


def _numeric_columns(frame: _FeatureFrame, catalog_columns: Sequence[str]) -> list[str]:
    return [c for c in catalog_columns if c in frame.columns]


#: `psi_by_feature[name]`'s comparison, carried onto `method_by_feature[name]` and into
#: `drift.drift_metrics`'s detail, so a reader can tell a cross-sectional shift from an along-time
#: one.
_METHOD_CROSS_SECTIONAL = (
    f"cross-sectional PSI ({DEFAULT_BINS} bins): today's whole cross-section against the "
    "pooled trailing cross-sections"
)
_METHOD_ALONG_TIME = (
    "along-time z-score ratio: today's single value against the mean and standard "
    "deviation of the trailing window's daily values, one observation per session — "
    "the market-wide comparison"
)

#: Standard deviations from the trailing mean that read BREACH on the along-time ratio: the usual
#: three-sigma control limit. Not `psi()`, which needs a multi-observation current sample and reads
#: a point mass as a breach wherever it sits.
ALONG_TIME_BREACH_SIGMA = 3.0

#: Minimum trailing observations before a market-wide column is SCORED: one trading week. At n=1 the
#: sample variance is zero and any change reads as a breach; at n=2..4 the deviation is mostly
#: noise.
ALONG_TIME_MIN_REFERENCE_SESSIONS = 5


def _daily_representative(frame: _FeatureFrame, column: str) -> float | None:
    """The single value a market-wide column carries on this trading day: the mean of its finite
    values, which are identical by declaration. `None` when it has none.
    """
    values = _finite(frame[column].tolist())
    if not values:
        return None
    return sum(values) / len(values)


def _along_time_ratio(reference: Sequence[float], current: float) -> float:
    """A market-wide column's drift, on the SAME numeric scale `psi()` reports, so both can share
    one row's "worst of N".

    A z-score of ``current`` against ``reference``, scaled so exactly
    :data:`ALONG_TIME_BREACH_SIGMA` reads the ``feature_psi_max_ratio`` band's `breach` value.

    Raises below :data:`ALONG_TIME_MIN_REFERENCE_SESSIONS`: `_features_input` decides whether a
    column is scored, so reaching here with too few points is a caller defect.
    """
    n = len(reference)
    if n < ALONG_TIME_MIN_REFERENCE_SESSIONS:
        raise ValueError(
            f"{n} reference session(s), fewer than "
            f"ALONG_TIME_MIN_REFERENCE_SESSIONS={ALONG_TIME_MIN_REFERENCE_SESSIONS}; the "
            "caller must route this column to columns_awaiting_reference instead of "
            "scoring it — a sample of this size has no real standard deviation to "
            "measure a z-score against"
        )
    mean = sum(reference) / n
    # n > 1 is checked above, so the denominator is never zero.
    variance = sum((v - mean) ** 2 for v in reference) / (n - 1)
    std = math.sqrt(variance)
    breach = BANDS["feature_psi_max_ratio"].breach
    if std == 0.0:
        # A window with zero variance has no scale. A market-wide value CAN be flat for a while, so
        # a current value equal to it is no drift.
        return 0.0 if current == mean else breach
    z = abs(current - mean) / std
    # Not capped: `psi()` is unbounded too, and a cap would make a huge jump read like a marginal
    # breach.
    return z / ALONG_TIME_BREACH_SIGMA * breach


def _features_input(
    store: Store,
    trading_day: dt.date,
    *,
    version: str,
    reference_sessions: int,
    catalog: Sequence[FeatureSpec],
    sources: list[str],
) -> FeaturesDriftInput:
    catalog_columns = tuple(spec.name for spec in catalog)
    market_wide_names = frozenset(spec.name for spec in catalog if spec.market_wide)
    current_key = features_key(version, trading_day.isoformat())
    if not store.exists(current_key):
        raise FileNotFoundError(
            f"the feature layer for {trading_day.isoformat()} is absent at {current_key}; "
            "drift has nothing to measure. A drift row over no feature layer is the "
            "green-over-nothing this job exists to refuse — compile the day first "
            "(`crucible data.daily --date ...`)."
        )
    current = _read_frame(store.get_bytes(current_key))
    sources.append(current_key)
    columns = _numeric_columns(current, catalog_columns)
    prior = [d for d in feature_days(store, version) if d < trading_day][-reference_sessions:]
    document: FeaturesDriftInput = {
        "schema_version": DRIFT_INPUT_SCHEMA_VERSION,
        "trading_day": trading_day.isoformat(),
        "current_session": trading_day.isoformat(),
        "reference_sessions": [d.isoformat() for d in prior],
        "reference_sessions_requested": reference_sessions,
        "feature_version": version,
        "method": (
            "per catalogue column, one of two comparisons chosen from the column's "
            "DECLARED `FeatureSpec.market_wide` (never inferred from variance): a "
            f"cross-sectional column reads '{_METHOD_CROSS_SECTIONAL}'; a market-wide "
            f"column (identical across every ticker on a day) reads '{_METHOD_ALONG_TIME}', "
            f"once its trailing reference reaches {ALONG_TIME_MIN_REFERENCE_SESSIONS} "
            "sessions — see columns_awaiting_reference for one that has not. See "
            "method_by_feature for the per-column choice actually used. The trailing "
            "window is the phase-1 proxy for the training window; the M slot's declared "
            "training window replaces it in phase 3."
        ),
        "psi_by_feature": {},
        "method_by_feature": {},
    }
    if not prior:
        document["unmeasured_reason"] = (
            f"no compiled feature day precedes {trading_day.isoformat()} under "
            f"{features_prefix(version)}; a first day has nothing to drift from"
        )
        return document
    cross_sectional_columns = [c for c in columns if c not in market_wide_names]
    market_wide_columns = [c for c in columns if c in market_wide_names]
    cs_training: dict[str, list[float]] = {c: [] for c in cross_sectional_columns}
    mw_training: dict[str, list[float]] = {c: [] for c in market_wide_columns}
    for day in prior:
        key = features_key(version, day.isoformat())
        frame = _read_frame(store.get_bytes(key))
        sources.append(key)
        for c in cross_sectional_columns:
            if c in frame.columns:
                cs_training[c].extend(_finite(frame[c].tolist()))
        for c in market_wide_columns:
            if c in frame.columns:
                value = _daily_representative(frame, c)
                if value is not None:
                    mw_training[c].append(value)
    # A column with no finite reference anywhere in the window is a NEW feature: reported as not
    # comparable, because `psi` would refuse the empty reference and take the whole row down.
    cs_comparable: dict[str, Sequence[float]] = {c: v for c, v in cs_training.items() if v}
    mw_comparable = {c: v for c, v in mw_training.items() if v}
    not_comparable = sorted(
        (set(cs_training) - set(cs_comparable)) | (set(mw_training) - set(mw_comparable))
    )
    # A market-wide column with SOME reference, but too short to score, is reported with its own
    # reason.
    mw_scoreable = {
        c: v for c, v in mw_comparable.items() if len(v) >= ALONG_TIME_MIN_REFERENCE_SESSIONS
    }
    columns_awaiting_reference = {
        c: f"no reference yet: {len(v)} of {ALONG_TIME_MIN_REFERENCE_SESSIONS} sessions"
        for c, v in mw_comparable.items()
        if c not in mw_scoreable
    }
    cs_live: dict[str, Sequence[float]] = {c: _finite(current[c].tolist()) for c in cs_comparable}
    mw_live: dict[str, list[float]] = {}
    for c in mw_scoreable:
        value = _daily_representative(current, c)
        mw_live[c] = [] if value is None else [value]
    empty_live = sorted(
        [c for c, v in cs_live.items() if not v] + [c for c, v in mw_live.items() if not v]
    )
    if empty_live:
        raise ValueError(
            f"feature(s) {empty_live} have no finite value on {trading_day.isoformat()} "
            "while the reference window carries them: a column that emptied is a "
            "lineage failure, reported as one rather than as a stable distribution"
        )
    psi_by_feature = feature_psi(cs_comparable, cs_live)
    method_by_feature = {c: _METHOD_CROSS_SECTIONAL for c in psi_by_feature}
    for c in sorted(mw_scoreable):
        psi_by_feature[c] = _along_time_ratio(mw_scoreable[c], mw_live[c][0])
        method_by_feature[c] = _METHOD_ALONG_TIME
    document["psi_by_feature"] = psi_by_feature
    document["method_by_feature"] = method_by_feature
    document["columns_not_comparable"] = not_comparable
    document["columns_awaiting_reference"] = columns_awaiting_reference
    document["reference_rows_by_feature"] = {
        **{c: len(v) for c, v in cs_comparable.items()},
        **{c: len(v) for c, v in mw_scoreable.items()},
    }
    if not psi_by_feature:
        # Every catalogue column present today is either brand new or awaiting its reference.
        document["unmeasured_reason"] = (
            "no catalogue column could be scored this cycle: "
            f"not comparable (no reference at all): {not_comparable or 'none'}; "
            f"awaiting a longer reference: {columns_awaiting_reference or 'none'}"
        )
    return document


def _arms(store: Store, slots: Sequence[str]) -> list[str]:
    arms: list[str] = []
    for slot in slots:
        arms.extend(sorted(read_register(store, slot).all_arms()))
    return arms


def _dated_documents(store: Store, arm_id: str, suffix: str) -> dict[dt.date, str]:
    prefix = experiments_prefix(arm_id)
    out: dict[dt.date, str] = {}
    for key in store.list_keys(prefix):
        if not key.endswith(suffix):
            continue
        day = key[len(prefix) :].split("/", 1)[0]
        out[dt.date.fromisoformat(day)] = key
    return out


def _scores(document: Mapping[str, object]) -> list[float]:
    # JSON boundary: a parsed cross_section.v2, whose `ranks` rows each carry `score`. A malformed
    # document raises at the subscript.
    ranks = cast("Iterable[Mapping[str, object]]", document["ranks"])
    return _finite(row["score"] for row in ranks)


def _predictions_input(
    store: Store,
    trading_day: dt.date,
    *,
    slots: Sequence[str],
    reference_sessions: int,
    sources: list[str],
) -> PredictionsDriftInput:
    by_arm: dict[str, float] = {}
    reference_dates: dict[str, list[str]] = {}
    without_current: list[str] = []
    without_reference: list[str] = []
    for arm_id in _arms(store, slots):
        dated = _dated_documents(store, arm_id, _CROSS_SECTION)
        if trading_day not in dated:
            without_current.append(arm_id)
            continue
        prior = sorted(d for d in dated if d < trading_day)[-reference_sessions:]
        if not prior:
            without_reference.append(arm_id)
            continue
        current_doc = load_store_document(store, dated[trading_day])
        sources.append(dated[trading_day])
        reference: list[float] = []
        for day in prior:
            reference.extend(_scores(load_store_document(store, dated[day])))
            sources.append(dated[day])
        by_arm[arm_id] = psi(reference, _scores(current_doc))
        reference_dates[arm_id] = [d.isoformat() for d in prior]
    worst_arm, worst = max(by_arm.items(), key=lambda kv: kv[1]) if by_arm else (None, None)
    document: PredictionsDriftInput = {
        "schema_version": DRIFT_INPUT_SCHEMA_VERSION,
        "trading_day": trading_day.isoformat(),
        "method": (
            "equal-mass PSI of each arm's scored cross-section (cross_section.v2, the whole "
            "ranked population) against the same arm's pooled earlier cross-sections; the "
            "row reports the worst arm"
        ),
        "psi": worst,
        "worst_arm": worst_arm,
        "psi_by_arm": by_arm,
        "reference_dates_by_arm": reference_dates,
        "arms_without_a_cross_section_today": without_current,
        "arms_without_an_earlier_cross_section": without_reference,
    }
    if worst is None:
        document["unmeasured_reason"] = (
            "no arm has both a cross-section on "
            f"{trading_day.isoformat()} and an earlier one to compare it with"
            + (f"; arms with only today's: {without_reference}" if without_reference else "")
        )
    return document


def _ic_series(
    store: Store, arm_id: str, sources: list[str]
) -> dict[int, list[tuple[dt.date, float]]]:
    """Per horizon, the (settled date, rank IC) pairs for ``arm_id``, ascending."""
    series: dict[int, list[tuple[dt.date, float]]] = {}
    for day, key in sorted(_dated_documents(store, arm_id, _SETTLED).items()):
        document = load_store_document(store, key)
        score_by_ticker = {row["ticker"]: row["score"] for row in document["ranks"]}
        return_by_ticker = {
            row["ticker"]: row["realized_forward_return_ratio"]
            for row in document["ranks"]
            if row["realized_forward_return_ratio"] is not None
        }
        result = spearman_ic(score_by_ticker, return_by_ticker)
        if isinstance(result, RankICSkip):
            continue
        ic, _n = result
        sources.append(key)
        series.setdefault(int(document["horizon_trading_days"]), []).append((day, ic))
    return series


def _ic_input(
    store: Store,
    trading_day: dt.date,
    *,
    slots: Sequence[str],
    sources: list[str],
) -> IcDriftInput:
    decay_by_arm: dict[str, dict[int, float]] = {}
    current_by_arm: dict[str, dict[int, float]] = {}
    baseline_by_arm: dict[str, dict[int, float]] = {}
    thin: dict[str, dict[int, int]] = {}
    for arm_id in _arms(store, slots):
        series = _ic_series(store, arm_id, sources)
        current: dict[int, float] = {}
        baseline: dict[int, float] = {}
        for horizon, points in series.items():
            settled = [(d, ic) for d, ic in points if d <= trading_day]
            if len(settled) < 2:
                thin.setdefault(arm_id, {})[horizon] = len(settled)
                continue
            *earlier, latest = settled
            base = sum(ic for _d, ic in earlier) / len(earlier)
            if base == 0:
                # `ic_decay` refuses a zero baseline, so the horizon is reported as thin instead of
                # raising mid-row.
                thin.setdefault(arm_id, {})[horizon] = len(settled)
                continue
            current[horizon] = latest[1]
            baseline[horizon] = base
        if current:
            decay_by_arm[arm_id] = ic_decay(current, baseline)
            current_by_arm[arm_id] = current
            baseline_by_arm[arm_id] = baseline
    worst: dict[int, float] = {}
    worst_arm_by_horizon: dict[int, str] = {}
    for arm_id, decay in decay_by_arm.items():
        for horizon, value in decay.items():
            if horizon not in worst or value > worst[horizon]:
                worst[horizon] = value
                worst_arm_by_horizon[horizon] = arm_id
    document: IcDriftInput = {
        "schema_version": DRIFT_INPUT_SCHEMA_VERSION,
        "trading_day": trading_day.isoformat(),
        "method": (
            "per arm and horizon, fraction of baseline rank IC lost: the latest settled "
            "date's Spearman IC against the mean of the earlier settled dates'; the row "
            "reports the worst arm per horizon. Settlement needs horizon_trading_days "
            "sessions to pass."
        ),
        "decay_by_horizon": {str(h): v for h, v in sorted(worst.items())},
        "worst_arm_by_horizon": {str(h): a for h, a in sorted(worst_arm_by_horizon.items())},
        "decay_by_arm": {a: {str(h): v for h, v in d.items()} for a, d in decay_by_arm.items()},
        "current_ic_by_arm": {
            a: {str(h): v for h, v in d.items()} for a, d in current_by_arm.items()
        },
        "baseline_ic_by_arm": {
            a: {str(h): v for h, v in d.items()} for a, d in baseline_by_arm.items()
        },
        "settled_dates_too_few_by_arm": {
            a: {str(h): n for h, n in d.items()} for a, d in thin.items()
        },
    }
    if not worst:
        document["unmeasured_reason"] = (
            "no arm has two or more settled cross-sections at any horizon on or before "
            f"{trading_day.isoformat()}; IC decay needs a baseline and a current reading, "
            "and settlement needs horizon_trading_days sessions to pass"
        )
    return document


def compute_drift_inputs(
    store: Store,
    trading_day: dt.date,
    *,
    feature_version: str = DEFAULT_FEATURE_VERSION,
    slots: Sequence[str] = DRIFT_SLOTS,
    reference_sessions: int = REFERENCE_SESSIONS,
    catalog: Sequence[FeatureSpec] | None = None,
) -> DriftInputs:
    """The three drift input documents for ``trading_day``, from the store. ``catalog`` is the
    `FeatureSpec` sequence, because each column's declared `market_wide` picks its comparison.
    """
    if catalog is None:
        from crucible.features import CATALOG  # noqa: PLC0415 - one call site

        catalog = CATALOG
    sources: list[str] = []
    features = _features_input(
        store,
        trading_day,
        version=feature_version,
        reference_sessions=reference_sessions,
        catalog=catalog,
        sources=sources,
    )
    predictions = _predictions_input(
        store, trading_day, slots=slots, reference_sessions=reference_sessions, sources=sources
    )
    ic = _ic_input(store, trading_day, slots=slots, sources=sources)
    return DriftInputs(
        features=features, predictions=predictions, ic=ic, sources=tuple(dict.fromkeys(sources))
    )
