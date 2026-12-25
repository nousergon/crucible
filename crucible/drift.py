"""Three drift metrics, with control bands, as rendered rows and never pages (plan §10 component 5).

    feature_psi_max_ratio        features now vs the training window
    prediction_psi_ratio         the prediction distribution now vs then
    ic_decay_ratio               IC by horizon, now vs its own baseline

An arm can be healthy while its inputs shift underneath it: nothing fails, so nothing fires.

**Rows, not pages.** A drifting feature is a number to look at, not an outage; §4.6 has exactly
two page conditions.

**Bands, not thresholds.** The row's status is where the value sits in its band.

**No numpy**, so there is one less thing to install and pin.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BANDS",
    "Band",
    "DEFAULT_BINS",
    "PSI_EPSILON",
    "Band",
    "drift_metrics",
    "feature_psi",
    "ic_decay",
    "psi",
]

#: Ten equal-mass bins cut on the REFERENCE sample. Equal-width bins would put a long-tailed feature
#: in one bin and report a PSI of zero forever.
DEFAULT_BINS = 10

#: Floor for an empty bin's proportion, or one emptied bin would send PSI to infinity. Fixed, so the
#: number is comparable across cycles of different N.
PSI_EPSILON = 1e-4


@dataclass(frozen=True)
class Band:
    """A control band: below ``watch`` is OK, above ``breach`` is BREACH. Two edges, because "it
    moved a bit" and "it is a different distribution" are different operator actions.
    """

    watch: float
    breach: float
    rationale: str

    def status(self, value: float | None) -> str:
        """`OK` / `WATCH` / `BREACH`, or `UNREPORTED` for no value, never a silent green."""
        if value is None or math.isnan(value):
            return "UNREPORTED"
        if value >= self.breach:
            return "BREACH"
        if value >= self.watch:
            return "WATCH"
        return "OK"


#: The declared bands. PSI's 0.10 / 0.25 pair is the usual credit-risk convention, not fitted to
#: current data. IC decay is the fraction of baseline IC lost.
BANDS: dict[str, Band] = {
    "feature_psi_max_ratio": Band(
        watch=0.10,
        breach=0.25,
        rationale=(
            "The conventional PSI reading: <0.10 no material shift, 0.10-0.25 a shift "
            "worth looking at, >0.25 a different population. Adopted unchanged rather "
            "than fitted to observed data — a band fitted to current data can never be "
            "breached by current data."
        ),
    ),
    "prediction_psi_ratio": Band(
        watch=0.10,
        breach=0.25,
        rationale=(
            "Same scale as the feature band on purpose. A prediction distribution that "
            "has moved while the features have not is a model-side change; the two rows "
            "are only comparable if their bands are."
        ),
    ),
    "ic_decay_ratio": Band(
        watch=0.50,
        breach=0.75,
        rationale=(
            "Fraction of baseline IC LOST. 0.50 means half the measured edge is gone at "
            "that horizon. Expressed as a loss ratio so the band does not depend on the "
            "absolute IC, which differs by an order of magnitude between slots."
        ),
    ),
}


def _equal_mass_edges(reference: Sequence[float], bins: int) -> list[float]:
    """Bin edges at equal quantiles of the reference sample."""
    ordered = sorted(reference)
    n = len(ordered)
    edges: list[float] = []
    for i in range(1, bins):
        idx = min(n - 1, max(0, int(round(i * n / bins)) - 1))
        edges.append(ordered[idx])
    # Duplicate edges would make empty bins that hit the epsilon floor and inflate PSI for a
    # low-cardinality feature.
    deduped: list[float] = []
    for e in edges:
        if not deduped or e > deduped[-1]:
            deduped.append(e)
    return deduped


def _proportions(sample: Sequence[float], edges: Sequence[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for value in sample:
        placed = len(edges)
        for i, edge in enumerate(edges):
            if value <= edge:
                placed = i
                break
        counts[placed] += 1
    total = len(sample)
    return [max(c / total, PSI_EPSILON) for c in counts]


def psi(
    reference: Sequence[float],
    current: Sequence[float],
    *,
    bins: int = DEFAULT_BINS,
) -> float:
    """Population Stability Index of ``current`` against ``reference``. Raises on an empty sample: a
    PSI of zero for a feature that produced nothing would report health from missing data.
    """
    if not reference:
        raise ValueError("PSI needs a reference sample; an empty one measures nothing")
    if not current:
        raise ValueError(
            "PSI needs a current sample. A feature that produced no rows this cycle is "
            "a lineage failure to be reported as one, not a stable distribution."
        )
    edges = _equal_mass_edges(reference, bins)
    ref_p = _proportions(reference, edges)
    cur_p = _proportions(current, edges)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p, strict=True))


def feature_psi(
    training: dict[str, Sequence[float]],
    live: dict[str, Sequence[float]],
    *,
    bins: int = DEFAULT_BINS,
) -> dict[str, float]:
    """PSI per feature, training window vs live. A feature present in training and absent live is a
    **KeyError**, never a skipped row.
    """
    out: dict[str, float] = {}
    for name in sorted(training):
        if name not in live:
            raise KeyError(
                f"feature {name!r} is in the training window and absent from the live "
                "sample. A feature that vanished is the largest drift there is, and "
                "skipping it would render the row green."
            )
        out[name] = psi(training[name], live[name], bins=bins)
    return out


def ic_decay(current: dict[int, float], baseline: dict[int, float]) -> dict[int, float]:
    """Fraction of baseline IC lost, per horizon.

    ``1 - current/baseline``, clamped at 0 below, because an IC that IMPROVED is not decay. A
    sign flip reports a loss above 1.0, which is correct: the signal is backwards.
    """
    out: dict[int, float] = {}
    for horizon in sorted(baseline):
        if horizon not in current:
            raise KeyError(
                f"horizon {horizon} has a baseline IC and no current one. A horizon "
                "that stopped being measured renders green if it is skipped."
            )
        base = baseline[horizon]
        if base == 0:
            raise ValueError(
                f"horizon {horizon} has a baseline IC of exactly zero, so decay from it "
                "is undefined. A baseline of no edge is not a baseline."
            )
        out[horizon] = max(0.0, 1.0 - (current[horizon] / base))
    return out


def _record(
    name: str,
    value: float | None,
    *,
    unit: str,
    now: dt.datetime,
    source_path: str,
    detail: str,
    horizon: int | None = None,
) -> dict[str, Any]:
    band = BANDS[name]
    status = band.status(value)
    record: dict[str, Any] = {
        "name": name,
        "module": "crucible.drift",
        "metric_type": "drift",
        "value": None if value is None else float(value),
        "unit": unit,
        "n_floor": 0,
        "status": status,
        "status_reason": (
            f"{detail} Band: OK < {band.watch:g} <= WATCH < {band.breach:g} <= BREACH. "
            f"{band.rationale}"
        ),
        "source_path": source_path,
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": {"watch": band.watch, "breach": band.breach},
    }
    if horizon is not None:
        record["horizon_trading_days"] = horizon
    return record


def drift_metrics(
    *,
    trading_day: dt.date,
    feature_psi_by_name: dict[str, float],
    prediction_psi: float | None,
    ic_decay_by_horizon: dict[int, float],
    now: dt.datetime | None = None,
    unmeasured_reasons: dict[str, str] | None = None,
    feature_method_by_name: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """The three MetricRecords, one per cycle. Per-feature numbers go in the row's `detail`, never
    in rows of their own.

    ``unmeasured_reasons``: per input (`features` / `predictions` / `ic`), WHY a value is absent,
    carried onto the `UNREPORTED` row's `status_reason`.

    ``feature_method_by_name``: per feature, which of `drift_inputs`'s two comparisons produced
    its PSI, named on the worst feature's `detail`. Optional, for older input documents.

    ``prediction_psi`` may be `None`: present but not measured is a legitimate absence.

    Raises :class:`ValueError` when all three records would render `UNREPORTED`.
    """
    moment = now or dt.datetime.now(dt.UTC)
    day = trading_day.isoformat()
    reasons = unmeasured_reasons or {}
    methods = feature_method_by_name or {}

    worst_feature, worst_value = (
        max(feature_psi_by_name.items(), key=lambda kv: kv[1])
        if feature_psi_by_name
        else (None, None)
    )
    worst_horizon, worst_decay = (
        max(ic_decay_by_horizon.items(), key=lambda kv: kv[1])
        if ic_decay_by_horizon
        else (None, None)
    )
    worst_feature_method = methods.get(worst_feature) if worst_feature is not None else None

    records = [
        _record(
            "feature_psi_max_ratio",
            worst_value,
            unit="psi",
            now=moment,
            # Display text, not a store key. The real key is `crucible.keys.drift_input_key`'s
            # `drift/{day}/input_{name}.json`.
            source_path=f"drift/{day}/features.json",
            detail=(
                f"Worst of {len(feature_psi_by_name)} feature(s): "
                f"{worst_feature} at {worst_value:.4f}"
                + (f" ({worst_feature_method})." if worst_feature_method else ".")
                if worst_feature is not None
                else reasons.get("features", "No features were compared, so nothing was measured.")
            ),
        ),
        _record(
            "prediction_psi_ratio",
            prediction_psi,
            unit="psi",
            now=moment,
            # Display text, not a store key, as above.
            source_path=f"drift/{day}/predictions.json",
            detail=(
                f"Prediction distribution against the training window: {prediction_psi:.4f}."
                if prediction_psi is not None and not math.isnan(prediction_psi)
                else reasons.get("predictions", "The prediction distribution was not measured.")
            ),
        ),
        _record(
            "ic_decay_ratio",
            worst_decay,
            unit="ratio",
            now=moment,
            # Display text, not a store key, as above.
            source_path=f"drift/{day}/ic.json",
            detail=(
                f"Worst horizon: {worst_horizon} trading days, "
                f"{worst_decay:.4f} of baseline IC lost."
                if worst_horizon is not None
                else reasons.get("ic", "No horizons were compared, so nothing was measured.")
            ),
            horizon=worst_horizon,
        ),
    ]

    # Inputs can be present and empty, which passes a file-existence check. Raising here, where
    # every status is known, stops such a run from recording `ok` over nothing.
    if all(r["status"] == "UNREPORTED" for r in records):
        raise ValueError(
            f"drift {day}: all three metrics carry no value — zero features were "
            "compared, zero horizons were compared, and the prediction distribution "
            "was not measured. Inputs were structurally present but empty, which is "
            "the same failure as absent inputs wearing a different shape, and this "
            "run must not exit `ok` over it."
        )
    return records
