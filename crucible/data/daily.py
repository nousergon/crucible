"""`crucible data.daily`: compile one trading day's inputs (plan §4.3, §9.7, §4.12).

* ``data/{trading_day}/panel.parquet``: the compiled price panel over the trailing window the
  feature layer needs, including every DEPARTED name's history over it
  (`alpha-engine-config-I12287`);
* ``data/{trading_day}/coverage.json``: what was read, from which source, under which snapshot,
  with coverage figures;
* ``features/{version}/{trading_day}.parquet`` plus its registry: the materialized feature layer
  (§10.4), so R and M never compute features from different code.

**A missing source is `status: failed`, never a zero-fill.** `PriceSource` raises, and no branch
here writes a partial panel.

Coverage is a MetricRecord with a declared baseline, and a day below the floor FAILS: a panel
covering a third of the universe is well formed and says nothing. **`expected_symbols` is
mandatory** because it is that ratio's denominator; a run without one raises
:class:`UndeclaredUniverseError` before it reads a source.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

from crucible.calendar import assert_trading_day
from crucible.data.point_in_time import GROUP_COVERAGE_FLOOR_RATIO, PointInTimeSource
from crucible.data.sources import MissingSourceError, PriceSource
from crucible.documents import load_store_document
from crucible.features import (
    build_features,
    catalog_column_depths,
    min_panel_trading_days,
    registry_payload,
)
from crucible.keys import (
    coverage_key,
    data_panel_key,
    declared_universe_prefix,
    feature_registry_key,
    features_key,
    parse_manifest_key,
    runs_prefix,
)
from crucible.slots import attribution_factor_symbols, declared_benchmark_symbols
from crucible.store import sha256_hex

if TYPE_CHECKING:
    import pandas as pd

    from crucible.runner import RunContext
    from crucible.store import Store

__all__ = [
    "CALENDAR_DAYS_PER_TRADING_DAY",
    "COVERAGE_FLOOR_RATIO",
    "DEFAULT_LOOKBACK_DAYS",
    "MIN_PANEL_TRADING_DAYS",
    "FIT_JOB",
    "CoverageError",
    "FittedDayRewriteError",
    "PanelDepthError",
    "UndeclaredUniverseError",
    "fits_that_read",
    "refuse_rewriting_a_fitted_day",
    "run_daily",
    "serialize_panel",
    "write_panel",
]

#: Sessions of history needed before EVERY catalogue column is computable, read from the producer
#: that declares it (`crucible.features.min_panel_trading_days`).
MIN_PANEL_TRADING_DAYS = min_panel_trading_days()

#: Calendar days per trading day, used ONLY to size the vendor request; the panel returned is then
#: measured in SESSIONS. The worst measured ratio over 313 sessions is 1.470, and 1.55 carries the
#: margin.
CALENDAR_DAYS_PER_TRADING_DAY = 1.55

#: The trailing window requested from the price source, in CALENDAR days, the unit every vendor
#: range takes.
#:
#: Derived, never a literal: a hard-coded 400 was shorter than the deepest column needs, and left
#: that column null for every ticker on every session (`alpha-engine-config-I10688`).
DEFAULT_LOOKBACK_DAYS = math.ceil(MIN_PANEL_TRADING_DAYS * CALENDAR_DAYS_PER_TRADING_DAY)

#: A day covering less of the expected universe than this FAILS.
COVERAGE_FLOOR_RATIO = 0.90


class CoverageError(RuntimeError):
    """The panel was readable but too thin to compute on."""


class PanelDepthError(RuntimeError):
    """The panel covered the universe but too FEW SESSIONS to compute on.

    Coverage can read 1.00 while the window is shallower than the deepest column needs, which
    leaves that column NULL FOR EVERY TICKER. A column may be null because a TICKER lacks
    history, never because the producer asked for too little.
    """


class UndeclaredUniverseError(RuntimeError):
    """The run declared no expected universe, so the coverage floor could not fire. Raised, because
    such a run cannot detect a partial universe at all.
    """


class FittedDayRewriteError(RuntimeError):
    """The compile would change a feature day the serving fit was trained on.

    `serve.daily` rebuilds the week's fit from the inputs that fit recorded and
    refuses to serve when the rebuild does not reproduce the published
    predictions. A feature day rewritten after the fit is therefore a broken
    serve on every session until the week is refit: measured 2026-11-30, when a
    rerun of `data.daily` for 11-27 rewrote the day the 11-27 fit had read and
    `serve.daily` m failed (aec#16381). Refused rather than recorded: the write
    is the fault, and nothing downstream can undo it. A deliberate rewrite
    passes `--rewrite-fitted-day` and then refits the week.
    """


#: The job whose manifests record what each week's fit read.
FIT_JOB = "experiment.run"


def fits_that_read(store: Store, feature_key: str, trading_day: dt.date) -> list[tuple[str, str]]:
    """``(fit manifest, recorded sha256)`` for each current fit that read ``feature_key``.

    Only the NEWEST fit week on or after ``trading_day`` whose fits recorded
    the day counts: it is the one serving, and the one `serve.daily` rebuilds.
    A newer week whose fits did not read the day (the U and R fits of a week
    whose M fit has not run yet, or failed) does not hide the older M fit that
    did. A superseded fit (its discriminator carries a ``.``, as in
    ``m.superseded-...``) serves nothing. A compile of a day after the newest
    fit week lists once and reads nothing.
    """
    day = trading_day.isoformat()
    weeks: dict[str, list[str]] = {}
    for key in store.list_keys(runs_prefix(FIT_JOB)):
        parsed = parse_manifest_key(key)
        if parsed is None:
            continue
        job, week, discriminator = parsed
        if job != FIT_JOB or discriminator is None or "." in discriminator or week < day:
            continue
        weeks.setdefault(week, []).append(key)
    for week in sorted(weeks, reverse=True):
        found: list[tuple[str, str]] = []
        for key in sorted(weeks[week]):
            manifest = load_store_document(store, key)
            inputs = manifest.get("inputs")
            for item in cast("list[object]", inputs) if isinstance(inputs, list) else []:
                if isinstance(item, dict):
                    entry = cast("dict[str, object]", item)
                    if entry.get("key") == feature_key:
                        found.append((key, str(entry.get("sha256") or "no recorded hash")))
        if found:
            return found
    return []


def refuse_rewriting_a_fitted_day(
    ctx: RunContext,
    feature_key: str,
    payload: bytes,
    trading_day: dt.date,
    *,
    rewrite_fitted_day: bool,
) -> None:
    """Raise :class:`FittedDayRewriteError` when ``payload`` would change a fitted day."""
    new = sha256_hex(payload)
    changed = [
        (key, sha) for key, sha in fits_that_read(ctx.store, feature_key, trading_day) if sha != new
    ]
    if not changed:
        return
    named = ", ".join(f"{key} (read {sha[:12]})" for key, sha in changed)
    if not rewrite_fitted_day:
        raise FittedDayRewriteError(
            f"{feature_key} would change from what the serving fit read: {named}; this "
            f"compile writes {new[:12]}. serve.daily rebuilds that fit from its recorded "
            "inputs, so the rewrite would fail every session until the week is refit "
            "(aec#16381). Nothing was written. To rewrite on purpose, rerun with "
            "--rewrite-fitted-day, then refit the week with experiment.run."
        )
    ctx.record_metric(
        {
            "name": "data.daily.fitted_day_rewritten",
            "module": "crucible.data.daily",
            "metric_type": "gauge",
            "value": float(len(changed)),
            "unit": "count",
            "n_floor": 0,
            "status": "WATCH",
            "status_reason": (
                f"{feature_key} rewritten on purpose under {named}; refit that week "
                "before the next serve.daily"
            ),
            "source_path": feature_key,
            "last_updated_utc": _utc_now(),
        }
    )


def serialize_panel(panel: pd.DataFrame) -> bytes:
    """``panel`` as the exact parquet bytes :func:`write_panel` writes."""
    import io

    buffer = io.BytesIO()
    # `index=False` and a fixed compression so the same panel serializes to the same bytes, which
    # the replay gate relies on.
    panel.to_parquet(buffer, index=False, compression="snappy")
    return buffer.getvalue()


def write_panel(
    ctx: RunContext, panel: pd.DataFrame, key: str, payload: bytes | None = None
) -> bytes:
    """Serialize ``panel`` to parquet (or take ``payload``, its serialization),
    write it, and record it as an output."""
    payload = serialize_panel(panel) if payload is None else payload
    ctx.record_output(key, payload, schema_version="panel.v1")
    return payload


def run_daily(
    ctx: RunContext,
    *,
    source: PriceSource,
    point_in_time: PointInTimeSource,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    expected_symbols: list[str] | None = None,
    coverage_floor: float = COVERAGE_FLOOR_RATIO,
    strategy_dir: Path | str | None = None,
    rewrite_fitted_day: bool = False,
) -> dict[str, object]:
    """Compile the day. Called through `crucible.runner.run_job`, never directly.

    ``expected_symbols`` is the denominator of the coverage ratio and MANDATORY: a run with none
    raises :class:`UndeclaredUniverseError` before touching the source. A ratio over whatever
    arrived would always read 1.0.

    ``strategy_dir``, when given, is forwarded to `crucible.slots.attribution_factor_symbols`, so
    a local edit to the strategy tree reaches this fetch as well as the grading read.

    There is deliberately no ``feature_version`` parameter: the version is
    `feature_version(catalog)`, computed once and used for the key, the registry body and the
    parquet's attributes, so the three cannot disagree (`alpha-engine-config-I9816`).
    """
    trading_day = ctx.trading_day
    assert_trading_day(trading_day, context=f"data.daily --date {trading_day}")

    if not expected_symbols:
        raise UndeclaredUniverseError(
            f"data.daily --date {trading_day} was given no --symbols. The coverage "
            f"floor ({coverage_floor:.2f}) cannot fire without a declared universe to "
            "measure coverage against, and a run that silently skipped the floor is "
            "the 901-of-903 bug class COVERAGE_FLOOR_RATIO exists to make loud. Supply "
            "the expected universe explicitly: `crucible data.daily --symbols "
            "AAA,BBB,...`."
        )

    panel = source.load_panel(
        end=trading_day,
        lookback_days=lookback_days,
        symbols=expected_symbols,
    )

    # `PriceSource.load_panel` names an expected symbol whose whole history falls outside this
    # window rather than failing on it. Recorded unconditionally, so 0 is never mistaken for "not
    # measured".
    unlisted_in_window = sorted(getattr(panel, "attrs", {}).get("unlisted_in_window", []))
    ctx.record_metric(
        {
            "name": "symbols_unlisted_in_window",
            "module": "crucible.data.daily",
            "metric_type": "coverage",
            "value": float(len(unlisted_in_window)),
            "unit": "symbols",
            "n_floor": 0,
            "status": "OK",
            "status_reason": (
                f"{len(unlisted_in_window)} of {len(set(expected_symbols))} expected "
                f"symbol(s) have no stored history overlapping the window ending "
                f"{trading_day}"
                + (
                    f": {unlisted_in_window[:20]}{'…' if len(unlisted_in_window) > 20 else ''}"
                    if unlisted_in_window
                    else ""
                )
            ),
            "source_path": coverage_key(trading_day.isoformat()),
            "last_updated_utc": _utc_now(),
        }
    )

    # pandas ships no stubs, so the frame this mask returns is stated.
    day_rows = cast("pd.DataFrame", panel[panel["trading_day"] == trading_day])
    if day_rows.empty:
        raise MissingSourceError(
            f"source {source.name!r} returned a panel with NO rows for {trading_day} "
            f"itself (it carried {len(panel)} rows over the trailing window). The day "
            "is an NYSE session, so an absent close is an outage or an unsettled "
            "feed — not an empty market, and not something to carry forward."
        )

    observed = sorted(str(t) for t in cast("pd.Series", day_rows["ticker"]).unique())
    expected = sorted(set(expected_symbols))
    coverage_ratio: float = len(observed) / len(expected)
    absent = sorted(set(expected) - set(observed))
    coverage_reason = (
        f"{len(observed)} of {len(expected)} expected tickers closed on {trading_day}"
        + (f"; absent: {absent[:20]}{'…' if len(absent) > 20 else ''}" if absent else "")
    )
    if absent:
        ctx.record_rejected("no close on the trading day", len(absent))

    panel_sessions = int(cast("pd.Series", panel["trading_day"]).nunique())
    ctx.record_metric(
        {
            "name": "panel_depth_trading_days",
            "module": "crucible.data.daily",
            "metric_type": "coverage",
            "value": float(panel_sessions),
            "unit": "trading_days",
            "n_floor": 1,
            "status": "OK" if panel_sessions >= MIN_PANEL_TRADING_DAYS else "FAIL",
            "status_reason": (
                f"the trailing panel for {trading_day} carries {panel_sessions} session(s); "
                f"the feature catalogue's deepest column needs {MIN_PANEL_TRADING_DAYS}"
            ),
            "source_path": data_panel_key(trading_day.isoformat()),
            "last_updated_utc": _utc_now(),
            "baseline": float(MIN_PANEL_TRADING_DAYS),
        }
    )
    if panel_sessions < MIN_PANEL_TRADING_DAYS:
        deepest = max(
            (name for name, depth in catalog_column_depths().items() if depth > panel_sessions),
            key=lambda name: catalog_column_depths()[name],
            default="",
        )
        raise PanelDepthError(
            f"the trailing panel for {trading_day} carries {panel_sessions} session(s), "
            f"below the {MIN_PANEL_TRADING_DAYS} the feature catalogue's deepest column "
            f"needs (lookback_days={lookback_days} calendar days). Column {deepest!r} "
            "would be NULL for every ticker on this day, and so on every other day the "
            "same window was used — a column that looks computed and measured nothing. "
            "Raise `lookback_days`; the derived default "
            f"is {DEFAULT_LOOKBACK_DAYS}."
        )

    ctx.record_rows(rows_in=int(len(panel)), rows_out=int(len(panel)))
    ctx.record_metric(
        {
            "name": "universe_coverage_ratio",
            "module": "crucible.data.daily",
            "metric_type": "coverage",
            "value": coverage_ratio,
            "unit": "ratio",
            "n_floor": 1,
            "status": "OK" if coverage_ratio >= coverage_floor else "FAIL",
            "status_reason": coverage_reason,
            "source_path": coverage_key(trading_day.isoformat()),
            "last_updated_utc": _utc_now(),
            "baseline": coverage_floor,
        }
    )

    if coverage_ratio < coverage_floor:
        raise CoverageError(
            f"universe coverage {coverage_ratio:.3f} is below the floor {coverage_floor:.2f} "
            f"on {trading_day}: {coverage_reason}. A thin panel is a FAILED day, not a "
            "degraded one — every downstream gate passes on a well-formed artifact "
            "containing a third of the market."
        )

    # Panel symbols beyond the universe, fetched here so a gap fails now rather than as a grading
    # refusal later: slot benchmarks (`crucible.slots.SLOTS["s"].benchmark`) and the factor proxies
    # `strategy/slots/attribution.yaml` names. Symbols already in the universe are not refetched.
    extra_panel_symbols = sorted(
        (
            declared_benchmark_symbols()
            | attribution_factor_symbols(store=ctx.store, strategy_dir=strategy_dir)
        )
        - set(expected_symbols)
    )
    if extra_panel_symbols:
        import pandas as pd  # noqa: PLC0415 - only needed on the extra-symbol merge path

        extra_panel = source.load_panel(
            end=trading_day,
            lookback_days=lookback_days,
            symbols=extra_panel_symbols,
        )
        extra_day_rows = cast(
            "pd.DataFrame", extra_panel[extra_panel["trading_day"] == trading_day]
        )
        extra_observed_today = {
            str(t) for t in cast("pd.Series", extra_day_rows["ticker"]).unique()
        }
        extra_missing_today = sorted(set(extra_panel_symbols) - extra_observed_today)
        if extra_missing_today:
            raise MissingSourceError(
                f"symbol(s) {extra_missing_today} — declared by a slot's "
                "`SlotSpec.benchmark` or by the factor-attribution spec's "
                f"`AttributionFactorParams.factors` — have no close on {trading_day}, "
                "the day this panel covers. Each is read for the settle session "
                "exactly like any ticker's; a panel missing one is not a degraded "
                "read, it is the grading refusal this fetch exists to prevent."
            )
        panel = pd.concat([panel, extra_panel], ignore_index=True)
        panel = panel.sort_values(["trading_day", "ticker"]).reset_index(drop=True)

    # Features are built over the declared universe and its extras ONLY: M scores and U selects from
    # this cross-section, and a name that left the universe is not a candidate.
    feature_panel = panel
    panel, departed = _with_departed_history(
        ctx,
        panel,
        source=source,
        lookback_days=lookback_days,
        already=set(expected) | set(extra_panel_symbols),
    )

    panel_key = data_panel_key(trading_day.isoformat())
    write_panel(ctx, panel, panel_key)

    # The session's non-price inputs, for the DECLARED universe only, with one metric per input
    # group so a pillar that is null says why. `registry["feature_version"]` is the string used to
    # build BOTH keys below.
    point_in_time_inputs = point_in_time.load(trading_day=trading_day, symbols=expected)
    for reading in point_in_time_inputs.readings:
        reason = f"{reading.state}: {reading.detail}"
        if reading.unmeasured_fields:
            reason += f"; unmeasured field(s): {reading.unmeasured_fields}"
        ctx.record_metric(
            {
                "name": f"point_in_time_{reading.group}_coverage_ratio",
                "module": "crucible.data.daily",
                "metric_type": "coverage",
                "value": reading.covered / reading.expected if reading.expected else 0.0,
                "unit": "ratio",
                "n_floor": 0,
                "status": reading.metric_status,
                "status_reason": reason,
                "source_path": reading.snapshot or point_in_time_inputs.snapshot_id,
                "last_updated_utc": _utc_now(),
                "baseline": GROUP_COVERAGE_FLOOR_RATIO,
            }
        )

    features, catalog = build_features(feature_panel, point_in_time=point_in_time_inputs)
    registry = registry_payload(catalog)
    feature_version = registry["feature_version"]

    feature_key = features_key(feature_version, trading_day.isoformat())
    # One serialization, so the bytes the guard hashed are the bytes written.
    feature_payload = serialize_panel(features)
    refuse_rewriting_a_fitted_day(
        ctx,
        feature_key,
        feature_payload,
        trading_day,
        rewrite_fitted_day=rewrite_fitted_day,
    )
    write_panel(ctx, features, feature_key, feature_payload)

    registry_key = feature_registry_key(feature_version)
    ctx.record_output(
        registry_key,
        json.dumps(registry, indent=2, sort_keys=True).encode("utf-8"),
        schema_version="feature_registry.v1",
    )

    coverage: dict[str, object] = {
        "schema_version": "coverage.v1",
        "trading_day": trading_day.isoformat(),
        "source": source.name,
        "data_snapshot_id": source.snapshot_id(),
        "lookback_days": lookback_days,
        "rows_total": int(len(panel)),
        "rows_on_day": int(len(day_rows)),
        "tickers_on_day": observed,
        "expected_tickers": expected,
        "coverage_ratio": coverage_ratio,
        "coverage_floor": coverage_floor,
        "panel_key": panel_key,
        "departed_tickers": departed["tickers"],
        "departed_without_history": departed["without_history"],
        "features_key": feature_key,
        "feature_version": feature_version,
        "point_in_time": point_in_time_inputs.to_dict(),
    }
    ctx.record_output(
        coverage_key(trading_day.isoformat()),
        json.dumps(coverage, indent=2, sort_keys=True).encode("utf-8"),
        schema_version="coverage.v1",
    )
    return coverage


def _declared_in_window(store: Store, *, window_start: dt.date, end: dt.date) -> set[str]:
    """Every symbol a declared universe RECORDED for a session inside ``(window_start, end)`` named.
    ``end`` is excluded: that is the run's own ``expected_symbols``.

    Read from the store copies `crucible.data.universe.DeclaredUniverse.record` writes, so a
    recompile cannot depend on when it ran.
    """
    prefix = declared_universe_prefix()
    members: set[str] = set()
    for key in sorted(store.list_keys(prefix)):
        day_text = key[len(prefix) :].split("/", 1)[0]
        try:
            day = dt.date.fromisoformat(day_text)
        except ValueError as exc:
            raise ValueError(
                f"declared-universe key {key!r} does not carry an ISO trading day under "
                f"{prefix!r}; every key there is written by `declared_universe_key`"
            ) from exc
        if not window_start < day < end:
            continue
        document = load_store_document(store, key)
        members.update(str(symbol) for symbol in document["symbols"])
    return members


def _with_departed_history(
    ctx: RunContext,
    panel: pd.DataFrame,
    *,
    source: PriceSource,
    lookback_days: int,
    already: set[str],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """``panel`` plus the window's history for every name that LEFT the universe
    (`alpha-engine-config-I12287`), so a grade over the window does not read survivors only.

    The departed set is every name an earlier session's RECORDED declaration named
    (:func:`_declared_in_window`), plus every name the source RETAINS after pruning it from the
    live listing (`PriceSource.retained_symbols`).

    Departed names never enter the coverage denominator or the feature cross-section. One the
    source holds no history for is NAMED in the coverage record and in a metric; the S grade
    reads that list.
    """
    trading_day = ctx.trading_day
    window_start = trading_day - dt.timedelta(days=lookback_days)
    candidates = _declared_in_window(ctx.store, window_start=window_start, end=trading_day)
    candidates |= set(source.retained_symbols(end=trading_day, lookback_days=lookback_days))
    departed = source.load_departed(
        end=trading_day,
        lookback_days=lookback_days,
        symbols=sorted(candidates - already),
    )
    tickers = sorted(str(t) for t in cast("pd.Series", departed.panel["ticker"]).unique())
    without = sorted(departed.without_history)
    for name, names, reason in (
        (
            "departed_symbols_in_panel",
            tickers,
            "name(s) that left the declared universe carry history in the panel ending",
        ),
        (
            "departed_symbols_without_history",
            without,
            "name(s) that left the declared universe have NO stored history in any "
            "library for the window ending",
        ),
    ):
        # Recorded unconditionally. OK, not FAIL: a departed name is outside the coverage
        # denominator, and the S grade refuses any HELD name without a return series.
        ctx.record_metric(
            {
                "name": name,
                "module": "crucible.data.daily",
                "metric_type": "coverage",
                "value": float(len(names)),
                "unit": "symbols",
                "n_floor": 0,
                "status": "OK",
                "status_reason": (
                    f"{len(names)} {reason} {trading_day}"
                    + (f": {names[:20]}{'…' if len(names) > 20 else ''}" if names else "")
                ),
                "source_path": coverage_key(trading_day.isoformat()),
                "last_updated_utc": _utc_now(),
            }
        )
    if tickers:
        import pandas as pd  # noqa: PLC0415 - only needed on the departed merge path

        panel = pd.concat([panel, departed.panel], ignore_index=True)
        panel = panel.sort_values(["trading_day", "ticker"]).reset_index(drop=True)
    return panel, {"tickers": tickers, "without_history": without}


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
