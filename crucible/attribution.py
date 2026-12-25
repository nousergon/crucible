"""Factor-neutral performance attribution: beta, sector, size and residual
(`alpha-engine-config-I10501`).

WIRING, not a second implementation: the OLS regression, the shrunk factor covariance and the
risk decomposition come from `nousergon_lib.quant.factor_risk`. This module adds a factor spec
read from the private strategy tree, the realized-return decomposition, and the
`factor_attribution.v1` evidence document. It is not `crucible/report.py`'s `attribution.v1`, a
per-stage status table.

**Return decomposition, in the OLS model's own units.** For each holding ``y = a + B·x + e``, so
summed over the window ``Σy = n·a + B·Σx + Σe``. The portfolio exposure ``x_p = Bᵀw`` times the
summed factor returns is what each factor is credited with; the rest of the *realized* return is
`residual_alpha`. The loadings may be fit over a longer window than the one attributed
(`attributed_factor_returns`). The gross return is the caller's own measured figure, so the parts
tie to what was actually earned.

**Data provenance.** Every return series is read by the caller through
`crucible.data.sources.PriceSource`; this module takes plain ``{name: return_series}`` mappings.

`crucible/slots/strategy.py::grade` is the producer and
`crucible/gate.py::_clause_factor_neutral_attribution` the reader.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from nousergon_lib.quant.factor_risk import estimate_factor_model, portfolio_risk

__all__ = [
    "ATTRIBUTION_FACTOR_CATEGORIES",
    "ATTRIBUTION_METRIC_NAME",
    "FACTOR_ATTRIBUTION_SCHEMA_VERSION",
    "AttributionFactorParams",
    "AttributionParamsError",
    "FactorDef",
    "attribution_metric_record",
    "compute_factor_attribution",
    "factor_return_series",
    "load_attribution_params",
    "load_attribution_params_from_store",
    "manifest_records_factor_attribution",
    "params_digest",
]

#: The three factor categories. The residual is not one: it is what these do not span.
ATTRIBUTION_FACTOR_CATEGORIES: tuple[str, ...] = ("beta", "sector", "size")

FACTOR_ATTRIBUTION_SCHEMA_VERSION = "factor_attribution.v1"

#: The metric row name a gate clause matches on.
ATTRIBUTION_METRIC_NAME = "factor_attribution"

_SCHEMA_PATH = Path(__file__).parent / "schemas" / f"{FACTOR_ATTRIBUTION_SCHEMA_VERSION}.json"


def _evidence_validator() -> Draft202012Validator:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


class AttributionParamsError(ValueError):
    """The strategy-tree attribution factor spec is absent or malformed."""


@dataclass(frozen=True)
class FactorDef:
    """One named factor: its category, and the ETF proxy or proxies that source it.

    ``proxy`` alone is a raw return series. With ``short_proxy`` the factor is a long/short
    SPREAD, ``proxy`` minus ``short_proxy`` per session, which is how a style premium such as
    size is defined.
    """

    category: str
    proxy: str
    short_proxy: str | None = None

    def __post_init__(self) -> None:
        if self.category not in ATTRIBUTION_FACTOR_CATEGORIES:
            raise AttributionParamsError(
                f"factor category {self.category!r} is not one of {ATTRIBUTION_FACTOR_CATEGORIES}"
            )
        if not self.proxy:
            raise AttributionParamsError("a factor's proxy ticker must be non-empty")
        if self.short_proxy is not None:
            if not self.short_proxy:
                raise AttributionParamsError(
                    "a factor's short_proxy, if given, must be non-empty — omit the key "
                    "entirely for a raw (non-spread) factor rather than passing an empty one"
                )
            if self.short_proxy == self.proxy:
                raise AttributionParamsError(
                    f"factor's short_proxy {self.short_proxy!r} is the same ticker as its "
                    f"proxy {self.proxy!r}; a spread of a ticker against itself is always "
                    "zero and not the premium anyone intended to express"
                )


@dataclass(frozen=True)
class AttributionFactorParams:
    """The factor spec a window is attributed against: strategy edge, not code.

    ``factors`` maps a factor name to its :class:`FactorDef`. The tickers live in the private
    strategy tree; this module declares the SHAPE and refuses a spec short of a category.
    """

    factors: dict[str, FactorDef]
    benchmark_proxy: str
    shrinkage: str = "ledoit_wolf"

    def __post_init__(self) -> None:
        if not self.factors:
            raise AttributionParamsError(
                "an attribution factor spec with no factors cannot decompose anything"
            )
        present = {f.category for f in self.factors.values()}
        missing = [c for c in ATTRIBUTION_FACTOR_CATEGORIES if c not in present]
        if missing:
            noun = "category" if len(missing) == 1 else "categories"
            raise AttributionParamsError(
                f"the attribution factor spec is missing {noun} {missing}; the phase-3 "
                "deliverable names beta, sector and size and a spec silently short one "
                "would decompose against fewer factors than it claims to."
            )
        if not self.benchmark_proxy:
            raise AttributionParamsError("benchmark_proxy must be a non-empty ticker")
        if self.shrinkage not in ("ledoit_wolf", "sample"):
            raise AttributionParamsError(
                f"shrinkage must be 'ledoit_wolf' or 'sample', got {self.shrinkage!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        factors: dict[str, Any] = {}
        for name, fd in sorted(self.factors.items()):
            row: dict[str, Any] = {"category": fd.category, "proxy": fd.proxy}
            if fd.short_proxy is not None:
                row["short_proxy"] = fd.short_proxy
            factors[name] = row
        return {
            "benchmark_proxy": self.benchmark_proxy,
            "shrinkage": self.shrinkage,
            "factors": factors,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, source: str) -> AttributionFactorParams:
        if "factors" not in payload or not isinstance(payload["factors"], Mapping):
            raise AttributionParamsError(f"{source}: expected an 'attribution.factors' mapping")
        if "benchmark_proxy" not in payload:
            raise AttributionParamsError(f"{source}: 'attribution.benchmark_proxy' is required")
        factors: dict[str, FactorDef] = {}
        for name, block in payload["factors"].items():
            if not isinstance(block, Mapping) or "category" not in block or "proxy" not in block:
                raise AttributionParamsError(
                    f"{source}: factor {name!r} must declare both 'category' and 'proxy'"
                )
            category = str(block["category"])
            proxy = str(block["proxy"])
            short_proxy_raw = block.get("short_proxy")
            short_proxy = str(short_proxy_raw) if short_proxy_raw is not None else None
            factors[str(name)] = FactorDef(category=category, proxy=proxy, short_proxy=short_proxy)
        return cls(
            factors=factors,
            benchmark_proxy=str(payload["benchmark_proxy"]),
            shrinkage=str(payload.get("shrinkage", "ledoit_wolf")),
        )


def load_attribution_params(path: Path | str) -> AttributionFactorParams:
    """Read the attribution factor spec from the private strategy tree. An absent file RAISES: this
    repository has no default spec.
    """
    resolved = Path(path)
    if not resolved.exists():
        raise AttributionParamsError(
            f"no attribution factor spec at {resolved}. The beta/sector/size ETF proxy "
            "list is strategy edge and lives in the private strategy tree; there is no "
            "default this repository can invent."
        )
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or "attribution" not in payload:
        raise AttributionParamsError(
            f"{resolved}: expected a mapping carrying an 'attribution' block; "
            "the file declares none."
        )
    return AttributionFactorParams.from_mapping(payload["attribution"], source=str(resolved))


def load_attribution_params_from_store(
    *,
    store: Any | None = None,
    strategy_dir: Path | str | None = None,
) -> AttributionFactorParams:
    """The attribution factor spec, from a checkout or the synced store. As in
    `crucible.portfolio.load_portfolio_params_from_store`, a configured ``strategy_dir`` wins,
    and a box with no checkout reads the store.
    """
    if strategy_dir is not None:
        return load_attribution_params(Path(strategy_dir) / "slots" / "attribution.yaml")
    if store is None:
        raise ValueError(
            "load_attribution_params_from_store needs either a store or a strategy_dir"
        )
    from crucible.keys import strategy_slot_key  # noqa: PLC0415 - avoids a cycle

    key = strategy_slot_key("attribution")
    if not store.exists(key):
        raise AttributionParamsError(
            f"no attribution factor spec at store key {key!r}. The beta/sector/size ETF "
            "proxy list is strategy edge and lives in the private strategy tree; there is "
            "no default this repository can invent."
        )
    payload = yaml.safe_load(store.get_bytes(key).decode("utf-8"))
    if not isinstance(payload, Mapping) or "attribution" not in payload:
        raise AttributionParamsError(
            f"{key}: expected a mapping carrying an 'attribution' block; the file declares none."
        )
    return AttributionFactorParams.from_mapping(payload["attribution"], source=key)


def factor_return_series(
    fdef: FactorDef, proxy_returns: Mapping[str, Sequence[float]]
) -> list[float]:
    """The per-session return series ``fdef``'s exposure is measured against: the long leg, minus
    the short leg when ``short_proxy`` is set.

    ``proxy_returns`` maps ticker to return series. The one place a spread is built, so no caller
    can use the long leg alone.
    """
    long_series = proxy_returns[fdef.proxy]
    if fdef.short_proxy is None:
        return list(long_series)
    short_series = proxy_returns[fdef.short_proxy]
    if len(long_series) != len(short_series):
        raise ValueError(
            f"{fdef.proxy!r} has {len(long_series)} observations but its short leg "
            f"{fdef.short_proxy!r} has {len(short_series)}; a spread needs both legs "
            "aligned to the same sessions."
        )
    return [long - short for long, short in zip(long_series, short_series, strict=True)]


def params_digest(params: AttributionFactorParams) -> str:
    """A stable digest over the factor spec — see `crucible.portfolio.params_digest`."""
    canonical = json.dumps(params.to_dict(), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_factor_attribution(
    *,
    trading_day: str,
    window_sessions: int,
    holding_returns: Mapping[str, Sequence[float]],
    weights: Mapping[str, float],
    factor_returns: Mapping[str, Sequence[float]],
    params: AttributionFactorParams,
    gross_return: float,
    cost_bps_total: float,
    attributed_factor_returns: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Fit the factor model through `nousergon_lib.quant.factor_risk` and decompose.

    ``holding_returns`` and ``factor_returns`` are ``{name: daily_return_series}`` maps, every
    series exactly ``window_sessions`` long and aligned to the same trading days.

    ``gross_return`` is the caller's measured portfolio return over the window;
    ``cost_bps_total`` is the charge `crucible.portfolio.portfolio_evidence` records, carried so
    gross and net tie to one number.

    ``attributed_factor_returns`` separates the window the model is FIT over from the sessions
    the return is ATTRIBUTED over (`alpha-engine-config-I11964`): it maps every factor to its
    return on exactly the sessions ``gross_return`` was earned on. A book that earns fewer
    sessions than there are factors needs it. Absent, the two windows are the same.

    ``window_sessions`` is always the FIT window. Returns the validated `factor_attribution.v1`
    document.
    """
    if window_sessions < 1:
        raise ValueError(
            f"attribution over {window_sessions} sessions; a window that spans no "
            "session produced no evidence and must not be recorded as though it had"
        )
    factor_names = set(params.factors)
    given_names = set(factor_returns)
    if factor_names != given_names:
        missing = sorted(factor_names - given_names)
        extra = sorted(given_names - factor_names)
        raise ValueError(
            f"factor_returns does not match the attribution spec's factors "
            f"(missing={missing}, extra={extra}). A factor the spec names but that "
            "carries no return series would be silently dropped from the model."
        )
    for name, series in factor_returns.items():
        if len(series) != window_sessions:
            raise ValueError(
                f"factor {name!r} has {len(series)} observations, expected {window_sessions}"
            )
    for ticker, series in holding_returns.items():
        if len(series) != window_sessions:
            raise ValueError(
                f"holding {ticker!r} has {len(series)} observations, expected {window_sessions}"
            )

    if attributed_factor_returns is None:
        attributed_factor_returns = factor_returns
    elif set(attributed_factor_returns) != factor_names:
        missing = sorted(factor_names - set(attributed_factor_returns))
        extra = sorted(set(attributed_factor_returns) - factor_names)
        raise ValueError(
            f"attributed_factor_returns does not match the attribution spec's factors "
            f"(missing={missing}, extra={extra}). A factor with no return over the "
            "attributed sessions would be credited nothing, silently."
        )
    attributed_lengths = {len(series) for series in attributed_factor_returns.values()}
    if len(attributed_lengths) != 1 or 0 in attributed_lengths:
        raise ValueError(
            "attributed_factor_returns must give every factor the same, non-zero number of "
            f"sessions; got lengths {sorted(attributed_lengths)}"
        )

    model = estimate_factor_model(holding_returns, factor_returns, shrinkage=params.shrinkage)
    risk = portfolio_risk(model, weights)
    exposures: dict[str, float] = risk["factor_exposures"]

    factor_rows: list[dict[str, Any]] = []
    category_totals = {c: 0.0 for c in ATTRIBUTION_FACTOR_CATEGORIES}
    explained_return = 0.0
    for name in sorted(params.factors):
        fdef = params.factors[name]
        exposure = float(exposures[name])
        # Additive in-model contribution: exposure × the factor's summed return over the ATTRIBUTED
        # sessions (see the module docstring).
        contribution = exposure * float(sum(attributed_factor_returns[name]))
        category_totals[fdef.category] += contribution
        explained_return += contribution
        row: dict[str, Any] = {
            "name": name,
            "category": fdef.category,
            "proxy": fdef.proxy,
        }
        if fdef.short_proxy is not None:
            row["short_proxy"] = fdef.short_proxy
        row["exposure"] = exposure
        row["contribution_return"] = contribution
        factor_rows.append(row)

    residual_alpha = float(gross_return) - explained_return
    net_return = float(gross_return) - float(cost_bps_total) / 1.0e4

    document = {
        "schema_version": FACTOR_ATTRIBUTION_SCHEMA_VERSION,
        "trading_day": trading_day,
        "engine": "crucible.attribution",
        "window_sessions": int(window_sessions),
        "factors": factor_rows,
        "category_totals": {
            "beta": category_totals["beta"],
            "sector": category_totals["sector"],
            "size": category_totals["size"],
            "residual": residual_alpha,
        },
        "gross_return": float(gross_return),
        "net_return": net_return,
        "cost_bps_total": float(cost_bps_total),
        "residual_alpha": residual_alpha,
        "risk": {
            "total_vol": float(risk["total_vol"]),
            "factor_vol": float(risk["factor_vol"]),
            "idio_vol": float(risk["idio_vol"]),
        },
        "model": {
            "shrinkage": params.shrinkage,
            "n_obs": int(window_sessions),
            "n_factors": len(params.factors),
            "n_holdings": len(holding_returns),
        },
        "params_digest": params_digest(params),
    }
    errors = sorted(_evidence_validator().iter_errors(document), key=lambda e: list(e.path))
    if errors:
        paths = "; ".join(
            f"{'/'.join(str(part) for part in e.path) or '<root>'}: {e.message}" for e in errors
        )
        raise ValueError(
            f"factor attribution evidence does not satisfy "
            f"{FACTOR_ATTRIBUTION_SCHEMA_VERSION}: {paths}"
        )
    return document


def attribution_metric_record(evidence: Mapping[str, Any], *, now_utc: str) -> dict[str, Any]:
    """The manifest metric row carrying the factor-attribution evidence, as
    `crucible.portfolio.portfolio_metric_record` does. ``now_utc`` is passed, never read from a
    clock.
    """
    return {
        "name": ATTRIBUTION_METRIC_NAME,
        "module": "crucible.attribution",
        "metric_type": "attribution",
        "n_floor": 1,
        "status": "OK",
        "status_reason": (
            f"factor attribution over {evidence['window_sessions']} session(s): "
            f"gross={evidence['gross_return']:.6f} net={evidence['net_return']:.6f} "
            f"residual_alpha={evidence['residual_alpha']:.6f}"
        ),
        "source_path": "crucible/attribution.py",
        "last_updated_utc": now_utc,
        "value": float(evidence["residual_alpha"]),
        "unit": "return_fraction",
        "horizon_trading_days": int(evidence["window_sessions"]),
        "factor_attribution": dict(evidence),
    }


def manifest_records_factor_attribution(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """The attribution evidence on ``manifest``, or None if it carries none. Beside the producer, so
    a reader never restates the row's shape.
    """
    for row in manifest.get("metrics") or ():
        if not isinstance(row, Mapping):
            continue
        if row.get("name") != ATTRIBUTION_METRIC_NAME:
            continue
        evidence = row.get("factor_attribution")
        if not isinstance(evidence, Mapping):
            raise ValueError(
                f"manifest carries a {ATTRIBUTION_METRIC_NAME!r} metric row with no "
                "`factor_attribution` payload. A row that names the engine without "
                "carrying its evidence would read as proof to any clause counting rows."
            )
        if evidence.get("schema_version") != FACTOR_ATTRIBUTION_SCHEMA_VERSION:
            raise ValueError(
                f"factor attribution evidence declares schema_version "
                f"{evidence.get('schema_version')!r}; this reader understands "
                f"{FACTOR_ATTRIBUTION_SCHEMA_VERSION!r}. A document read against the "
                "wrong version is read wrong, not read approximately."
            )
        return dict(evidence)
    return None
