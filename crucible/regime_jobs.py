"""`regime.daily` and `regime.backfill`: file the market-state reading per session.

`crucible.regime` turns the compiled feature layer into a stress score and a
state; these two jobs persist that reading at ``regime/{day}.json``
(:func:`crucible.keys.regime_key`), one document per session.

**One computation, two entry points.** The score for a day reads at most
:data:`crucible.regime.REGIME_HISTORY_SESSIONS` compiled sessions ending at it,
so both jobs score a day over exactly that trailing window (or over every
compiled session before it, when fewer exist). The daily job and the backfill
therefore write byte-identical bodies for the same day, and either may run
first: the second finds the same bytes and reports the key ``unchanged``.

**A document is never overwritten.** A reading is a function of the compiled
history and the band edges. A different body already at the key means one of
them changed, and the job raises :class:`crucible.regime.RegimeConflictError`
naming the key. Every body is built and every key checked BEFORE the first
write, so a refusal leaves no partial range behind.

**A day with no score yet is still a document.** The first sessions of a
history have no stress score; they are filed with ``stress_score`` and
``state`` null, so a reader can tell "not yet measurable" from "never
computed". `regime.daily` refuses a day with fewer than
``REGIME_HISTORY_SESSIONS`` compiled sessions behind it: a daily reading over a
short window would not be the number the backfill files for that day.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import numpy.typing as npt

from crucible.data.heal import sessions_in_range
from crucible.features import DEFAULT_FEATURE_VERSION, read_features
from crucible.keys import features_key, features_prefix, regime_key, strategy_slot_key
from crucible.regime import (
    MARKET_RETURN,
    REGIME_HISTORY_SESSIONS,
    REGIME_SCHEMA,
    RETURN_20D,
    SMA50_RATIO,
    SMA200_RATIO,
    RegimeConflictError,
    RegimeDay,
    RegimeParams,
    load_regime_params_from_store,
    regime_days,
    render_document,
)

if TYPE_CHECKING:
    from crucible.config import Settings
    from crucible.runner import RunContext
    from crucible.store import Store

__all__ = [
    "MissingCompiledDayError",
    "RegimeConflictError",
    "RegimeHistoryError",
    "compiled_sessions",
    "run_regime_backfill",
    "run_regime_daily",
]

Floats = npt.NDArray[np.float64]

#: The feature columns the regime score reads, besides the day itself.
_VALUE_COLUMNS: tuple[str, ...] = (MARKET_RETURN, RETURN_20D, SMA50_RATIO, SMA200_RATIO)

_FEATURE_DAY = re.compile(r"(\d{4}-\d{2}-\d{2})\.parquet")


class MissingCompiledDayError(RuntimeError):
    """A session the job must read has no compiled feature layer."""


class RegimeHistoryError(RuntimeError):
    """Fewer compiled sessions exist than a daily reading needs."""


class _Frame(Protocol):
    """The slice of a feature DataFrame this module reads."""

    @property
    def columns(self) -> Iterable[object]: ...

    def __getitem__(self, key: str, /) -> object: ...


class _ArrayPanel:
    """A long panel held as numpy columns: what `crucible.regime` reads."""

    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    @property
    def columns(self) -> Iterable[object]:
        return list(self._data)

    def __getitem__(self, key: str, /) -> object:
        return self._data[key]


class _DayArrays:
    """One compiled session's regime inputs, as float columns."""

    def __init__(self, day: str, values: dict[str, Floats]) -> None:
        self.day = day
        self.values = values
        self.rows = len(values[MARKET_RETURN])


def compiled_sessions(store: Store, version: str = DEFAULT_FEATURE_VERSION) -> list[str]:
    """Every day ``version``'s feature layer is compiled for, ascending ISO dates."""
    prefix = features_prefix(version)
    days: set[str] = set()
    for key in store.list_keys(prefix):
        match = _FEATURE_DAY.fullmatch(key[len(prefix) :])
        if match:
            days.add(match.group(1))
    return sorted(days)


class _Layer:
    """Reads compiled sessions once each and records every read as a run input."""

    def __init__(self, ctx: RunContext, version: str) -> None:
        self._ctx = ctx
        self._version = version
        self._cache: dict[str, _DayArrays] = {}

    def load(self, day: str) -> _DayArrays:
        cached = self._cache.get(day)
        if cached is not None:
            return cached
        key = features_key(self._version, day)
        if not self._ctx.store.exists(key):
            raise MissingCompiledDayError(
                f"the feature layer is absent at {key}, so {day} has no regime reading. "
                f"Compile it with:\n    crucible data.daily --date {day}"
            )
        payload = self._ctx.store.get_bytes(key)
        self._ctx.record_input(key, payload)
        parsed: object = read_features(payload)
        frame = cast("_Frame", parsed)
        present = {str(name) for name in frame.columns}
        absent = [name for name in _VALUE_COLUMNS if name not in present]
        if absent:
            raise MissingCompiledDayError(f"{key} is missing the regime columns {absent}")
        values = {name: np.asarray(frame[name], dtype=np.float64) for name in _VALUE_COLUMNS}
        arrays = _DayArrays(day, values)
        if arrays.rows == 0:
            raise MissingCompiledDayError(f"{key} holds no rows, so {day} has no regime reading")
        self._cache[day] = arrays
        return arrays

    def panel(self, days: Sequence[str]) -> _ArrayPanel:
        parts = [self.load(day) for day in days]
        data: dict[str, object] = {
            name: np.concatenate([part.values[name] for part in parts]) for name in _VALUE_COLUMNS
        }
        data["trading_day"] = np.concatenate(
            [np.full(part.rows, np.datetime64(part.day, "ns")) for part in parts]
        )
        return _ArrayPanel(data)


def _params(ctx: RunContext, settings: Settings) -> RegimeParams:
    """The band edges, with the file they came from recorded as a run input."""
    params = load_regime_params_from_store(store=ctx.store, strategy_dir=settings.strategy_dir)
    if settings.strategy_dir is None:
        key = strategy_slot_key("regime")
        ctx.record_input(key, ctx.store.get_bytes(key), schema_version="strategy_slot.v1")
    return params


def _file(ctx: RunContext, bodies: dict[str, bytes]) -> tuple[list[str], list[str]]:
    """Write every body whose key is absent; ``(written, unchanged)``.

    Every key is checked before the first write, so a conflicting body leaves
    nothing partly filed.
    """
    store = ctx.store
    conflicts = [
        key for key, body in bodies.items() if store.exists(key) and store.get_bytes(key) != body
    ]
    if conflicts:
        raise RegimeConflictError(
            f"{conflicts[0]} already holds a different regime reading ({len(conflicts)} "
            "conflicting key(s) in this run). A reading is a function of the compiled "
            "history and the band edges, so one of them changed since it was filed; "
            "nothing was written."
        )
    written: list[str] = []
    unchanged: list[str] = []
    for key, body in bodies.items():
        if store.exists(key):
            unchanged.append(key)
            continue
        ctx.record_output(key, body, schema_version=REGIME_SCHEMA)
        written.append(key)
    return written, unchanged


def _result(
    ctx: RunContext, *, written: list[str], unchanged: list[str], days: list[str]
) -> dict[str, object]:
    ctx.record_rows(rows_in=len(days), rows_out=len(written) + len(unchanged))
    return {
        "schema": REGIME_SCHEMA,
        "status": "written" if written else "unchanged",
        "days": days,
        "written": written,
        "unchanged": unchanged,
    }


def run_regime_daily(
    ctx: RunContext, *, settings: Settings, version: str = DEFAULT_FEATURE_VERSION
) -> dict[str, object]:
    """File the reading for ``ctx.trading_day`` from its trailing compiled window."""
    params = _params(ctx, settings)
    day = ctx.trading_day.isoformat()
    upto = [d for d in compiled_sessions(ctx.store, version) if d <= day]
    if day not in upto:
        raise MissingCompiledDayError(
            f"{day} has no compiled feature layer at {features_key(version, day)}. "
            f"Compile it with:\n    crucible data.daily --date {day}"
        )
    if len(upto) < REGIME_HISTORY_SESSIONS:
        raise RegimeHistoryError(
            f"{len(upto)} compiled session(s) up to {day}; a daily regime reading needs "
            f"{REGIME_HISTORY_SESSIONS}. `regime.backfill` files the earlier days."
        )
    layer = _Layer(ctx, version)
    window = upto[-REGIME_HISTORY_SESSIONS:]
    reading = regime_days(layer.panel(window), params)[-1]
    written, unchanged = _file(ctx, {regime_key(day): render_document(reading)})
    return _result(ctx, written=written, unchanged=unchanged, days=[day])


def _readings(
    layer: _Layer, upto: list[str], wanted: list[str], params: RegimeParams
) -> dict[str, RegimeDay]:
    """The reading of each ``wanted`` day, over the window `regime.daily` uses.

    A day with fewer than ``REGIME_HISTORY_SESSIONS`` sessions behind it is
    scored over every session up to it. Those days share one pass: a score
    reads only rows dated on or before its day, so a later day in the same
    pass leaves an earlier one's value untouched.
    """
    position = {day: i for i, day in enumerate(upto)}
    short = [d for d in wanted if position[d] < REGIME_HISTORY_SESSIONS]
    out: dict[str, RegimeDay] = {}
    if short:
        last = position[short[-1]]
        by_day = {r.day: r for r in regime_days(layer.panel(upto[: last + 1]), params)}
        out.update({d: by_day[d] for d in short})
    for day in wanted:
        if day in out:
            continue
        end = position[day] + 1
        window = upto[end - REGIME_HISTORY_SESSIONS : end]
        out[day] = regime_days(layer.panel(window), params)[-1]
    return out


def run_regime_backfill(
    ctx: RunContext,
    *,
    settings: Settings,
    start: dt.date,
    end: dt.date,
    version: str = DEFAULT_FEATURE_VERSION,
) -> dict[str, object]:
    """File the reading of every NYSE session in ``[start, end]``. Idempotent.

    Raises, before any write, when a session in the range has no compiled
    layer or when a key already holds a different reading.
    """
    sessions = [d.isoformat() for d in sessions_in_range(start, end)]
    if not sessions:
        raise ValueError(
            f"the range {start}..{end} contains no NYSE sessions; there is nothing to file"
        )
    params = _params(ctx, settings)
    upto = [d for d in compiled_sessions(ctx.store, version) if d <= end.isoformat()]
    compiled = set(upto)
    missing = [d for d in sessions if d not in compiled]
    if missing:
        raise MissingCompiledDayError(
            f"{len(missing)} session(s) in {start}..{end} have no compiled feature layer; "
            f"first {missing[0]} (no {features_key(version, missing[0])}). Compile them with "
            f"`crucible data.daily --date {missing[0]}` or `crucible data.heal`."
        )
    layer = _Layer(ctx, version)
    readings = _readings(layer, upto, sessions, params)
    bodies = {regime_key(day): render_document(readings[day]) for day in sessions}
    written, unchanged = _file(ctx, bodies)
    return _result(ctx, written=written, unchanged=unchanged, days=sessions)
