"""Price sources behind one adapter (plan §4.3, principle 8).

The data layer reads a **panel**: one row per (trading_day, ticker) with the canonical
OHLCV columns. :class:`ArcticPriceSource`, the production source, is the only thing in the
package that knows ArcticDB exists.

**A missing source is a failure, never a zero-fill.** Every path that cannot produce the
panel raises :class:`MissingSourceError`.

**The columns carry units suffixes.** Raw prices and share counts are `_raw`; nothing here
is normalized.

**An absent symbol is two different facts, and only one is an outage**
(`alpha-engine-config-I10127`). A symbol whose entire stored history lies outside the
window is a fact about the market, returned in ``panel.attrs["unlisted_in_window"]``. One
that is not in the store, cannot be read, or has history OVERLAPPING the window and still
came back empty raises. The store's real bounds decide, never an empty frame alone.

**A departed symbol keeps its history** (`alpha-engine-config-I12287`). The data repository
MOVES a delisted name's history to the ``delisted_history`` library, so a reader of the live
library alone would lose every session it ever traded.
:meth:`PriceSource.retained_symbols` names the retained symbols that reach into a window
and :meth:`PriceSource.load_departed` reads them. One held in neither library is NAMED in
``DepartedHistory.without_history``.
"""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas has no bundled stubs


class _SymbolDescription(Protocol):
    date_range: tuple[object, object]


class _ArcticLibrary(Protocol):
    def list_symbols(self) -> Iterable[str]: ...

    def has_symbol(self, symbol: str) -> bool: ...

    def get_description(self, symbol: str) -> _SymbolDescription: ...

    def get_description_batch(self, symbols: list[str]) -> Iterable[_SymbolDescription]: ...


class _ArcticClient(Protocol):
    def get_library(self, name: str, *, create_if_missing: bool = False) -> _ArcticLibrary: ...


class _LoadArcticFrames(Protocol):
    def __call__(
        self,
        library: _ArcticLibrary,
        symbols: Iterable[str],
        *,
        lookback_days: int,
        end: str,
        columns: None,
        label: str,
    ) -> dict[str, pd.DataFrame]: ...


class _LoadUniverseFrames(Protocol):
    def __call__(
        self,
        bucket: str,
        *,
        symbols: list[str] | None,
        lookback_days: int,
        end: str,
        region: str | None,
    ) -> dict[str, pd.DataFrame]: ...


_OpenArctic = Callable[..., _ArcticClient]
_OpenUniverseLibrary = Callable[..., _ArcticLibrary]

__all__ = [
    "PANEL_COLUMNS",
    "RETENTION_LIBRARY",
    "ArcticPriceSource",
    "DepartedHistory",
    "FramePriceSource",
    "MissingSourceError",
    "PriceSource",
    "normalize_panel",
]

#: The canonical panel. Every source returns exactly these columns, in this order.
PANEL_COLUMNS: tuple[str, ...] = (
    "trading_day",
    "ticker",
    "open_raw",
    "high_raw",
    "low_raw",
    "close_raw",
    "volume_raw",
)

#: The ArcticDB library the data repository MOVES a delisted symbol's history to
#: (`alpha-engine-config-I1943`). Read here, never written.
RETENTION_LIBRARY = "delisted_history"

_OHLCV_RENAME = {
    "Open": "open_raw",
    "High": "high_raw",
    "Low": "low_raw",
    "Close": "close_raw",
    "Volume": "volume_raw",
    "open": "open_raw",
    "high": "high_raw",
    "low": "low_raw",
    "close": "close_raw",
    "volume": "volume_raw",
}


def _classify_absent_symbols(
    absent: list[str],
    bounds: dict[str, tuple[dt.date, dt.date] | None],
    *,
    window_start: dt.date,
    window_end: dt.date,
) -> tuple[list[str], list[str]]:
    """Split ``absent`` into ``(missing, unlisted_in_window)``.

    ``bounds[sym]`` is the symbol's FULL stored ``(first, last)`` date pair, or ``None`` when it
    could not be resolved. Bounds entirely outside ``(window_start, window_end]`` mean the
    symbol was not listed then. Everything else is missing: an overlapping window with no data
    is a partial outage.
    """
    missing: list[str] = []
    unlisted: list[str] = []
    for sym in absent:
        b = bounds.get(sym)
        if b is None:
            missing.append(sym)
            continue
        b_start, b_end = b
        if b_end < window_start or b_start > window_end:
            unlisted.append(sym)
        else:
            missing.append(sym)
    return sorted(missing), sorted(unlisted)


def _frame_dates(frame: pd.DataFrame) -> np.ndarray:
    """Every date a source frame carries, as a numpy array of `dt.date`.

    Handles the index exactly as `normalize_panel` does, so the two cannot disagree.
    """
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

    values = frame["trading_day"] if "trading_day" in frame.columns else frame.index  # pyright: ignore[reportUnknownVariableType] - pandas stubs are incomplete here
    index = pd.to_datetime(values)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] - pandas stubs are incomplete here
    try:
        index = index.tz_localize(None)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] - pandas stubs are incomplete here
    except TypeError:
        index = index.tz_convert(None)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] - pandas stubs are incomplete here
    return index.date  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType] - pandas stubs are incomplete here


def _frame_date_bounds(frame: pd.DataFrame | None) -> tuple[dt.date, dt.date] | None:
    """The ``(first, last)`` date carried by a source frame, or ``None`` if empty."""
    if frame is None or len(frame) == 0:
        return None
    dates = _frame_dates(frame)
    return (min(dates), max(dates))


def _overlaps_window(
    bounds: tuple[dt.date, dt.date] | None, *, window_start: dt.date, window_end: dt.date
) -> bool:
    """Whether stored-history ``bounds`` reach into ``(window_start, window_end]``."""
    if bounds is None:
        return False
    first, last = bounds
    return last > window_start and first <= window_end


def _empty_panel() -> pd.DataFrame:
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

    return pd.DataFrame({column: [] for column in PANEL_COLUMNS})


@dataclass(frozen=True)
class DepartedHistory:
    """What a source holds for symbols that have LEFT the declared universe.

    ``panel`` is the canonical long panel of every departed symbol with a row in the window, up
    to its own last session: nothing fills forward. It may be empty.

    ``without_history`` names the departed symbols held in no library. Named and not raised: a
    departed name is outside the coverage denominator, so it cannot fail the day.
    """

    panel: pd.DataFrame
    without_history: tuple[str, ...]


class MissingSourceError(RuntimeError):
    """A required input could not be read. The run fails and names the source and what was
    missing.
    """


class PriceSource(ABC):
    """One adapter: give me a panel ending at this trading day."""

    #: Recorded in the manifest so `explain` can say which source a run read.
    name: str = "abstract"

    @abstractmethod
    def load_panel(
        self,
        *,
        end: dt.date,
        lookback_days: int,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Rows for every session in the window, for every symbol available.

        Raises :class:`MissingSourceError` when the source cannot be reached or returns nothing;
        an empty frame is never returned.

        ``attrs["unlisted_in_window"]`` is always present: a sorted list of the requested symbols
        whose entire stored history falls outside ``(end - lookback_days, end]``. It never
        shrinks the panel's expected-universe denominator.
        """

    @abstractmethod
    def retained_symbols(self, *, end: dt.date, lookback_days: int) -> list[str]:
        """Every retained symbol, sorted, whose stored history reaches into
        ``(end - lookback_days, end]`` after it left the live listing.

        Abstract, because a default of ``[]`` would silently give a survivors-only panel
        (`alpha-engine-config-I12287`).
        """

    @abstractmethod
    def load_departed(
        self, *, end: dt.date, lookback_days: int, symbols: list[str]
    ) -> DepartedHistory:
        """The window's history for ``symbols`` that LEFT the declared universe, from the live
        listing first and the retention store second.

        A symbol held nowhere goes to :attr:`DepartedHistory.without_history`, and one whose
        history lies outside the window adds no rows. One whose history overlaps the window and
        came back empty raises :class:`MissingSourceError`.
        """

    @abstractmethod
    def snapshot_id(self) -> str:
        """An identifier for the version of the source that was read, filed as `data_snapshot_id`
        (§9.7: a restatement is versioned, not overwritten).
        """


def normalize_panel(
    frames: Mapping[str, pd.DataFrame | None], *, end: dt.date, lookback_days: int
) -> pd.DataFrame:
    """A ``{ticker: OHLCV frame}`` mapping to the canonical long panel.

    Shared by every source, so dedup, time zones, renaming and the window trim happen once.

    **A ticker with a `None` or empty frame RAISES and is never dropped**: dropping it would let
    a partial outage give a well-formed, thin panel. A source leaves a failed ticker's key out,
    and `load_panel` catches that.
    """
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

    start = end - dt.timedelta(days=lookback_days)
    dropped = sorted(t for t, f in frames.items() if f is None or len(f) == 0)
    if dropped:
        raise MissingSourceError(
            f"source frame(s) for {dropped} are `None` or empty. A per-ticker read "
            "failure that survives into `normalize_panel` as an empty value is a "
            "partial outage, and dropping it silently is the shape that turns a "
            "well-formed panel into one covering a fraction of the universe with "
            "nothing downstream able to tell (plan §4.3, principle 7 — no data is "
            "never rendered as green)."
        )
    rows: list[pd.DataFrame] = []
    for ticker, frame in sorted(frames.items()):
        assert frame is not None
        block = frame.rename(columns=_OHLCV_RENAME).copy()
        if "trading_day" not in block.columns:
            index = pd.to_datetime(block.index)  # pyright: ignore[reportUnknownMemberType] - pandas stubs are incomplete here
            try:
                index = index.tz_localize(None)  # pyright: ignore[reportUnknownMemberType] - pandas stubs are incomplete here
            except TypeError:
                index = index.tz_convert(None)  # pyright: ignore[reportUnknownMemberType] - pandas stubs are incomplete here
            block["trading_day"] = index.date  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType] - pandas stubs are incomplete here
        block["ticker"] = ticker
        missing = [c for c in PANEL_COLUMNS if c not in block.columns]
        if missing:
            raise MissingSourceError(
                f"source frame for {ticker!r} is missing column(s) {missing}. The panel "
                f"contract is {list(PANEL_COLUMNS)}; a frame short a column would be "
                "read as a zero column downstream, which is the zero-fill this layer "
                "exists to refuse."
            )
        rows.append(block[list(PANEL_COLUMNS)])  # pyright: ignore[reportArgumentType] - pandas stubs are incomplete here

    if not rows:
        raise MissingSourceError(
            "no source frame carried any rows; a panel with zero tickers is a FAILED "
            "run, never an empty-but-successful one (plan §4.3)"
        )

    panel = pd.concat(rows, ignore_index=True)
    panel["trading_day"] = pd.to_datetime(panel["trading_day"]).dt.date  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType] - pandas stubs are incomplete here
    panel = panel[(panel["trading_day"] > start) & (panel["trading_day"] <= end)]  # pyright: ignore[reportUnknownVariableType] - pandas stubs are incomplete here
    panel = panel.drop_duplicates(subset=["trading_day", "ticker"], keep="last")  # pyright: ignore[reportCallIssue, reportUnknownMemberType, reportUnknownVariableType] - pandas stubs are incomplete here
    panel = panel.sort_values(["trading_day", "ticker"]).reset_index(drop=True)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] - pandas stubs are incomplete here
    if panel.empty:  # pyright: ignore[reportUnknownMemberType] - pandas stubs are incomplete here
        raise MissingSourceError(
            f"no rows fall inside the window ({start}, {end}] after normalization. "
            "The source returned data, but none of it covers the requested trading "
            "days — a stale source, not an empty one, and the two must not read alike."
        )
    return panel  # pyright: ignore[reportUnknownVariableType] - pandas stubs are incomplete here


class FramePriceSource(PriceSource):
    """An in-memory panel, for tests and fixture replays. It runs the same `normalize_panel` as
    the production source.
    """

    name = "frames"

    def __init__(
        self,
        frames: dict[str, pd.DataFrame],
        *,
        retained: dict[str, pd.DataFrame] | None = None,
        snapshot: str = "frames:in-memory",
    ) -> None:
        self._frames = frames
        # The retention store's stand-in, kept apart from `frames` so `load_panel` never sees it.
        self._retained = dict(retained or {})
        self._snapshot = snapshot

    def retained_symbols(self, *, end: dt.date, lookback_days: int) -> list[str]:
        window_start = end - dt.timedelta(days=lookback_days)
        return sorted(
            ticker
            for ticker, frame in self._retained.items()
            if _overlaps_window(
                _frame_date_bounds(frame), window_start=window_start, window_end=end
            )
        )

    def load_departed(
        self, *, end: dt.date, lookback_days: int, symbols: list[str]
    ) -> DepartedHistory:
        window_start = end - dt.timedelta(days=lookback_days)
        present: dict[str, pd.DataFrame] = {}
        without: list[str] = []
        overlapping_but_empty: list[str] = []
        for ticker in sorted(set(symbols)):
            frame = self._frames.get(ticker)
            if frame is None:
                frame = self._retained.get(ticker)
            bounds = _frame_date_bounds(frame)
            if bounds is None:
                without.append(ticker)
                continue
            assert frame is not None
            dates = _frame_dates(frame)
            if ((dates > window_start) & (dates <= end)).any():
                present[ticker] = frame
            elif _overlaps_window(bounds, window_start=window_start, window_end=end):
                overlapping_but_empty.append(ticker)
        if overlapping_but_empty:
            raise MissingSourceError(
                f"departed symbol(s) {overlapping_but_empty} have stored history overlapping "
                f"the window ending {end} but no row inside it — a partial outage, not a "
                "departure."
            )
        panel = (
            normalize_panel(present, end=end, lookback_days=lookback_days)
            if present
            else _empty_panel()
        )
        return DepartedHistory(panel=panel, without_history=tuple(without))

    def load_panel(
        self,
        *,
        end: dt.date,
        lookback_days: int,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        frames = self._frames
        unlisted: list[str] = []
        if symbols is not None:
            wanted = set(symbols)
            window_start = end - dt.timedelta(days=lookback_days)
            # `ArcticPriceSource`'s windowed read drops a ticker with no rows in the range, so this
            # source classifies an absent one the same way.
            bounds: dict[str, tuple[dt.date, dt.date] | None] = {}
            present: set[str] = set()
            for ticker in wanted:
                frame = frames.get(ticker)
                b = _frame_date_bounds(frame)
                bounds[ticker] = b
                if b is None:
                    continue
                assert frame is not None
                dates = _frame_dates(frame)
                if ((dates > window_start) & (dates <= end)).any():
                    present.add(ticker)
            absent = sorted(wanted - present)
            if absent:
                missing, unlisted = _classify_absent_symbols(
                    absent, bounds, window_start=window_start, window_end=end
                )
                if missing:
                    raise MissingSourceError(
                        f"requested symbol(s) absent from the source: {missing}. A "
                        "requested symbol that silently drops out of the panel is "
                        "survivorship bias introduced by the loader."
                    )
            frames = {t: f for t, f in frames.items() if t in present}
        panel = normalize_panel(frames, end=end, lookback_days=lookback_days)
        panel.attrs["unlisted_in_window"] = unlisted
        return panel

    def snapshot_id(self) -> str:
        return self._snapshot

    def symbols(self) -> list[str]:
        """Every ticker this source can serve: the coverage DENOMINATOR for a fixture run.

        The production source deliberately has no such method. Asking ArcticDB what it has and
        measuring coverage against the reply is a denominator that moves with the outage.
        """
        return sorted(self._frames)


class ArcticPriceSource(PriceSource):
    """The production source: the ArcticDB universe library, read-only.

    Only `crucible/data/heal.py` writes, behind an in-region guard. The `arcticdb` extra is
    imported lazily; its absence is reported by name and never replaced by another source.

    ``library`` names a dedicated library for an isolated read
    (`alpha-engine-config-I10457`). Such a read never falls through to the production helpers,
    which are hard-wired to `universe`.
    """

    name = "arcticdb:universe"

    def __init__(
        self, bucket: str, *, region: str | None = None, library: str | None = None
    ) -> None:
        # No bucket name is a default in this public package, so an unset setting fails here and not
        # deep inside the SDK (`alpha-engine-config-I9906`).
        if not bucket:
            raise ValueError(
                "ArcticPriceSource needs a bucket name — set CRUCIBLE_ARCTIC_BUCKET "
                "(there is no default; see crucible/config.py::DEFAULT_ARCTIC_BUCKET)"
            )
        self.bucket = bucket
        self.region = region
        self.library = library

    def _library_label(self) -> str:
        return f"library {self.library!r}" if self.library else "universe library"

    def _load_dedicated_library_frames(
        self, *, end: dt.date, lookback_days: int, symbols: list[str] | None
    ) -> dict[str, pd.DataFrame]:
        """The generic read path a dedicated `library` override takes.

        Never calls `load_universe_ohlcv`/`open_universe_lib`, which read the production library.
        """
        import nousergon_lib.arcticdb as arcticdb

        load_frames = cast(
            _LoadArcticFrames,
            getattr(arcticdb, "_load_arctic_frames"),  # noqa: B009
        )
        open_client = cast(_OpenArctic, arcticdb.open_arctic)

        library = self.library
        if not library:
            raise MissingSourceError("a dedicated-library read needs a named library")
        arctic = open_client(self.bucket, region=self.region)
        lib = arctic.get_library(library, create_if_missing=True)
        resolved_symbols = symbols if symbols is not None else sorted(lib.list_symbols())
        return load_frames(
            lib,
            resolved_symbols,
            lookback_days=lookback_days,
            end=str(end),
            columns=None,
            label=f"ArcticPriceSource(library={self.library!r})",
        )

    def load_panel(
        self,
        *,
        end: dt.date,
        lookback_days: int,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        try:
            if self.library:
                import nousergon_lib.arcticdb as arcticdb  # noqa: F401
            else:
                import nousergon_lib.arcticdb as arcticdb
        except ImportError as exc:
            raise MissingSourceError(
                "the ArcticDB price source needs the `arcticdb` extra: install "
                "`crucible[arcticdb]`. This run is NOT falling back to another "
                f"source — a substituted source measures something else ({exc})."
            ) from exc

        try:
            if self.library:
                frames = self._load_dedicated_library_frames(
                    end=end, lookback_days=lookback_days, symbols=symbols
                )
            else:
                load_frames = cast(_LoadUniverseFrames, arcticdb.load_universe_ohlcv)
                frames = load_frames(
                    self.bucket,
                    symbols=symbols,
                    lookback_days=lookback_days,
                    end=str(end),
                    region=self.region,
                )
        except Exception as exc:
            raise MissingSourceError(
                f"ArcticDB {self._library_label()} on bucket {self.bucket!r} could not be "
                f"read for the window ending {end}: {type(exc).__name__}: {exc}"
            ) from exc

        empty = MissingSourceError(
            f"ArcticDB {self._library_label()} on bucket {self.bucket!r} returned zero "
            f"symbols for the window ending {end}. The batch read drops per-ticker "
            "read failures at WARNING and returns what it got, so an empty result is "
            "an outage or a wrong bucket/library, not an empty market."
        )
        # An empty live read of NAMED symbols goes on, because every one may have moved to the
        # retention library. The empty refusal below still holds after that.
        if not frames and (symbols is None or self.library):
            raise empty
        unlisted: list[str] = []
        if symbols is not None:
            # An absent key is either a read failure or a ticker with no rows in the window
            # (`alpha-engine-config-I10127`). The two look the same here, so the library is asked
            # what history it holds.
            absent = sorted(set(symbols) - set(frames))
            if absent:
                window_start = end - dt.timedelta(days=lookback_days)
                bounds = self._symbol_bounds(absent)
                missing, unlisted = _classify_absent_symbols(
                    absent, bounds, window_start=window_start, window_end=end
                )
                if missing and not self.library:
                    retained, retained_unlisted = self._read_retained(
                        missing, end=end, lookback_days=lookback_days
                    )
                    frames = {**frames, **retained}
                    unlisted = sorted({*unlisted, *retained_unlisted})
                    missing = [s for s in missing if s not in retained and s not in unlisted]
                if missing:
                    raise MissingSourceError(
                        f"ArcticDB universe library on bucket {self.bucket!r} dropped "
                        f"{len(missing)} of {len(symbols)} requested symbol(s) for the "
                        f"window ending {end}: "
                        f"{missing[:20]}{'…' if len(missing) > 20 else ''}. A requested "
                        "symbol that silently drops out of the panel is survivorship "
                        "bias introduced by the source — a partial outage must fail the "
                        "run, not thin the panel."
                    )
        if not frames:
            raise empty
        panel = normalize_panel(frames, end=end, lookback_days=lookback_days)
        panel.attrs["unlisted_in_window"] = unlisted
        return panel

    def _read_retained(
        self, symbols: list[str], *, end: dt.date, lookback_days: int
    ) -> tuple[dict[str, pd.DataFrame], list[str]]:
        """Requested names the data layer MOVED to the retention library.

        The declared universe is weekly, so it can still name a symbol pruned since; treating
        that as an outage failed the whole compile. A name whose retained history lies outside
        the window is unlisted. Anything else is left to the caller's outage error.
        """
        import nousergon_lib.arcticdb as arcticdb
        import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

        load_frames = cast(
            _LoadArcticFrames,
            getattr(arcticdb, "_load_arctic_frames"),  # noqa: B009
        )

        try:
            retention = self._retention_lib()
            if retention is None:
                return {}, []
            held = [s for s in symbols if retention.has_symbol(s)]
            if not held:
                return {}, []
            frames = load_frames(
                retention,
                held,
                lookback_days=lookback_days,
                end=str(end),
                columns=None,
                label="ArcticPriceSource.load_panel(retained)",
            )
            unlisted: list[str] = []
            window_start = end - dt.timedelta(days=lookback_days)
            for sym in held:
                if sym in frames:
                    continue
                start_ts, end_ts = retention.get_description(sym).date_range
                start, stop = pd.Timestamp(start_ts), pd.Timestamp(end_ts)  # pyright: ignore[reportArgumentType] - pandas stubs are incomplete here
                if not isinstance(start, pd.Timestamp) or not isinstance(stop, pd.Timestamp):  # pyright: ignore[reportUnnecessaryIsInstance] - pandas stubs are incomplete here
                    continue  # NaT bounds: undecidable, left to the outage error
                bounds = (start.date(), stop.date())
                if not _overlaps_window(bounds, window_start=window_start, window_end=end):
                    unlisted.append(sym)
        except Exception:  # noqa: BLE001 - the caller's outage error still fires
            return {}, []
        return frames, unlisted

    def _retention_lib(self) -> _ArcticLibrary | None:
        """The retention library, opened read-only (never created).

        ``None`` under a dedicated ``library``, so that two stores never mix in one panel. In
        production its absence is an outage: the data layer creates it on its first prune.
        """
        if self.library:
            return None
        import nousergon_lib.arcticdb as arcticdb

        open_client = cast(_OpenArctic, arcticdb.open_arctic)

        try:
            return open_client(self.bucket, region=self.region).get_library(RETENTION_LIBRARY)
        except Exception as exc:
            raise MissingSourceError(
                f"ArcticDB retention library {RETENTION_LIBRARY!r} on bucket {self.bucket!r} "
                f"could not be opened: {type(exc).__name__}: {exc}. Without it every "
                "delisted name's history is invisible and the panel is survivors-only."
            ) from exc

    def _live_lib(self) -> _ArcticLibrary:
        import nousergon_lib.arcticdb as arcticdb

        open_client = cast(_OpenArctic, arcticdb.open_arctic)
        open_live = cast(_OpenUniverseLibrary, arcticdb.open_universe_lib)

        if self.library:
            return open_client(self.bucket, region=self.region).get_library(
                self.library, create_if_missing=True
            )
        return open_live(self.bucket, region=self.region)

    def retained_symbols(self, *, end: dt.date, lookback_days: int) -> list[str]:
        import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

        retention = self._retention_lib()
        if retention is None:
            return []
        window_start = end - dt.timedelta(days=lookback_days)
        try:
            symbols = sorted(retention.list_symbols())
            descriptions: Iterable[_SymbolDescription] = (
                retention.get_description_batch(symbols) if symbols else ()
            )
        except Exception as exc:
            raise MissingSourceError(
                f"ArcticDB retention library {RETENTION_LIBRARY!r} on bucket {self.bucket!r} "
                f"could not be listed: {type(exc).__name__}: {exc}"
            ) from exc
        out: list[str] = []
        for sym, description in zip(symbols, descriptions, strict=True):
            start_ts, end_ts = description.date_range
            if pd.isna(start_ts) or pd.isna(end_ts):  # pyright: ignore[reportGeneralTypeIssues, reportUnknownMemberType] - pandas stubs are incomplete here
                raise MissingSourceError(
                    f"retained symbol {sym!r} carries no date range in {RETENTION_LIBRARY!r}; "
                    "whether its history reaches this window cannot be decided, and "
                    "guessing either way would add or drop a name silently."
                )
            bounds = (pd.Timestamp(start_ts).date(), pd.Timestamp(end_ts).date())  # pyright: ignore[reportArgumentType] - pandas stubs are incomplete here
            if _overlaps_window(bounds, window_start=window_start, window_end=end):
                out.append(sym)
        return out

    def load_departed(
        self, *, end: dt.date, lookback_days: int, symbols: list[str]
    ) -> DepartedHistory:
        import nousergon_lib.arcticdb as arcticdb
        import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

        load_frames = cast(
            _LoadArcticFrames,
            getattr(arcticdb, "_load_arctic_frames"),  # noqa: B009
        )

        wanted = sorted(set(symbols))
        if not wanted:
            return DepartedHistory(panel=_empty_panel(), without_history=())
        try:
            live = self._live_lib()
            retention = self._retention_lib()
            by_lib: dict[str, list[str]] = {"live": [], "retained": []}
            without: list[str] = []
            for sym in wanted:
                if live.has_symbol(sym):
                    by_lib["live"].append(sym)
                elif retention is not None and retention.has_symbol(sym):
                    by_lib["retained"].append(sym)
                else:
                    without.append(sym)
            frames: dict[str, pd.DataFrame] = {}
            bounds: dict[str, tuple[dt.date, dt.date] | None] = {}
            for key, lib in (("live", live), ("retained", retention)):
                if not by_lib[key]:
                    continue
                assert lib is not None
                frames.update(
                    load_frames(
                        lib,
                        by_lib[key],
                        lookback_days=lookback_days,
                        end=str(end),
                        columns=None,
                        label=f"ArcticPriceSource.load_departed({key})",
                    )
                )
                for sym in by_lib[key]:
                    if sym in frames:
                        continue
                    start_ts, end_ts = lib.get_description(sym).date_range
                    bounds[sym] = (
                        None
                        if pd.isna(start_ts) or pd.isna(end_ts)  # pyright: ignore[reportGeneralTypeIssues, reportUnknownMemberType] - pandas stubs are incomplete here
                        else (pd.Timestamp(start_ts).date(), pd.Timestamp(end_ts).date())  # pyright: ignore[reportArgumentType] - pandas stubs are incomplete here
                    )
        except MissingSourceError:
            raise
        except Exception as exc:
            raise MissingSourceError(
                f"ArcticDB departed-symbol read on bucket {self.bucket!r} failed for the window "
                f"ending {end}: {type(exc).__name__}: {exc}"
            ) from exc

        window_start = end - dt.timedelta(days=lookback_days)
        # Either history wholly outside the window or an outage, decided as in `load_panel`.
        missing, _outside = _classify_absent_symbols(
            sorted(bounds), bounds, window_start=window_start, window_end=end
        )
        if missing:
            raise MissingSourceError(
                f"departed symbol(s) {missing} are held on bucket {self.bucket!r} with history "
                f"overlapping the window ending {end}, yet the read returned nothing for them "
                "— a partial outage, which must fail the run rather than thin the panel."
            )
        panel = (
            normalize_panel(frames, end=end, lookback_days=lookback_days)
            if frames
            else _empty_panel()
        )
        return DepartedHistory(panel=panel, without_history=tuple(without))

    def _symbol_bounds(self, symbols: list[str]) -> dict[str, tuple[dt.date, dt.date] | None]:
        """Each symbol's FULL stored ``(first, last)`` date, or ``None``.

        ``None`` means unresolved: not in the library, a description that cannot be read, or one
        with no date range. `_classify_absent_symbols` treats every one as missing, never as
        unlisted.
        """
        import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas stubs are incomplete here

        try:
            if self.library:
                import nousergon_lib.arcticdb as arcticdb

                open_client = cast(_OpenArctic, arcticdb.open_arctic)
                lib = open_client(self.bucket, region=self.region).get_library(
                    self.library, create_if_missing=True
                )
            else:
                import nousergon_lib.arcticdb as arcticdb

                open_live = cast(_OpenUniverseLibrary, arcticdb.open_universe_lib)
                lib = open_live(self.bucket, region=self.region)
        except Exception:
            # The library could not be opened, so every symbol is unresolved and the caller raises.
            return dict.fromkeys(symbols, None)

        bounds: dict[str, tuple[dt.date, dt.date] | None] = {}
        for sym in symbols:
            try:
                if not lib.has_symbol(sym):
                    bounds[sym] = None
                    continue
                start_ts, end_ts = lib.get_description(sym).date_range
                if pd.isna(start_ts) or pd.isna(end_ts):  # pyright: ignore[reportGeneralTypeIssues, reportUnknownMemberType] - pandas stubs are incomplete here
                    bounds[sym] = None
                    continue
                bounds[sym] = (pd.Timestamp(start_ts).date(), pd.Timestamp(end_ts).date())  # pyright: ignore[reportArgumentType] - pandas stubs are incomplete here
            except Exception:
                # Not swallowed: unresolved means missing, and the caller raises naming the symbol.
                bounds[sym] = None
        return bounds

    def snapshot_id(self) -> str:
        """`arcticdb:{bucket}[:{library}]`: WHICH store was read, not which version of each symbol.

        The suffix appears only with a dedicated library, so production manifests keep their
        string.
        """
        if self.library:
            return f"arcticdb:{self.bucket}:{self.library}"
        return f"arcticdb:{self.bucket}"
