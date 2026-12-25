"""Point-in-time non-price inputs: fundamentals, sector and 13F accumulation (plan §4.3, §9.7,
`alpha-engine-config-I10721`).

The one place the feature layer reads what the attractiveness pillars need beyond prices.
Its one rule: **a value is what was known on the trading day it is used for**, never a later
snapshot.

:class:`PointInTimeSource.load` returns one row per symbol for one session, and a
:class:`GroupReading` per input group saying whether it MEASURED anything and why not. A
group that did not leaves its columns null. It never substitutes a neutral value.

Knowledge time, per group
-------------------------

A snapshot is admissible for session ``S`` only when its KNOWLEDGE DATE is strictly before
``S``:

* **Fundamentals** (`features/{date}/fundamental.parquet`): the folder label. Every object
  was last written on or before its label date.
* **Sector** (`market_data/weekly/{date}/constituents.json`): the document's own
  ``fetched_at`` as a New York date. The folder label is NOT a knowledge date here, because
  folders are fetched the next business morning.
* **13F accumulation** (`data/inst_ownership/{YYYYQn}/latest.parquet`): the quarter end plus
  the 45-day filing deadline, when every filing is PUBLIC, not when this fleet ingested it.

What makes a group unmeasured
-----------------------------

1. ``predates_source``: no admissible snapshot exists yet. `unmeasurable`, not a failure.
2. ``stale``: the newest admissible snapshot is older than the staleness bound. `FAIL`.
3. ``below_coverage``: it covers less than :data:`GROUP_COVERAGE_FLOOR_RATIO` of the
   symbols. `FAIL`, because ranking within sector would silently drop the rest.
4. A FIELD with fewer distinct values than :func:`distinctness_floor` is unmeasured on its
   own, `FAIL`. Non-null is not the same as informative.

Sector before the first full-universe snapshot: a flagged backfill
------------------------------------------------------------------

No free dated GICS history exists. A session before the first adequate snapshot (known from
2026-05-01) uses that snapshot's map as a NAMED mode (`alpha-engine-config-I10733`):
``source_mode="earliest_snapshot_backfill"``, the snapshot's real ``knowledge_date``, and
``known_look_ahead`` listing every entry of :data:`KNOWN_GICS_RECLASSIFICATIONS` between the
two. The feature layer stamps the mode on every row and `experiment.grade` carries it into
the scores.

Fundamentals keyed by filing date
---------------------------------

:class:`FilingDatePointInTimeSource`, the production source, reads SEC EDGAR XBRL
`companyfacts` at `fundamentals_pit/edgar/v1/sessions/{date}.parquet` for the fundamental
group. The rule is the same: the file labelled ``L`` uses only facts `filed` by ``L`` and
``L``'s own close, and is admissible only when ``L < S``. A row that contradicts its own
key stops the compile.

The fundamentals in the ArcticDB `universe` library are not read: a backfill there stamps
the collection day's value onto every historical row.

Sector and 13F stay the shallower bound on the pillars until a dated GICS source and a
filing-date 13F feed exist.
"""

from __future__ import annotations

import datetime as dt
import io
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from crucible.data.sources import MissingSourceError
from crucible.documents import read_document
from crucible.keys import (
    constituents_key,
    edgar_fundamentals_session_key,
    fundamental_snapshot_key,
    inst_ownership_key,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "EARLIEST_SNAPSHOT_BACKFILL_MODE",
    "EDGAR_SESSION_SCHEMA_VERSION",
    "FUNDAMENTAL_FIELD_COLUMNS",
    "FUNDAMENTAL_DISTINCTNESS_FLOOR",
    "GROUP_COVERAGE_FLOOR_RATIO",
    "INSTITUTIONAL_COLUMNS",
    "KNOWN_GICS_RECLASSIFICATIONS",
    "MAX_FUNDAMENTAL_STALENESS_SESSIONS",
    "PRODUCTION_FUNDAMENTALS_SOURCE",
    "PRODUCTION_FUNDAMENTALS_SOURCE_CLASS",
    "MAX_SECTOR_STALENESS_SESSIONS",
    "POINT_IN_TIME_COLUMNS",
    "POINT_IN_TIME_MODE",
    "SECTOR_COLUMN",
    "THIRTEEN_F_FILING_LAG_DAYS",
    "FilingDatePointInTimeSource",
    "GicsReclassification",
    "GroupReading",
    "MappingSnapshotReader",
    "PointInTimeInputs",
    "PointInTimeSource",
    "SnapshotPointInTimeSource",
    "UnavailablePointInTimeSource",
    "constituents_key",
    "distinctness_floor",
    "edgar_fundamentals_session_key",
    "fundamental_snapshot_key",
    "inst_ownership_key",
    "quarter_knowledge_date",
]

GroupName = Literal["fundamental", "sector", "institutional"]
GroupState = Literal["measured", "predates_source", "stale", "below_coverage", "not_supplied"]
SourceMode = Literal["point_in_time", "earliest_snapshot_backfill"]

#: The mode of a reading resolved strictly from what was known before the session.
POINT_IN_TIME_MODE: SourceMode = "point_in_time"
#: A sector reading resolved from a snapshot that is LATER than its session
#: (`alpha-engine-config-I10733`). Carries a known look-ahead; never silent.
EARLIEST_SNAPSHOT_BACKFILL_MODE: SourceMode = "earliest_snapshot_backfill"


@dataclass(frozen=True)
class GicsReclassification:
    """One public GICS change that a backfilled sector map cannot see.

    ``effective_session`` is the first NYSE session of the new classification. Before it, a
    backfilled map carries ``to_sector`` where the truth was ``from_sector``. ``tickers`` are
    the S&P 500 members in the public notices, as today's snapshots key them; S&P 400 members
    and single-company changes are not covered.
    """

    effective_session: dt.date
    change: str
    from_sector: str
    to_sector: str
    tickers: tuple[str, ...]
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_session": self.effective_session.isoformat(),
            "change": self.change,
            "from_sector": self.from_sector,
            "to_sector": self.to_sector,
            "tickers": list(self.tickers),
            "source": self.source,
        }


_GICS_2023_NOTICE = (
    "S&P DJI / MSCI GICS structure change announced 2022-12, effective after the close of "
    "2023-03-17 (S&P DJI Indexology, '2023 GICS Changes: S&P 500 Impact Analysis')"
)

#: Every GICS STRUCTURE change between the start of the v2 history (2022-01-03) and the first
#: adequate constituents snapshot (2026-05-01). Later ones are in the snapshots themselves.
KNOWN_GICS_RECLASSIFICATIONS: tuple[GicsReclassification, ...] = (
    GicsReclassification(
        effective_session=dt.date(2023, 3, 20),
        change="Data Processing & Outsourced Services discontinued; Transaction & Payment "
        "Processing Services created under Financials",
        from_sector="Information Technology",
        to_sector="Financials",
        tickers=("V", "MA", "PYPL", "FIS", "FI", "GPN", "CPAY", "JKHY"),
        source=_GICS_2023_NOTICE,
    ),
    GicsReclassification(
        effective_session=dt.date(2023, 3, 20),
        change="Data Processing & Outsourced Services remainder moved to Commercial & "
        "Professional Services",
        from_sector="Information Technology",
        to_sector="Industrials",
        tickers=("ADP", "PAYX", "BR"),
        source=_GICS_2023_NOTICE,
    ),
    GicsReclassification(
        effective_session=dt.date(2023, 3, 20),
        change="General Merchandise Stores moved to Consumer Staples Merchandise Retail",
        from_sector="Consumer Discretionary",
        to_sector="Consumer Staples",
        tickers=("DG", "DLTR", "TGT"),
        source=_GICS_2023_NOTICE,
    ),
)

#: v1 fundamental field -> feature column. Values are carried AS STORED, with v1's
#: normalisations, and the names say so: v1's `pe_ratio` is P/E divided by 30 and clipped to
#: [-3, 3].
FUNDAMENTAL_FIELD_COLUMNS: dict[str, str] = {
    "roe": "roe_ratio",
    "debt_to_equity": "debt_to_equity_div2_ratio",
    "gross_margin": "gross_margin_ratio",
    "current_ratio": "current_ratio_div3_ratio",
    "pe_ratio": "pe_div30_ratio",
    "pb_ratio": "pb_div5_ratio",
    "fcf_yield": "fcf_yield_ratio",
    "revenue_growth_3y": "revenue_growth_3y_ratio",
    "eps_growth_3y": "eps_growth_3y_ratio",
    "capex_growth_5y": "capex_growth_5y_ratio",
    "payout_ratio": "payout_ratio",
}

SECTOR_COLUMN = "sector_raw"

#: The 13F inputs, raw fund counts. `crucible.features.compute` derives
#: `institutional_accumulation_raw` from them.
INSTITUTIONAL_COLUMNS: dict[str, str] = {
    "n_funds_increasing": "n_funds_increasing_raw",
    "n_funds_decreasing": "n_funds_decreasing_raw",
}

POINT_IN_TIME_COLUMNS: tuple[str, ...] = (
    SECTOR_COLUMN,
    *FUNDAMENTAL_FIELD_COLUMNS.values(),
    *INSTITUTIONAL_COLUMNS.values(),
)

#: v1's staleness bound on a fundamentals snapshot.
MAX_FUNDAMENTAL_STALENESS_SESSIONS = 10
#: The constituents snapshot is written at least weekly, so two weeks old is an outage.
MAX_SECTOR_STALENESS_SESSIONS = 10

#: Form 13F is due 45 calendar days after the quarter ends (17 CFR 240.13f-1).
THIRTEEN_F_FILING_LAG_DAYS = 45

#: v1's cross-sectional distinct-count floor.
FUNDAMENTAL_DISTINCTNESS_FLOOR = 100

#: The share of requested symbols a group snapshot must cover before any of its values are
#: used. Equal to `crucible.data.daily.COVERAGE_FLOOR_RATIO`, restated because `daily` imports
#: this module.
GROUP_COVERAGE_FLOOR_RATIO = 0.90

#: The `schema_version` every row of an EDGAR session must carry. Any other version, or none,
#: stops the compile (`alpha-engine-config-I10733`).
EDGAR_SESSION_SCHEMA_VERSION = 1

_ISO = r"(\d{4}-\d{2}-\d{2})"
_FUNDAMENTAL_KEY_RE = re.compile(rf"^features/{_ISO}/fundamental\.parquet$")
_EDGAR_SESSION_KEY_RE = re.compile(rf"^fundamentals_pit/edgar/v1/sessions/{_ISO}\.parquet$")
_CONSTITUENTS_KEY_RE = re.compile(rf"^market_data/weekly/{_ISO}/constituents\.json$")
_INST_KEY_RE = re.compile(r"^data/inst_ownership/(\d{4})Q([1-4])/latest\.parquet$")

_NEW_YORK = "America/New_York"


def quarter_knowledge_date(year: int, quarter: int) -> dt.date:
    """The 13F filing deadline for a calendar quarter: quarter end + 45 days."""
    month = quarter * 3
    next_month_first = dt.date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    quarter_end = next_month_first - dt.timedelta(days=1)
    return quarter_end + dt.timedelta(days=THIRTEEN_F_FILING_LAG_DAYS)


def distinctness_floor(covered: int) -> int:
    """Distinct non-null values a field needs over ``covered`` names.

    v1's 100, capped at half the cross-section so that a small but real universe is not
    declared degenerate.
    """
    return max(2, min(FUNDAMENTAL_DISTINCTNESS_FLOOR, math.ceil(covered / 2)))


class SnapshotReader(Protocol):
    """The two read operations this module needs. `crucible.store.Store` has both."""

    def list_keys(self, prefix: str = "") -> Iterator[str]: ...

    def get_bytes(self, key: str) -> bytes: ...


class MappingSnapshotReader:
    """An in-memory :class:`SnapshotReader` over ``{key: bytes}``, for fixtures.

    :class:`SnapshotPointInTimeSource` runs its real resolution over it.
    """

    def __init__(self, objects: Mapping[str, bytes]) -> None:
        self._objects = dict(objects)

    def list_keys(self, prefix: str = "") -> Iterator[str]:
        return iter(sorted(k for k in self._objects if k.startswith(prefix)))

    def get_bytes(self, key: str) -> bytes:
        try:
            return self._objects[key]
        except KeyError as exc:
            raise FileNotFoundError(key) from exc


@dataclass(frozen=True)
class GroupReading:
    """What one input group measured on one session, and why not if it did not."""

    group: GroupName
    state: GroupState
    snapshot: str | None
    knowledge_date: str | None
    covered: int
    expected: int
    detail: str
    #: column -> reason, for fields unmeasured while the group itself measured.
    unmeasured_fields: dict[str, str] = field(default_factory=dict)
    #: How the value was resolved. Only the sector group can read anything but
    #: :data:`POINT_IN_TIME_MODE`.
    source_mode: SourceMode = POINT_IN_TIME_MODE
    #: The public reclassifications the resolved map gets wrong on this session. Empty for a
    #: point-in-time reading.
    known_look_ahead: tuple[GicsReclassification, ...] = ()

    @property
    def metric_status(self) -> str:
        if self.state == "measured":
            return "FAIL" if self.unmeasured_fields else "OK"
        if self.state in ("predates_source", "not_supplied"):
            return "unmeasurable"
        return "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "state": self.state,
            "snapshot": self.snapshot,
            "knowledge_date": self.knowledge_date,
            "covered": self.covered,
            "expected": self.expected,
            "detail": self.detail,
            "unmeasured_fields": dict(sorted(self.unmeasured_fields.items())),
            "source_mode": self.source_mode,
            "known_look_ahead": [r.to_dict() for r in self.known_look_ahead],
        }


@dataclass(frozen=True)
class PointInTimeInputs:
    """One session's point-in-time inputs, and the readings that qualify them."""

    trading_day: dt.date
    frame: pd.DataFrame
    readings: tuple[GroupReading, ...]
    source: str
    snapshot_id: str

    def unmeasured_columns(self) -> frozenset[str]:
        """Every point-in-time column that measured nothing on this session."""
        out: set[str] = set()
        for reading in self.readings:
            if reading.state != "measured":
                out.update(_GROUP_COLUMNS[reading.group])
            out.update(reading.unmeasured_fields)
        return frozenset(out)

    @property
    def sector_source_mode(self) -> SourceMode | None:
        """The sector reading's mode, or None when sector measured nothing.

        `crucible.features.compute` stamps it on every row as
        `sector_earliest_snapshot_backfill_raw`.
        """
        sector = next(r for r in self.readings if r.group == "sector")
        return sector.source_mode if sector.state == "measured" else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sector_source_mode": self.sector_source_mode,
            "source": self.source,
            "snapshot_id": self.snapshot_id,
            "trading_day": self.trading_day.isoformat(),
            "readings": [r.to_dict() for r in self.readings],
            "unmeasured_columns": sorted(self.unmeasured_columns()),
        }


_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "fundamental": tuple(FUNDAMENTAL_FIELD_COLUMNS.values()),
    "sector": (SECTOR_COLUMN,),
    "institutional": tuple(INSTITUTIONAL_COLUMNS.values()),
}


def _empty_frame(symbols: Sequence[str]) -> pd.DataFrame:
    import pandas as pd

    frame = pd.DataFrame({"ticker": sorted(set(symbols))})
    frame[SECTOR_COLUMN] = pd.Series([None] * len(frame), dtype="object")
    for column in (*FUNDAMENTAL_FIELD_COLUMNS.values(), *INSTITUTIONAL_COLUMNS.values()):
        frame[column] = float("nan")
    return frame


class PointInTimeSource(ABC):
    """One adapter: the non-price inputs known before a trading day."""

    name: str = "abstract"

    @abstractmethod
    def load(self, *, trading_day: dt.date, symbols: Sequence[str]) -> PointInTimeInputs:
        """The inputs admissible for ``trading_day``, one row per symbol."""

    @abstractmethod
    def snapshot_id(self) -> str:
        """Which store was read — recorded beside the panel's own snapshot id."""


class UnavailablePointInTimeSource(PointInTimeSource):
    """A run that declares, by name and with a reason, that it has no such inputs.

    For a fixture market with no fundamentals, where an empty store would read as an outage.
    Every group reads ``not_supplied``. Production never constructs it.
    """

    name = "unavailable"

    def __init__(self, *, reason: str) -> None:
        if not reason.strip():
            raise ValueError("an unavailable point-in-time source must say why")
        self.reason = reason

    def load(self, *, trading_day: dt.date, symbols: Sequence[str]) -> PointInTimeInputs:
        expected = len(set(symbols))
        readings = tuple(
            GroupReading(
                group=group,
                state="not_supplied",
                snapshot=None,
                knowledge_date=None,
                covered=0,
                expected=expected,
                detail=f"declared unavailable: {self.reason}",
            )
            for group in ("fundamental", "sector", "institutional")
        )
        return PointInTimeInputs(
            trading_day=trading_day,
            frame=_empty_frame(symbols),
            readings=readings,
            source=self.name,
            snapshot_id=self.snapshot_id(),
        )

    def snapshot_id(self) -> str:
        return f"unavailable:{self.reason}"


def _sessions_between(start: dt.date, end: dt.date) -> int:
    """NYSE sessions in ``(start, end]``."""
    from crucible.calendar import count_trading_days  # noqa: PLC0415 - krepis is heavy

    return int(count_trading_days(start, end))


class SnapshotPointInTimeSource(PointInTimeSource):
    """v1's dated snapshots, read-only, in the data bucket.

    ``reader`` is any :class:`SnapshotReader` rooted at that bucket. Listings and parsed
    snapshots are cached per instance, because `data.heal` compiles hundreds of sessions
    through one source.
    """

    name = "v1-snapshots"

    def __init__(self, reader: SnapshotReader, *, label: str) -> None:
        self._reader = reader
        self._label = label
        self._listing: dict[str, list[str]] = {}
        self._parquet_cache: dict[str, Any] = {}
        self._json_cache: dict[str, Any] = {}
        self._sector_names_cache: dict[str, frozenset[str]] = {}

    def snapshot_id(self) -> str:
        return f"v1-snapshots:{self._label}"

    # -- reads ---------------------------------------------------------------

    def _keys(self, prefix: str) -> list[str]:
        if prefix not in self._listing:
            self._listing[prefix] = sorted(self._reader.list_keys(prefix))
        return self._listing[prefix]

    def _parquet(self, key: str) -> pd.DataFrame:
        if key not in self._parquet_cache:
            import pandas as pd

            try:
                payload = self._reader.get_bytes(key)
            except Exception as exc:
                raise MissingSourceError(
                    f"point-in-time snapshot {key!r} is listed but could not be read: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._parquet_cache[key] = pd.read_parquet(io.BytesIO(payload))
        return self._parquet_cache[key]

    def _json(self, key: str) -> dict[str, Any]:
        if key not in self._json_cache:
            read = read_document(key, lambda: self._reader.get_bytes(key))
            if read.document is None:
                raise MissingSourceError(
                    f"point-in-time snapshot {key!r} is listed but could not be read as an "
                    f"object: {read.problem}"
                )
            self._json_cache[key] = read.document
        return self._json_cache[key]

    # -- resolution ------------------------------------------------------------

    def load(self, *, trading_day: dt.date, symbols: Sequence[str]) -> PointInTimeInputs:
        wanted = sorted(set(symbols))
        if not wanted:
            raise ValueError("point-in-time inputs need a declared set of symbols")
        frame = _empty_frame(wanted).set_index("ticker")
        readings = (
            self._load_fundamentals(trading_day, wanted, frame),
            self._load_sector(trading_day, wanted, frame),
            self._load_institutional(trading_day, wanted, frame),
        )
        return PointInTimeInputs(
            trading_day=trading_day,
            frame=frame.reset_index(),
            readings=readings,
            source=self.name,
            snapshot_id=self.snapshot_id(),
        )

    def _require_listing(self, prefix: str, pattern: re.Pattern[str]) -> list[re.Match[str]]:
        matches = [m for key in self._keys(prefix) if (m := pattern.match(key))]
        if not matches:
            raise MissingSourceError(
                f"point-in-time source {self.snapshot_id()!r} holds no object matching "
                f"{pattern.pattern!r} under {prefix!r}. An empty source is a wrong bucket "
                "or an outage, not a market with no fundamentals, and reading it as the "
                "second would null every pillar on every session without a word."
            )
        return matches

    # -- fundamental-group resolution parameters, overridable per source ----
    #
    # v1's snapshots and the EDGAR tree differ only in prefix, key regex and key function; the
    # knowledge rule and every floor are shared. A new source implements these hooks.

    def _fundamental_source_prefix(self) -> str:
        return "features/"

    def _fundamental_key_pattern(self) -> re.Pattern[str]:
        return _FUNDAMENTAL_KEY_RE

    def _fundamental_key(self, label: dt.date) -> str:
        return fundamental_snapshot_key(label)

    def _validate_fundamental_snapshot(
        self, key: str, label: dt.date, snapshot: pd.DataFrame
    ) -> None:
        """A hook for a subclass to refuse a snapshot beyond the base shape checks. A no-op here,
        because v1's snapshots declare nothing about themselves.
        """

    def _load_fundamentals(
        self, day: dt.date, wanted: list[str], frame: pd.DataFrame
    ) -> GroupReading:
        prefix = self._fundamental_source_prefix()
        pattern = self._fundamental_key_pattern()
        labels = sorted(
            dt.date.fromisoformat(m.group(1)) for m in self._require_listing(prefix, pattern)
        )
        admissible = [label for label in labels if label < day]
        if not admissible:
            return GroupReading(
                group="fundamental",
                state="predates_source",
                snapshot=None,
                knowledge_date=None,
                covered=0,
                expected=len(wanted),
                detail=(
                    f"no fundamentals snapshot is labelled before {day}; the earliest is "
                    f"{labels[0]}"
                ),
            )
        label = admissible[-1]
        key = self._fundamental_key(label)
        age = _sessions_between(label, day)
        if age > MAX_FUNDAMENTAL_STALENESS_SESSIONS:
            return GroupReading(
                group="fundamental",
                state="stale",
                snapshot=key,
                knowledge_date=label.isoformat(),
                covered=0,
                expected=len(wanted),
                detail=(
                    f"newest admissible fundamentals snapshot {key} is {age} sessions before "
                    f"{day}, beyond the {MAX_FUNDAMENTAL_STALENESS_SESSIONS}-session bound"
                ),
            )
        snapshot = self._parquet(key)
        self._validate_fundamental_snapshot(key, label, snapshot)
        missing = [c for c in ("ticker", *FUNDAMENTAL_FIELD_COLUMNS) if c not in snapshot.columns]
        # A snapshot older than a field does not carry it: that field is unmeasured on the session,
        # and the snapshot is still used.
        if "ticker" in missing:
            raise MissingSourceError(f"{key!r} carries no `ticker` column")
        block = snapshot.drop_duplicates("ticker", keep="last").set_index("ticker")
        covered_names = sorted(set(block.index) & set(wanted))
        reading = _coverage_reading("fundamental", key, label, covered_names, wanted)
        if reading is not None:
            return reading
        floor = distinctness_floor(len(covered_names))
        unmeasured: dict[str, str] = {}
        for v1_field, column in FUNDAMENTAL_FIELD_COLUMNS.items():
            if v1_field not in block.columns:
                unmeasured[column] = f"{key} does not carry `{v1_field}`"
                continue
            values = block.loc[covered_names, v1_field].astype(float)
            distinct = int(values.dropna().nunique())
            if distinct < floor:
                unmeasured[column] = (
                    f"`{v1_field}` carries {distinct} distinct value(s) over "
                    f"{len(covered_names)} names in {key}, below the floor of {floor}: "
                    "non-null, and not informative"
                )
                continue
            frame.loc[covered_names, column] = values.to_numpy()
        return GroupReading(
            group="fundamental",
            state="measured",
            snapshot=key,
            knowledge_date=label.isoformat(),
            covered=len(covered_names),
            expected=len(wanted),
            detail=f"{key}: {len(covered_names)} of {len(wanted)} names",
            unmeasured_fields=unmeasured,
        )

    def _load_sector(self, day: dt.date, wanted: list[str], frame: pd.DataFrame) -> GroupReading:
        labels = sorted(
            dt.date.fromisoformat(m.group(1))
            for m in self._require_listing("market_data/weekly/", _CONSTITUENTS_KEY_RE)
        )
        # A document labelled D is fetched no earlier than the evening before D, so only labels up
        # to a week past `day` can be admissible.
        candidates = [label for label in labels if label <= day + dt.timedelta(days=7)]
        chosen: tuple[str, dt.date, dict[str, Any]] | None = None
        for label in reversed(candidates):
            key = constituents_key(label)
            knowledge_date, document = self._sector_knowledge_date(key)
            if knowledge_date < day:
                chosen = (key, knowledge_date, document)
                break
        backfill = self._earliest_adequate_sector_snapshot(labels, wanted)
        if backfill is not None and backfill[1] >= day:
            # The flagged backfill (`alpha-engine-config-I10733`). It also replaces a `chosen` map
            # that is not adequate, because it covers every session before the first adequate one.
            return self._backfilled_sector(day, wanted, frame, *backfill)
        if chosen is None:
            return GroupReading(
                group="sector",
                state="predates_source",
                snapshot=None,
                knowledge_date=None,
                covered=0,
                expected=len(wanted),
                detail=f"no constituents snapshot was fetched before {day}",
            )
        key, knowledge_date, document = chosen
        age = _sessions_between(knowledge_date, day)
        if age > MAX_SECTOR_STALENESS_SESSIONS:
            return GroupReading(
                group="sector",
                state="stale",
                snapshot=key,
                knowledge_date=knowledge_date.isoformat(),
                covered=0,
                expected=len(wanted),
                detail=(
                    f"newest admissible constituents snapshot {key} was fetched {age} sessions "
                    f"before {day}, beyond the {MAX_SECTOR_STALENESS_SESSIONS}-session bound"
                ),
            )
        sector_map = document.get("sector_map")
        if not isinstance(sector_map, dict):
            raise MissingSourceError(f"{key!r} carries no `sector_map` object")
        covered_names = sorted(
            t for t in wanted if isinstance(sector_map.get(t), str) and sector_map[t].strip()
        )
        reading = _coverage_reading("sector", key, knowledge_date, covered_names, wanted)
        if reading is not None:
            return reading
        frame.loc[covered_names, SECTOR_COLUMN] = [sector_map[t] for t in covered_names]
        return GroupReading(
            group="sector",
            state="measured",
            snapshot=key,
            knowledge_date=knowledge_date.isoformat(),
            covered=len(covered_names),
            expected=len(wanted),
            detail=f"{key} (fetched {document['fetched_at']}): {len(covered_names)} names",
        )

    def _sector_knowledge_date(self, key: str) -> tuple[dt.date, dict[str, Any]]:
        import pandas as pd

        document = self._json(key)
        fetched = document.get("fetched_at")
        if not isinstance(fetched, str) or not fetched:
            raise MissingSourceError(
                f"{key!r} records no `fetched_at`, so when it became known cannot be "
                "established; a sector map of unknown knowledge time cannot be admitted "
                "to any session"
            )
        known = pd.Timestamp(fetched)
        if known.tzinfo is None:
            raise MissingSourceError(f"{key!r} `fetched_at`={fetched!r} carries no timezone")
        return known.tz_convert(_NEW_YORK).date(), document

    def _earliest_adequate_sector_snapshot(
        self, labels: list[dt.date], wanted: list[str]
    ) -> tuple[str, dt.date, dict[str, Any]] | None:
        """The earliest-FETCHED constituents snapshot that covers
        :data:`GROUP_COVERAGE_FLOOR_RATIO`.

        Ordered by knowledge date, not folder label. The earliest map in the store covers only
        the S&P 500, so it is not adequate.
        """
        wanted_set = frozenset(wanted)
        best: tuple[str, dt.date, dict[str, Any]] | None = None
        for label in labels:
            # Once labels pass the best knowledge date by a week, no later one can be known earlier.
            if best is not None and label > best[1] + dt.timedelta(days=7):
                break
            key = constituents_key(label)
            knowledge_date, document = self._sector_knowledge_date(key)
            if best is not None and knowledge_date >= best[1]:
                continue
            covered = len(self._sector_names(key, document) & wanted_set)
            if covered / len(wanted) >= GROUP_COVERAGE_FLOOR_RATIO:
                best = (key, knowledge_date, document)
        return best

    def _sector_names(self, key: str, document: dict[str, Any]) -> frozenset[str]:
        """The tickers a map labels, cached: a heal asks this once per session."""
        if key not in self._sector_names_cache:
            sector_map = document.get("sector_map")
            if not isinstance(sector_map, dict):
                raise MissingSourceError(f"{key!r} carries no `sector_map` object")
            self._sector_names_cache[key] = frozenset(
                t for t, v in sector_map.items() if isinstance(v, str) and v.strip()
            )
        return self._sector_names_cache[key]

    def _backfilled_sector(
        self,
        day: dt.date,
        wanted: list[str],
        frame: pd.DataFrame,
        key: str,
        knowledge_date: dt.date,
        document: dict[str, Any],
    ) -> GroupReading:
        sector_map = document["sector_map"]
        covered_names = sorted(
            t for t in wanted if isinstance(sector_map.get(t), str) and sector_map[t].strip()
        )
        frame.loc[covered_names, SECTOR_COLUMN] = [sector_map[t] for t in covered_names]
        look_ahead = tuple(
            r for r in KNOWN_GICS_RECLASSIFICATIONS if day < r.effective_session <= knowledge_date
        )
        named = "; ".join(
            f"{r.from_sector}->{r.to_sector} effective {r.effective_session} "
            f"({', '.join(r.tickers)})"
            for r in look_ahead
        )
        return GroupReading(
            group="sector",
            state="measured",
            snapshot=key,
            knowledge_date=knowledge_date.isoformat(),
            covered=len(covered_names),
            expected=len(wanted),
            detail=(
                f"{EARLIEST_SNAPSHOT_BACKFILL_MODE}: no universe-covering sector map was "
                f"fetched before {day}; {key} (fetched {document['fetched_at']}, AFTER the "
                f"session) supplies {len(covered_names)} names. Known look-ahead: "
                + (named or "no enumerated GICS structure change falls in the gap")
                + ". Single-company reclassifications are not enumerated."
            ),
            source_mode=EARLIEST_SNAPSHOT_BACKFILL_MODE,
            known_look_ahead=look_ahead,
        )

    def _load_institutional(
        self, day: dt.date, wanted: list[str], frame: pd.DataFrame
    ) -> GroupReading:
        quarters = sorted(
            (int(m.group(1)), int(m.group(2)))
            for m in self._require_listing("data/inst_ownership/", _INST_KEY_RE)
        )
        admissible = [q for q in quarters if quarter_knowledge_date(*q) < day]
        if not admissible:
            return GroupReading(
                group="institutional",
                state="predates_source",
                snapshot=None,
                knowledge_date=None,
                covered=0,
                expected=len(wanted),
                detail=(
                    f"no 13F quarter's filing deadline precedes {day}; the earliest held is "
                    f"{quarters[0][0]}Q{quarters[0][1]}"
                ),
            )
        year, quarter = admissible[-1]
        key = inst_ownership_key(year, quarter)
        known = quarter_knowledge_date(year, quarter)
        # One missing quarter is tolerated, because the SEC's bulk data appears weeks after its
        # deadline; a second is an outage.
        skipped = _quarter_offset(year, quarter, 2)
        if quarter_knowledge_date(*skipped) < day:
            return GroupReading(
                group="institutional",
                state="stale",
                snapshot=key,
                knowledge_date=known.isoformat(),
                covered=0,
                expected=len(wanted),
                detail=(
                    f"newest 13F quarter held is {year}Q{quarter}; the filing deadline of "
                    f"{skipped[0]}Q{skipped[1]} ({quarter_knowledge_date(*skipped)}) has also "
                    f"passed by {day}, so two quarters are missing"
                ),
            )
        table = self._parquet(key)
        needed = ["ticker", *INSTITUTIONAL_COLUMNS]
        absent = [c for c in needed if c not in table.columns]
        if absent:
            raise MissingSourceError(f"{key!r} is missing column(s) {absent}")
        block = table.drop_duplicates("ticker", keep="last").set_index("ticker")
        covered_names = sorted(set(block.index) & set(wanted))
        reading = _coverage_reading("institutional", key, known, covered_names, wanted)
        if reading is not None:
            return reading
        floor = distinctness_floor(len(covered_names))
        unmeasured: dict[str, str] = {}
        for v1_field, column in INSTITUTIONAL_COLUMNS.items():
            values = block.loc[covered_names, v1_field].astype(float)
            distinct = int(values.dropna().nunique())
            if distinct < floor:
                unmeasured[column] = (
                    f"`{v1_field}` carries {distinct} distinct value(s) over "
                    f"{len(covered_names)} names in {key}, below the floor of {floor}"
                )
                continue
            frame.loc[covered_names, column] = values.to_numpy()
        return GroupReading(
            group="institutional",
            state="measured",
            snapshot=key,
            knowledge_date=known.isoformat(),
            covered=len(covered_names),
            expected=len(wanted),
            detail=f"{key} (public from {known}): {len(covered_names)} of {len(wanted)} names",
            unmeasured_fields=unmeasured,
        )


class FilingDatePointInTimeSource(SnapshotPointInTimeSource):
    """SEC EDGAR XBRL `companyfacts`, keyed by the filing date every fact carries
    (`alpha-engine-config-I10733`).

    Only the fundamental group differs from :class:`SnapshotPointInTimeSource`, through the
    ``_fundamental_*`` hooks.

    A row that breaks the producer's own contract raises :class:`MissingSourceError`: a wrong
    `schema_version`, a `knowledge_date` that is not the file's label, or a `latest_filed` that
    is null or later than the label, which is a look-ahead. It never reads as `stale`, which
    would pass a corrupt write off as an outage.
    """

    name = "edgar-filing-date"

    def snapshot_id(self) -> str:
        return f"edgar-filing-date:{self._label}"

    def _fundamental_source_prefix(self) -> str:
        return "fundamentals_pit/edgar/v1/sessions/"

    def _fundamental_key_pattern(self) -> re.Pattern[str]:
        return _EDGAR_SESSION_KEY_RE

    def _fundamental_key(self, label: dt.date) -> str:
        return edgar_fundamentals_session_key(label)

    def _validate_fundamental_snapshot(
        self, key: str, label: dt.date, snapshot: pd.DataFrame
    ) -> None:
        if "schema_version" not in snapshot.columns:
            raise MissingSourceError(f"{key!r} carries no `schema_version` column")
        versions = snapshot["schema_version"]
        if versions.isna().any() or set(versions.dropna().unique().tolist()) != {
            EDGAR_SESSION_SCHEMA_VERSION
        }:
            raise MissingSourceError(
                f"{key!r} `schema_version` is not exactly [{EDGAR_SESSION_SCHEMA_VERSION}] "
                f"for every row (found {sorted(versions.dropna().unique().tolist())!r}, "
                f"{int(versions.isna().sum())} null)"
            )
        if "knowledge_date" not in snapshot.columns:
            raise MissingSourceError(f"{key!r} carries no `knowledge_date` column")
        knowledge = snapshot["knowledge_date"]
        label_iso = label.isoformat()
        if knowledge.isna().any() or set(knowledge.dropna().unique().tolist()) != {label_iso}:
            raise MissingSourceError(
                f"{key!r} `knowledge_date` does not equal its own label {label_iso} for "
                f"every row (found {sorted(knowledge.dropna().unique().tolist())!r})"
            )
        if "latest_filed" not in snapshot.columns:
            raise MissingSourceError(f"{key!r} carries no `latest_filed` column")
        filed = snapshot["latest_filed"]
        if filed.isna().any():
            raise MissingSourceError(
                f"{key!r} carries a null `latest_filed` for at least one row — a filing "
                "date of unknown knowledge time cannot be admitted to any session"
            )
        look_ahead = filed[filed > label_iso]
        if not look_ahead.empty:
            raise MissingSourceError(
                f"{key!r} carries `latest_filed` > its own label {label_iso} "
                f"(e.g. {look_ahead.iloc[0]!r}) — a look-ahead in the producer, refused "
                "rather than silently admitted"
            )


#: The source PRODUCTION compiles the feature layer from: ONE fact, read by the constructor
#: (`crucible.track_a._point_in_time_source`) and by the detector
#: (`crucible.features.depth.check_feature_layer_provenance`). A heal that ran an older
#: release once wrote 92 sessions from the other source into this layer, and no reading went
#: red (`alpha-engine-config-I10733`, `alpha-engine-config-I10978`).
PRODUCTION_FUNDAMENTALS_SOURCE_CLASS: type[SnapshotPointInTimeSource] = FilingDatePointInTimeSource
PRODUCTION_FUNDAMENTALS_SOURCE = PRODUCTION_FUNDAMENTALS_SOURCE_CLASS.name


def _quarter_offset(year: int, quarter: int, offset: int) -> tuple[int, int]:
    index = year * 4 + (quarter - 1) + offset
    return index // 4, index % 4 + 1


def _coverage_reading(
    group: GroupName,
    key: str,
    knowledge_date: dt.date,
    covered_names: list[str],
    wanted: list[str],
) -> GroupReading | None:
    ratio = len(covered_names) / len(wanted)
    if ratio >= GROUP_COVERAGE_FLOOR_RATIO:
        return None
    return GroupReading(
        group=group,
        state="below_coverage",
        snapshot=key,
        knowledge_date=knowledge_date.isoformat(),
        covered=len(covered_names),
        expected=len(wanted),
        detail=(
            f"{key} covers {len(covered_names)} of {len(wanted)} requested names "
            f"({ratio:.3f}), below the {GROUP_COVERAGE_FLOOR_RATIO:.2f} floor; none of its "
            "values are used on this session"
        ),
    )
