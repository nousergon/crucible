"""Month-to-date AWS spend, read from the expense collector's Cost Explorer series (plan §6 rows 2
and 4).

**This module makes no Cost Explorer call** (`alpha-engine-config-I11707`). nousergon-data's
expense collector publishes a daily series per `system` tag in `expenses/latest.json`, and
:class:`CollectorSpendClient` answers the `get_cost_and_usage` request shapes below from it.

**A ceiling that could not be read is UNMEASURABLE, never zero.** Every failure RAISES
:class:`CostUnreadableError` with the underlying exception class.

**Tag-filtered and unfiltered are the same reader**: the tag filter is a parameter and the
ceiling belongs to the caller. The client is injected and the tag comes from
:mod:`crucible.tags`, so no account id, ARN or region appears here.

**Every read is cached and budgeted** (`alpha-engine-config-I10389`), because
`ce:GetCostAndUsage` is billed **per request at $0.01** and an uncached reader once issued 44,167
calls in four days. A closed window never changes, so it is memoized for the process; an open one
gets a TTL (:class:`CostExplorerCache`). A cache miss past the per-process budget
(`CRUCIBLE_CE_CALL_BUDGET`) raises :class:`CostExplorerBudgetExceededError` before the request is
made.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import NotRequired, Protocol, TypedDict, Unpack, cast

from crucible.tags import TAG_KEY, TAG_VALUE

__all__ = [
    "ClosedMonthReading",
    "CostExplorerBudgetExceededError",
    "CostExplorerCache",
    "CollectorSpendClient",
    "CostReading",
    "CostUnreadableError",
    "DailyReading",
    "DEFAULT_CE_CALL_BUDGET",
    "DEFAULT_CE_OPEN_WINDOW_TTL_SECONDS",
    "EXPENSES_MAX_AGE",
    "EXPENSES_URI_VAR",
    "closed_month_usd",
    "default_cache",
    "default_client",
    "month_to_date_usd",
    "reset_default_cache",
    "trailing_daily_usd",
]


class CostUnreadableError(RuntimeError):
    """Cost Explorer could not answer, so there is no number. Raised rather than returning 0.0,
    which would look like an account that spent nothing.
    """


class CostExplorerBudgetExceededError(RuntimeError):
    """A process asked Cost Explorer more times than its declared budget.

    Raised BEFORE the request, because each one is billed. `crucible.gate` renders it
    UNMEASURABLE, as it does :class:`CostUnreadableError`.
    """


#: Per-process call budget, sized for one `crucible gate` or `crucible board` run, which reads a
#: handful of windows. A script that needs more passes its own `CostExplorerCache` or raises
#: `CRUCIBLE_CE_CALL_BUDGET`.
DEFAULT_CE_CALL_BUDGET = 25

#: How long a reading for a window that has not closed is trusted. Cost Explorer lags about 24 h, so
#: a shorter TTL buys no fresher number.
DEFAULT_CE_OPEN_WINDOW_TTL_SECONDS = 900


class _TimePeriod(TypedDict):
    Start: str
    End: str


class _TagValues(TypedDict):
    Key: str
    Values: list[str]


class _TagFilter(TypedDict):
    Tags: _TagValues


class _CostRequest(TypedDict):
    """The `ce:GetCostAndUsage` request shape this module builds."""

    TimePeriod: _TimePeriod
    Granularity: str
    Metrics: NotRequired[list[str]]
    Filter: NotRequired[_TagFilter]


class _MetricAmount(TypedDict, total=False):
    Amount: str
    Unit: str


class _PeriodTotal(TypedDict, total=False):
    UnblendedCost: _MetricAmount


class _ResultByTime(TypedDict, total=False):
    TimePeriod: _TimePeriod
    Total: _PeriodTotal
    Estimated: bool


class CostResponse(TypedDict, total=False):
    """The part of a `ce:GetCostAndUsage` response this module reads."""

    ResultsByTime: list[_ResultByTime]


class SpendClient(Protocol):
    """The one call every reader here makes: a Cost Explorer client, or
    :class:`CollectorSpendClient` answering the same request shape."""

    def get_cost_and_usage(self, **request: Unpack[_CostRequest]) -> CostResponse: ...


@dataclass
class _CacheEntry:
    value: object
    fetched_monotonic: float
    closed: bool


class CostExplorerCache:
    """Per-process memoization and a hard call budget for Cost Explorer reads.

    Keyed on the exact parameters of one request. A **closed** window is cached for the life of
    the process; an **open** one for `open_window_ttl_seconds`.

    Every MISS counts, and :class:`CostExplorerBudgetExceededError` is raised once `budget` is
    exceeded, BEFORE `fetch`. A failed fetch counts too: it was still a billable request.

    `clock` is injectable so a test can pin "today".
    """

    def __init__(
        self,
        *,
        budget: int = DEFAULT_CE_CALL_BUDGET,
        open_window_ttl_seconds: float = DEFAULT_CE_OPEN_WINDOW_TTL_SECONDS,
        clock: Callable[[], dt.date] = dt.date.today,
    ) -> None:
        self._budget = budget
        self._ttl = open_window_ttl_seconds
        self._clock = clock
        self._store: dict[tuple[object, ...], _CacheEntry] = {}
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        """Requests actually issued (cache misses), this process."""
        return self._calls

    @property
    def budget(self) -> int:
        return self._budget

    def is_window_closed(self, end: dt.date) -> bool:
        """Whether a request whose exclusive `End` is `end` has fully elapsed. A window whose `end`
        IS today counts as open, because its last day may not have settled yet.
        """
        return end < self._clock()

    def get_or_fetch[T](
        self, key: tuple[object, ...], *, closed: bool, fetch: Callable[[], T]
    ) -> T:
        with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                if entry.closed or (time.monotonic() - entry.fetched_monotonic) < self._ttl:
                    # One key is one request, so this is what its `fetch` returned.
                    return cast("T", entry.value)
            if self._calls >= self._budget:
                raise CostExplorerBudgetExceededError(
                    f"Cost Explorer call budget of {self._budget} exhausted for this "
                    f"process, on key {key!r}. `ce:GetCostAndUsage` and "
                    "`ce:ListCostAllocationTags` are billed per request at $0.01 -- "
                    "raising rather than spending past the declared budget. Set "
                    "CRUCIBLE_CE_CALL_BUDGET if this process genuinely reads more "
                    "distinct windows than that."
                )
            self._calls += 1
            value = fetch()
            self._store[key] = _CacheEntry(
                value=value, fetched_monotonic=time.monotonic(), closed=closed
            )
            return value

    def snapshot(self) -> dict[str, object]:
        """Every cached reading's key and closedness, for a caller that persists this process's Cost
        Explorer activity.
        """
        return {
            "calls": self._calls,
            "budget": self._budget,
            "entries": [{"key": list(key), "closed": e.closed} for key, e in self._store.items()],
        }


def _budget_from_env() -> int:
    raw = os.environ.get("CRUCIBLE_CE_CALL_BUDGET")
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_CE_CALL_BUDGET


_default_cache: CostExplorerCache | None = None
_default_cache_lock = threading.Lock()


def default_cache() -> CostExplorerCache:
    """The process-wide cache and budget, created on first use. Shared by `crucible.cost` and
    `crucible.tags`, so one budget bounds the whole process.
    """
    global _default_cache
    with _default_cache_lock:
        if _default_cache is None:
            _default_cache = CostExplorerCache(budget=_budget_from_env())
        return _default_cache


def reset_default_cache() -> None:
    """Test-only: drop the process-wide cache so tests do not share readings or budget."""
    global _default_cache
    with _default_cache_lock:
        _default_cache = None


@dataclass(frozen=True)
class CostReading:
    """One month-to-date amount, and exactly what was asked for."""

    start: dt.date
    end: dt.date
    amount_usd: float
    tag_filter: str | None

    @property
    def scope(self) -> str:
        return self.tag_filter or "the whole account"

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "amount_usd": self.amount_usd,
            "tag_filter": self.tag_filter,
        }


@dataclass(frozen=True)
class DailyReading:
    """One amount per COMPLETE calendar day over ``[start, end)``, oldest first. ``end`` is the day
    the reading was taken, so the partial current day is never included.
    """

    start: dt.date
    end: dt.date
    amounts_usd: tuple[float, ...]
    tag_filter: str | None

    @property
    def scope(self) -> str:
        return self.tag_filter or "the whole account"

    @property
    def total_usd(self) -> float:
        return sum(self.amounts_usd)

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "amounts_usd": list(self.amounts_usd),
            "tag_filter": self.tag_filter,
        }


@dataclass(frozen=True)
class ClosedMonthReading:
    """The unblended total for one CLOSED prior calendar month (`alpha-engine-config-I9946`), which
    the in-progress readers never compare with the ceiling.

    ``estimated`` is Cost Explorer's own flag: while it is `True` the number can still move.
    """

    start: dt.date
    end: dt.date
    amount_usd: float
    estimated: bool
    tag_filter: str | None

    @property
    def scope(self) -> str:
        return self.tag_filter or "the whole account"

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "amount_usd": self.amount_usd,
            "estimated": self.estimated,
            "tag_filter": self.tag_filter,
        }


def _validator_refusal(error: Mapping[str, object]) -> str:
    """`` (<reason>)`` when a validation error is one of the allocation validators' declared static
    refusals, else ``""``.

    The diagnostic prints paths and types only, because an input may hold a private resource id.
    A reason is printed only when it is in :data:`crucible.cost_allocation.VALIDATOR_REFUSALS`, a
    set of literals that carry no input.
    """
    if error.get("type") != "value_error":
        return ""
    from crucible.cost_allocation import VALIDATOR_REFUSALS  # noqa: PLC0415 - scoped only

    reason = str(error.get("msg", "")).removeprefix("Value error, ")
    return f" ({reason})" if reason in VALIDATOR_REFUSALS else ""


#: Names the expense collector's rollup, an `s3://bucket/key` URI, so no bucket name lives in this
#: tree.
EXPENSES_URI_VAR = "CRUCIBLE_EXPENSES_URI"

#: The collector runs twice a day. A rollup older than this has missed at least two runs and is
#: stale.
EXPENSES_MAX_AGE = dt.timedelta(hours=36)


class _S3Body(Protocol):
    def read(self) -> bytes: ...


class _S3Reader(Protocol):
    """The one S3 call :class:`CollectorSpendClient` makes."""

    def get_object(self, *, Bucket: str, Key: str) -> Mapping[str, _S3Body]: ...


class _SeriesDay(TypedDict):
    date: str
    estimated: NotRequired[bool]
    by_system_usd: NotRequired[dict[str, float]]


class _DailyBySystem(TypedDict, total=False):
    tag_key: str
    complete: bool
    days: list[_SeriesDay]


class _AwsDetail(TypedDict, total=False):
    daily_by_system: _DailyBySystem
    daily_by_system_error: str
    cost_allocation: dict[str, object]


class _Provider(TypedDict, total=False):
    key: str
    detail: _AwsDetail


class _ExpensesRollup(TypedDict):
    """The part of `expenses/latest.json` :class:`CollectorSpendClient` reads."""

    as_of: str
    providers: NotRequired[list[_Provider]]


class CollectorSpendClient:
    """Answers this module's `get_cost_and_usage` request shapes from the expense collector's daily
    series.

    The series is at `providers[key=aws].detail.daily_by_system`: one entry per closed UTC day,
    with Cost Explorer's `Estimated` flag and one amount per `system` tag value, the untagged
    remainder included.

    **Anything the file cannot answer RAISES**: a rollup older than :data:`EXPENSES_MAX_AGE`, a
    missing or truncated series, a recorded series error, or a day outside it.
    `_get_cost_and_usage` turns each into :class:`CostUnreadableError`.
    """

    def __init__(
        self,
        uri: str,
        *,
        s3: _S3Reader | None = None,
        now: Callable[[], dt.datetime] | None = None,
        max_age: dt.timedelta = EXPENSES_MAX_AGE,
    ) -> None:
        if not uri.startswith("s3://") or "/" not in uri[len("s3://") :]:
            raise CostUnreadableError(f"{EXPENSES_URI_VAR} is not an s3://bucket/key URI: {uri!r}")
        self._bucket, self._key = uri[len("s3://") :].split("/", 1)
        # `object`, not `_S3Reader`: `_load` may store an untyped boto3 client here.
        self._s3: object = s3
        self._now = now or (lambda: dt.datetime.now(dt.UTC))
        self._max_age = max_age
        self._days: dict[dt.date, _SeriesDay] | None = None
        self._scope: str | None = None
        self._allocation: dict[str, object] | None = None
        self._allocated_amounts: dict[dt.date, float] | None = None

    @property
    def cache_namespace(self) -> str:
        return f"{self._bucket}/{self._key}:{self._scope or 'account'}"

    @property
    def scope_label(self) -> str | None:
        return f"allocated {self._scope}" if self._scope else None

    def for_scope(self, scope: str) -> CollectorSpendClient:
        """Keep the account reader intact while projecting a verified allocation."""
        import copy  # noqa: PLC0415 - only a scoped projection needs a clone

        if scope != "crucible-and-trader":
            raise CostUnreadableError(f"undeclared cost scope {scope!r}")
        scoped = copy.copy(self)
        scoped._scope = scope
        scoped._allocated_amounts = None
        return scoped

    def _load(self) -> dict[dt.date, _SeriesDay]:
        if self._days is not None:
            return self._days
        import json  # noqa: PLC0415 - only this path parses the rollup

        if self._s3 is None:
            import boto3  # noqa: PLC0415 - lazy for the reason default_client gives

            self._s3 = boto3.client("s3")
        s3 = cast(_S3Reader, self._s3)
        body = s3.get_object(Bucket=self._bucket, Key=self._key)["Body"].read()
        doc: _ExpensesRollup = json.loads(body)
        as_of = dt.datetime.fromisoformat(doc["as_of"])
        if self._now() - as_of > self._max_age:
            raise CostUnreadableError(
                f"the expense collector's rollup is from {doc['as_of']}, older than "
                f"{self._max_age}; the collector has missed runs, so this is no number"
            )
        aws = next((p for p in doc.get("providers") or [] if p.get("key") == "aws"), None)
        detail = (aws or {}).get("detail") or {}
        series = detail.get("daily_by_system")
        if series is None:
            raise CostUnreadableError(
                "the expense collector's AWS row carries no daily_by_system series"
                + (
                    f": {detail['daily_by_system_error']}"
                    if "daily_by_system_error" in detail
                    else ""
                )
            )
        if series.get("tag_key") != TAG_KEY:
            raise CostUnreadableError(
                f"the collector's series is grouped by {series.get('tag_key')!r}, not {TAG_KEY!r}"
            )
        if not series.get("complete"):
            raise CostUnreadableError(
                "the collector's series is truncated (Cost Explorer returned a second page it "
                "did not fetch); a missing day is not a free day"
            )
        self._allocation = detail.get("cost_allocation")
        self._days = {dt.date.fromisoformat(d["date"]): d for d in series.get("days") or []}
        return self._days

    def _day_usd(self, day: dt.date, *, tagged: bool) -> tuple[float, bool]:
        days = self._load()
        entry = days.get(day)
        if entry is None:
            covers = f"{min(days).isoformat()}..{max(days).isoformat()}" if days else "no days"
            raise CostUnreadableError(
                f"the expense collector's series has no {day.isoformat()}; it covers {covers}"
            )
        if self._scope is not None:
            if tagged:
                raise CostUnreadableError("a component allocation cannot also be tag-filtered")
            if self._allocated_amounts is None:
                from crucible.cost_allocation import CostAllocation  # noqa: PLC0415 - scoped only

                if self._allocation is None:
                    raise CostUnreadableError(
                        "cost_allocation.v1 is absent: trader and shared allocation is unknown"
                    )
                try:
                    allocation = CostAllocation.model_validate(self._allocation)
                    self._allocated_amounts = allocation.amounts(days, scope=self._scope)
                except ValueError as exc:
                    from pydantic import ValidationError  # noqa: PLC0415 - scoped only

                    if isinstance(exc, ValidationError):
                        # Paths and types only: inputs may contain private resource IDs.
                        errors = exc.errors(
                            include_url=False, include_context=False, include_input=False
                        )
                        diagnostic = "; ".join(
                            (
                                ".".join(
                                    str(part)
                                    if isinstance(part, int)
                                    or part
                                    in {
                                        "schema_version",
                                        "inventory_complete",
                                        "inventory_evidence",
                                        "covered_components",
                                        "declared_scopes",
                                        "days",
                                        "date",
                                        "account_usd",
                                        "members",
                                        "id",
                                        "scope",
                                        "component",
                                        "kind",
                                        "usd",
                                        "evidence",
                                    }
                                    else "unknown_field"
                                    for part in error["loc"]
                                )
                                or "cost_allocation"
                            )
                            + ": "
                            + error["type"]
                            + _validator_refusal(error)
                            for error in errors[:5]
                        )
                    else:
                        diagnostic = str(exc)  # contract errors are static, never member inputs
                    raise CostUnreadableError(f"invalid cost allocation: {diagnostic}") from exc
            return self._allocated_amounts[day], bool(entry.get("estimated", False))
        by_system = entry.get("by_system_usd") or {}
        amount = (
            float(by_system.get(TAG_VALUE, 0.0))
            if tagged
            else sum(float(v) for v in by_system.values())
        )
        return amount, bool(entry.get("estimated", False))

    def get_cost_and_usage(self, **request: Unpack[_CostRequest]) -> CostResponse:
        start = dt.date.fromisoformat(request["TimePeriod"]["Start"])
        end = dt.date.fromisoformat(request["TimePeriod"]["End"])
        granularity = request["Granularity"]
        want_filter = {"Tags": {"Key": TAG_KEY, "Values": [TAG_VALUE]}}
        flt = request.get("Filter")
        if flt not in (None, want_filter):
            raise CostUnreadableError(f"the collector's series cannot answer filter {flt!r}")
        tagged = flt is not None
        if end <= start:
            raise CostUnreadableError(f"empty interval {start.isoformat()}..{end.isoformat()}")

        # One period per day (DAILY) or per calendar-month segment (MONTHLY), as Cost Explorer
        # returns.
        segments: list[tuple[dt.date, dt.date]] = []
        cursor = start
        while cursor < end:
            if granularity == "DAILY":
                nxt = cursor + dt.timedelta(days=1)
            elif granularity == "MONTHLY":
                nxt = min(end, (cursor.replace(day=28) + dt.timedelta(days=4)).replace(day=1))
            else:
                raise CostUnreadableError(f"unsupported granularity {granularity!r}")
            segments.append((cursor, nxt))
            cursor = nxt

        periods: list[_ResultByTime] = []
        for seg_start, seg_end in segments:
            total, estimated, day = 0.0, False, seg_start
            while day < seg_end:
                amount, est = self._day_usd(day, tagged=tagged)
                total += amount
                estimated = estimated or est
                day += dt.timedelta(days=1)
            periods.append(
                {
                    "TimePeriod": {"Start": seg_start.isoformat(), "End": seg_end.isoformat()},
                    "Total": {"UnblendedCost": {"Amount": f"{total:.10f}", "Unit": "USD"}},
                    "Estimated": estimated,
                }
            )
        return {"ResultsByTime": periods}

    def list_cost_allocation_tags(self, **request: object) -> dict[str, list[dict[str, str]]]:
        """Activation, established from evidence: any non-zero `system=crucible-v2` amount proves
        `Active`. No such amount proves nothing (an inactive key and an idle estate look the
        same), so that RAISES.
        """
        if request.get("TagKeys") not in (None, [TAG_KEY]):
            raise CostUnreadableError(f"the collector's series answers only {TAG_KEY!r}")
        days = self._load()
        if any(
            float((d.get("by_system_usd") or {}).get(TAG_VALUE, 0.0)) > 0 for d in days.values()
        ):
            return {"CostAllocationTags": [{"TagKey": TAG_KEY, "Status": "Active"}]}
        raise CostUnreadableError(
            f"no spend under {TAG_KEY}={TAG_VALUE} in the collector's series, so whether "
            f"{TAG_KEY!r} is activated as a cost-allocation tag cannot be established from it"
        )


def default_client() -> CollectorSpendClient:
    """The spend source the gate reads: :class:`CollectorSpendClient` over the rollup
    `CRUCIBLE_EXPENSES_URI` names. Lazy, so importing `crucible.gate` needs no AWS SDK or
    credentials.
    """
    uri = os.environ.get(EXPENSES_URI_VAR)
    if not uri:
        raise CostUnreadableError(
            f"{EXPENSES_URI_VAR} is unset, so there is no spend source to read"
        )
    return CollectorSpendClient(uri)


def month_to_date_usd(
    client: SpendClient,
    *,
    today: dt.date,
    tagged: bool,
    cache: CostExplorerCache | None = None,
) -> CostReading:
    """Unblended USD spent so far this calendar month. A calendar month (a §4.12 exception), because
    the ceiling and the bill are monthly.

    ``end`` is exclusive and must be after ``start``, so a reading on the 1st asks for [1st,
    2nd): an empty interval would read as `$0.00`.
    """
    start = today.replace(day=1)
    end = max(today, start + dt.timedelta(days=1))
    amounts = _amounts(
        client, start=start, end=end, granularity="MONTHLY", tagged=tagged, cache=cache
    )
    return CostReading(
        start=start,
        end=end,
        amount_usd=sum(amounts),
        tag_filter=(
            getattr(client, "scope_label", None) or (f"{TAG_KEY}={TAG_VALUE}" if tagged else None)
        ),
    )


def trailing_daily_usd(
    client: SpendClient,
    *,
    today: dt.date,
    days: int,
    tagged: bool,
    cache: CostExplorerCache | None = None,
) -> DailyReading:
    """Unblended USD for each of the ``days`` complete days before ``today``: ``[today - days,
    today)``, which may cross a month boundary. Fewer periods than days is an incomplete answer
    and raises.
    """
    if days < 1:
        raise ValueError("a trailing window of fewer than one day measures nothing")
    start = today - dt.timedelta(days=days)
    amounts = _amounts(
        client, start=start, end=today, granularity="DAILY", tagged=tagged, cache=cache
    )
    if len(amounts) != days:
        raise CostUnreadableError(
            f"Cost Explorer returned {len(amounts)} daily period(s) for "
            f"{start.isoformat()}..{today.isoformat()}, not {days}. A day the API did not "
            "answer for is not a day that cost nothing."
        )
    return DailyReading(
        start=start,
        end=today,
        amounts_usd=tuple(amounts),
        tag_filter=(
            getattr(client, "scope_label", None) or (f"{TAG_KEY}={TAG_VALUE}" if tagged else None)
        ),
    )


def closed_month_usd(
    client: SpendClient,
    *,
    today: dt.date,
    tagged: bool,
    cache: CostExplorerCache | None = None,
) -> ClosedMonthReading:
    """The PRIOR calendar month's closed total, derived from ``today``. The caller decides when to
    ask (the first few days of a month). Reads the `Estimated` flag rather than assuming the
    number is final.
    """
    end = today.replace(day=1)
    start = (end - dt.timedelta(days=1)).replace(day=1)
    amount, estimated = _single_period(client, start=start, end=end, tagged=tagged, cache=cache)
    return ClosedMonthReading(
        start=start,
        end=end,
        amount_usd=amount,
        estimated=estimated,
        tag_filter=(
            getattr(client, "scope_label", None) or (f"{TAG_KEY}={TAG_VALUE}" if tagged else None)
        ),
    )


def _single_period(
    client: SpendClient,
    *,
    start: dt.date,
    end: dt.date,
    tagged: bool,
    cache: CostExplorerCache | None = None,
) -> tuple[float, bool]:
    """One MONTHLY period's amount and its `Estimated` flag, which `_amounts` discards."""
    response = _get_cost_and_usage(
        client, start=start, end=end, granularity="MONTHLY", tagged=tagged, cache=cache
    )
    periods = response.get("ResultsByTime") or []
    if len(periods) != 1:
        raise CostUnreadableError(
            f"Cost Explorer returned {len(periods)} period(s) for "
            f"{start.isoformat()}..{end.isoformat()}, not 1. A closed-month reading needs "
            "exactly one MONTHLY period."
        )
    period = periods[0]
    amount = ((period.get("Total") or {}).get("UnblendedCost") or {}).get("Amount")
    if amount is None:
        raise CostUnreadableError(
            f"Cost Explorer returned a period with no `UnblendedCost` amount for "
            f"{start.isoformat()}..{end.isoformat()}. A missing amount is not zero."
        )
    try:
        amount_usd = float(amount)
    except (TypeError, ValueError) as exc:
        raise CostUnreadableError(
            f"Cost Explorer returned {amount!r} as an amount, which is not a number: "
            f"{type(exc).__name__}"
        ) from exc
    return amount_usd, bool(period.get("Estimated", False))


def _get_cost_and_usage(
    client: SpendClient,
    *,
    start: dt.date,
    end: dt.date,
    granularity: str,
    tagged: bool,
    cache: CostExplorerCache | None,
) -> CostResponse:
    """The cached, budgeted `ce:GetCostAndUsage` call shared by every reader, so the tag filter and
    the cache key have one home. See `CostExplorerCache`.
    """
    cache = cache or default_cache()
    request: _CostRequest = {
        "TimePeriod": {"Start": start.isoformat(), "End": end.isoformat()},
        "Granularity": granularity,
        "Metrics": ["UnblendedCost"],
    }
    if tagged:
        request["Filter"] = {"Tags": {"Key": TAG_KEY, "Values": [TAG_VALUE]}}
    key = (
        "get_cost_and_usage",
        getattr(client, "cache_namespace", "legacy"),
        start.isoformat(),
        end.isoformat(),
        granularity,
        tagged,
    )

    def fetch() -> CostResponse:
        try:
            return client.get_cost_and_usage(**request)
        except Exception as exc:
            # Broad on purpose and not a swallow: a denial, a missing region, missing credentials
            # and an absent `boto3` all mean there is no number. The named exception carries the
            # original class.
            raise CostUnreadableError(
                f"Cost Explorer could not be read for "
                f"{start.isoformat()}..{end.isoformat()}: {type(exc).__name__}: {exc}. "
                "That is a statement about our access, not about what was spent."
            ) from exc

    return cache.get_or_fetch(key, closed=cache.is_window_closed(end), fetch=fetch)


def _amounts(
    client: SpendClient,
    *,
    start: dt.date,
    end: dt.date,
    granularity: str,
    tagged: bool,
    cache: CostExplorerCache | None = None,
) -> list[float]:
    """The `UnblendedCost` amount of every period Cost Explorer returns."""
    response = _get_cost_and_usage(
        client, start=start, end=end, granularity=granularity, tagged=tagged, cache=cache
    )
    periods = response.get("ResultsByTime") or []
    if not periods:
        raise CostUnreadableError(
            f"Cost Explorer returned no period for {start.isoformat()}..{end.isoformat()}. "
            "An empty response is not a spend of zero."
        )
    amounts: list[float] = []
    for period in periods:
        amount = ((period.get("Total") or {}).get("UnblendedCost") or {}).get("Amount")
        if amount is None:
            raise CostUnreadableError(
                f"Cost Explorer returned a period with no `UnblendedCost` amount for "
                f"{start.isoformat()}..{end.isoformat()}. A missing amount is not zero."
            )
        try:
            amounts.append(float(amount))
        except (TypeError, ValueError) as exc:
            raise CostUnreadableError(
                f"Cost Explorer returned {amount!r} as an amount, which is not a "
                f"number: {type(exc).__name__}"
            ) from exc
    return amounts
