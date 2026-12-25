"""How many human-originated mutating calls touched v2 over a window (plan §2 row 1, §11 risk 8).

**Reads the CloudTrail S3 archive, never `lookup-events`.** The lookup API silently truncates
to about two days, so a multi-week gate built on it reads zero because it could not see the
week. `tests/test_autonomy.py` asserts this module never imports or calls it.

**Unknown principals count as HUMAN.** The machine allowlist is :func:`machine_principals`;
everything else that mutates counts, so a new role cannot make the gate read clean.

**The allowlist is DERIVED from the stack's own `AWS::IAM::Role` resources**
(`alpha-engine-config-I10307`). A hand-kept list went stale as the stack grew and scored nine
machine roles as human. Deriving it also means it widens only by a reviewed template change,
never by setting a variable. It uses `cloudformation:ListStackResources` because one call
returns every role; IAM tags would need a second permission and a call per role.

**No archive is UNMEASURABLE, never zero** (principle 7).

**The region partition is discovered, never configured.** A pinned region would stop counting
the day the trail delivered a second one, in the direction that reads clean. See
:func:`date_partitions`.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import re
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from crucible.models import CloudTrailRecord

__all__ = [
    "machine_principals",
    "ArchiveMissingError",
    "ArchiveRead",
    "CACHE_CLOSED_AFTER_DAYS",
    "DayCache",
    "S3DayCache",
    "OperatorAction",
    "OperatorActionCount",
    "PointerAttribution",
    "StackApply",
    "StackApplyAttribution",
    "PointerWrite",
    "StackUnmeasurableError",
    "attribute_pointer_writes",
    "attribute_stack_applies",
    "configured_day_cache",
    "count_operator_actions",
    "date_partitions",
    "iter_archive_records",
    "literal_needle",
    "trailing_calendar_month",
]

#: How many archive objects are fetched at once within one calendar day. The work is S3 latency,
#: so concurrency pays; past that the floor is `json.loads`, which holds the GIL and which only
#: the ``needle`` pre-filter reduces. Measured 2026-09-23: about 1,750 objects and 465k records a
#: day, 28.5 s for one day. Bounded, so a large day does not open a socket per object.
_ARCHIVE_WORKERS = 32

#: A date partition's first level. CloudTrail's key layout is
#: ``AWSLogs/{account}/CloudTrail/{region}/{YYYY}/{MM}/{DD}/``, so a prefix already names a region
#: exactly when its immediate children are years.
_YEAR = re.compile(r"^\d{4}$")


def _cfn_client() -> Any:
    """A CloudFormation client for the stack-resource read. Lazy, so importing this module needs no
    AWS SDK, and substitutable in tests.
    """
    import boto3  # noqa: PLC0415 - lazy on purpose

    return boto3.client("cloudformation")


class StackUnmeasurableError(RuntimeError):
    """The stack could not be described, or names no role.

    Raised rather than returning an empty allowlist, which would score every machine action as a
    human touch. The caller (`crucible.gate._clause_zero_human_mutating_calls`) renders it
    UNMEASURABLE, as it does :class:`ArchiveMissingError`.
    """


def machine_principals(cfn: Any | None = None, *, stack: str | None = None) -> tuple[str, ...]:
    """The machine allowlist, derived from the stack's own `AWS::IAM::Role` resources (see the
    module docstring).

    ``cfn`` defaults to a lazy boto3 client and ``stack`` to
    `crucible.config.settings().stack_name`. Returns role NAMES, not ARNs, because the account id
    is environment.
    """
    from crucible.config import settings  # noqa: PLC0415 - avoid an import cycle at module load
    from crucible.tags import StackNotAppliedError, _stack_resources  # noqa: PLC0415

    stack_name = stack or settings().stack_name
    client = cfn if cfn is not None else _cfn_client()
    try:
        resources = _stack_resources(client, stack_name)
    except StackNotAppliedError as exc:
        raise StackUnmeasurableError(str(exc)) from exc
    names = sorted(
        {
            physical
            for r in resources
            if r["ResourceType"] == "AWS::IAM::Role" and (physical := r.get("PhysicalResourceId"))
        }
    )
    if not names:
        raise StackUnmeasurableError(
            f"stack {stack_name!r} lists no AWS::IAM::Role resource. An empty derived "
            "allowlist would score every machine action as a human touch, exactly as an "
            "unreadable stack does — this must never be reported as zero principals."
        )
    return tuple(names)


class ArchiveMissingError(RuntimeError):
    """The CloudTrail archive this gate reads does not exist, or does not cover the window.

    Raised rather than returning zero: a deleted trail and a perfectly autonomous month both
    leave no objects, and must not be the same answer.
    """


@dataclass(frozen=True)
class OperatorAction:
    """One human-originated mutating call against a v2 resource."""

    event_time: str
    event_name: str
    event_source: str
    principal: str
    principal_type: str
    request_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_time": self.event_time,
            "event_name": self.event_name,
            "event_source": self.event_source,
            "principal": self.principal,
            "principal_type": self.principal_type,
            "request_id": self.request_id,
        }


@dataclass(frozen=True)
class ArchiveRead:
    """What one pass over the archive read, and what it FAILED to read.

    ``objects_by_day`` carries a key for every calendar day asked for, zero where the trail
    delivered nothing, so a caller can tell a quiet window from an uncovered one.
    """

    records: list[dict[str, Any]]
    objects_by_day: dict[dt.date, int]
    records_scanned: int
    #: Objects a ``needle`` ruled out before decode. Counted in ``objects_by_day``; their records
    #: are not in ``records_scanned``.
    objects_prefiltered: int = 0
    #: Covered days whose kept records came from the per-day cache. Their objects are still
    #: counted in ``objects_by_day``, because the listing that proves coverage is never cached;
    #: their scanned and prefiltered counts are those recorded when the day was first read.
    days_from_cache: int = 0
    #: One line per cache read or write that failed. Never fatal: the day is scanned instead.
    cache_failures: tuple[str, ...] = ()

    @property
    def objects_read(self) -> int:
        return sum(self.objects_by_day.values())

    @property
    def uncovered_days(self) -> tuple[dt.date, ...]:
        """Every day the archive delivered no object for, in order."""
        return tuple(day for day in sorted(self.objects_by_day) if not self.objects_by_day[day])


@dataclass(frozen=True)
class OperatorActionCount:
    """The window, what was read to cover it, and what was found."""

    start: dt.date
    end: dt.date
    objects_read: int
    records_scanned: int
    actions: tuple[OperatorAction, ...]

    @property
    def count(self) -> int:
        return len(self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "objects_read": self.objects_read,
            "records_scanned": self.records_scanned,
            "count": self.count,
            "actions": [a.to_dict() for a in self.actions],
        }


def _principal(record: CloudTrailRecord) -> tuple[str, str]:
    """The acting principal's NAME and CloudTrail identity type.

    For an assumed role the name is `sessionIssuer.userName` (the role), because the session name
    is the caller's and would make every automation run look like a different principal.
    """
    identity = record.userIdentity
    issuer = identity.sessionContext.sessionIssuer if identity.sessionContext else None
    name = (issuer.userName if issuer else None) or identity.userName or identity.arn or "unknown"
    return str(name), str(identity.type)


def _touches(record: dict[str, Any], marker: str) -> bool:
    """Whether the record names a v2 resource anywhere in its body.

    A substring scan, because CloudTrail populates `resources` for some services only.
    Over-counting is the safe direction for a gate that asserts ZERO.
    """
    return marker in json.dumps(record, separators=(",", ":"))


def date_partitions(client: Any, *, bucket: str, prefix: str) -> tuple[str, ...]:
    """The prefixes a day's objects hang from, one per delivered region.

    CloudTrail's layout is `.../CloudTrail/{region}/{YYYY}/{MM}/{DD}/`, and the configured
    archive URI stops above the region, so that level is discovered by one delimited listing. A
    gate that asserts ZERO must never be narrowed by configuration. A prefix whose children are
    years already names a region and is used as given.

    An empty level yields the prefix itself, so the caller's "no objects" branch is the one place
    that raises :class:`ArchiveMissingError`.
    """
    base = prefix.rstrip("/")
    children: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{base}/", Delimiter="/"):
        for entry in page.get("CommonPrefixes") or []:
            children.append(entry["Prefix"].rstrip("/").rsplit("/", 1)[-1])
    partitions = tuple(f"{base}/{child}" for child in sorted(children) if not _YEAR.match(child))
    return partitions or (base,)


def literal_needle(value: str) -> bytes | None:
    r"""``value`` as a byte needle for :func:`iter_archive_records`, or `None` when its raw-JSON
    spelling cannot be proven to contain it literally.

    :func:`_needle_rules_out` already falls through on ``\u`` and ``\/``, so only a character
    JSON MUST escape could hide a match. A value with one of those, or anything outside printable
    ASCII, gets no needle: an unfiltered read is slower, never wrong.
    """
    if not value or not value.isascii() or not value.isprintable():
        return None
    if '"' in value or "\\" in value:
        return None
    return value.encode("ascii")


def _needle_rules_out(raw: bytes, needle: bytes) -> bool:
    r"""Whether NO record in the decompressed object ``raw`` can carry a JSON string whose decoded
    value contains ``needle``.

    A strict necessary condition, because a false skip is a zero-asserting gate that reads clean.
    An object is ruled out only when the needle is absent AND no escape that could spell one of
    its characters is present: ``\u``, or ``\/`` for a needle holding ``/``.
    """
    if needle in raw:
        return False
    if b"\\u" in raw:
        return False
    return not (b"/" in needle and b"\\/" in raw)


def _fetch_records(
    client: Any, *, bucket: str, key: str, needle: bytes | None = None
) -> list[dict[str, Any]] | None:
    """One archive object's records: the unit of work a worker thread does.

    With ``needle``, an object :func:`_needle_rules_out` excludes returns `None` before the
    costly `json.loads`. It is still gunzipped and UTF-8 decoded first, so a truncated object
    raises rather than being skipped.
    """
    body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    raw = gzip.decompress(body)
    text = raw.decode("utf-8")
    if needle is not None and _needle_rules_out(raw, needle):
        return None
    payload = json.loads(text)
    return list(payload.get("Records") or [])


# ── A per-calendar-day result cache (alpha-engine-config-I11792) ────────────
# A CLOSED day's kept records depend only on the day's object set, the keep predicate and the
# needle. Without a cache every month-to-date render re-downloaded every closed day, about 95 MB
# each, as billed S3 egress.

#: A day is cacheable once ``day <= today - CACHE_CLOSED_AFTER_DAYS`` (UTC). CloudTrail files an
#: object under the UTC date it was DELIVERED, so no new object should land once a day has ended;
#: the extra day is slack. Every read also re-lists the day and uses an entry only when the key set
#: matches, so a late object invalidates the entry instead of being missed.
CACHE_CLOSED_AFTER_DAYS = 2

#: Bump whenever the cached document's shape or meaning changes; a reader ignores every other value.
_CACHE_SCHEMA = 1


class DayCache(Protocol):
    """Where per-day results live. ``get`` returns `None` for a miss."""

    def get(self, scope: str, day: dt.date) -> dict[str, Any] | None: ...

    def put(self, scope: str, day: dt.date, document: dict[str, Any]) -> None: ...


#: The first two bytes of every gzip member (RFC 1952). No JSON document can begin with them, so
#: :meth:`S3DayCache.get` can read both gzipped documents and older plain ones.
_GZIP_MAGIC = b"\x1f\x8b"


def _scope_digest(scope: str) -> str:
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class S3DayCache:
    """A :class:`DayCache` over ``s3://{bucket}/{prefix}``.

    One object per (scope, day):
    ``{prefix}/v{schema}/{sha256(scope)[:24]}/{YYYY}/{MM}/{DD}.json``. The scope is hashed so it
    never shapes a path, and stored verbatim so a reader can refuse a collision.
    """

    client: Any
    bucket: str
    prefix: str

    def key(self, scope: str, day: dt.date) -> str:
        base = self.prefix.strip("/")
        tail = f"v{_CACHE_SCHEMA}/{_scope_digest(scope)}/{day:%Y/%m/%d}.json"
        return f"{base}/{tail}" if base else tail

    def get(self, scope: str, day: dt.date) -> dict[str, Any] | None:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=self.key(scope, day))["Body"]
        except Exception as exc:  # noqa: BLE001 - a miss and a denial both mean "scan"
            if _is_missing_key(exc):
                return None
            raise
        raw = body.read()
        if raw[:2] == _GZIP_MAGIC:
            raw = gzip.decompress(raw)
        document = json.loads(raw.decode("utf-8"))
        return document if isinstance(document, dict) else None

    def put(self, scope: str, day: dt.date, document: dict[str, Any]) -> None:
        # Gzipped because each stored byte is billed egress on every render, and it shrinks about
        # twelvefold. `mtime=0` keeps the body a pure function of the document. The key keeps its
        # `.json` name so plain documents already stored stay readable.
        payload = json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self.client.put_object(
            Bucket=self.bucket,
            Key=self.key(scope, day),
            Body=gzip.compress(payload, mtime=0),
            ContentType="application/gzip",
        )


def _is_missing_key(exc: Exception) -> bool:
    """Whether ``exc`` is S3 saying the key does not exist (a cache MISS)."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str((response.get("Error") or {}).get("Code") or "")
        return code in {"NoSuchKey", "404", "NotFound"}
    return isinstance(exc, KeyError | FileNotFoundError)


def configured_day_cache(client: Any) -> S3DayCache | None:
    """The day cache ``CRUCIBLE_CLOUDTRAIL_DAY_CACHE`` names, or `None` for no cache.

    Set per workflow, never by default: each scheduled identity caches only under its OWN prefix.
    A cache one identity writes and another grades from would let the writer shape the answer.
    """
    from crucible.config import settings  # noqa: PLC0415 - avoid an import cycle at module load

    location = settings().cloudtrail_day_cache
    if not location:
        return None
    if not location.startswith("s3://"):
        raise ValueError(f"CRUCIBLE_CLOUDTRAIL_DAY_CACHE must be an s3:// URI, got {location!r}")
    bucket, _, prefix = location.removeprefix("s3://").strip("/").partition("/")
    return S3DayCache(client, bucket, prefix)


def _keys_digest(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def _cached_day(
    document: dict[str, Any] | None, *, scope: str, day: dt.date, keys: list[str]
) -> tuple[list[dict[str, Any]], int, int] | None:
    """A cached day's (records, scanned, prefiltered), or `None` to rescan.

    Every field is checked against what THIS read just listed; a document computed over a
    different object set is a miss.
    """
    if not isinstance(document, dict):
        return None
    if (
        document.get("schema") != _CACHE_SCHEMA
        or document.get("scope") != scope
        or document.get("day") != day.isoformat()
        or document.get("objects") != len(keys)
        or document.get("keys_sha256") != _keys_digest(keys)
    ):
        return None
    records = document.get("records")
    scanned = document.get("records_scanned")
    prefiltered = document.get("objects_prefiltered")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        return None
    if not isinstance(scanned, int) or not isinstance(prefiltered, int):
        return None
    return records, scanned, prefiltered


def _cacheable(day: dt.date, today: dt.date) -> bool:
    return day <= today - dt.timedelta(days=CACHE_CLOSED_AFTER_DAYS)


def _utc_today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def _note_cache_failure(failures: list[str], what: str, day: dt.date, exc: Exception) -> None:
    line = f"day cache {what} for {day.isoformat()} failed ({type(exc).__name__}: {exc})"
    failures.append(line)
    print(f"crucible.autonomy: {line}; the day was scanned instead", file=sys.stderr)


def iter_archive_records(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    start: dt.date,
    end: dt.date,
    keep: Callable[[dict[str, Any]], bool] | None = None,
    needle: bytes | None = None,
    cache: DayCache | None = None,
    cache_scope: str | None = None,
    today: dt.date | None = None,
) -> ArchiveRead:
    """Every CloudTrail record delivered for the calendar days in the window.

    The region partitions are resolved once (:func:`date_partitions`), then each day is listed
    under its own prefix and its objects fetched concurrently. Calendar days, not trading days (a
    §4.12 exception): a gate that skipped weekends would skip the hours when a Saturday run is
    repaired by hand.

    **Coverage is reported PER DAY.** :attr:`ArchiveRead.objects_by_day` has a key for every day
    in the window, including the empty ones, and the caller decides what a hole means.

    **``keep`` filters as each object is decoded**, so peak memory is the size of the answer; a
    fortnight is about 6.5M records. ``records_scanned`` still counts everything decoded.

    **``needle`` skips whole objects before `json.loads`.** It is an ASCII byte string (build it
    with :func:`literal_needle`) that every record ``keep`` accepts is PROVEN to carry literally
    in its raw JSON. The proof is the caller's: a needle ``keep`` does not imply makes a
    zero-asserting read blind. A skipped object counts in ``objects_by_day`` and
    :attr:`ArchiveRead.objects_prefiltered`, not in ``records_scanned``.

    **``cache`` + ``cache_scope`` reuse a CLOSED day's kept records.** ``cache_scope`` names
    exactly what ``keep`` and ``needle`` select: two predicates never share a scope, and a
    predicate whose meaning changes must change its scope. ``keep`` is required with a cache.
    Three properties hold:

    * the day is ALWAYS listed, so a cached day can never cover for an uncovered one;
    * a cached day is used only when its stored key set matches the listing (count and digest);
    * only a day ``<= today - CACHE_CLOSED_AFTER_DAYS`` (UTC) is read from or written to the
      cache.

    A failed cache read or write falls back to the scan and is reported in
    :attr:`ArchiveRead.cache_failures`.
    """
    use_cache = cache is not None and bool(cache_scope) and keep is not None
    if cache is not None and not use_cache:
        raise ValueError(
            "a day cache needs both a cache_scope naming the keep predicate and the "
            "keep predicate itself; caching an unfiltered read would store the archive"
        )
    reference_day = today if today is not None else _utc_today()
    kept: list[dict[str, Any]] = []
    prefiltered = 0
    scanned = 0
    days_from_cache = 0
    cache_failures: list[str] = []
    objects_by_day: dict[dt.date, int] = {}
    paginator = client.get_paginator("list_objects_v2")
    partitions = date_partitions(client, bucket=bucket, prefix=prefix)
    day = start
    while day <= end:
        keys: list[str] = []
        for partition in partitions:
            day_prefix = f"{partition}/{day:%Y/%m/%d}/"
            for page in paginator.paginate(Bucket=bucket, Prefix=day_prefix):
                keys.extend(entry["Key"] for entry in page.get("Contents") or [])
        objects_by_day[day] = len(keys)
        cacheable = use_cache and bool(keys) and _cacheable(day, reference_day)
        if cacheable:
            assert cache is not None and cache_scope is not None  # narrowed by use_cache
            try:
                hit = _cached_day(
                    cache.get(cache_scope, day), scope=cache_scope, day=day, keys=keys
                )
            except Exception as exc:  # noqa: BLE001 - reported, and the day is scanned
                _note_cache_failure(cache_failures, "read", day, exc)
                hit = None
            if hit is not None:
                records_hit, scanned_hit, prefiltered_hit = hit
                kept.extend(records_hit)
                scanned += scanned_hit
                prefiltered += prefiltered_hit
                days_from_cache += 1
                day += dt.timedelta(days=1)
                continue
        if keys:
            day_kept: list[dict[str, Any]] = []
            day_scanned = 0
            day_prefiltered = 0
            workers = min(_ARCHIVE_WORKERS, len(keys))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_fetch_records, client, bucket=bucket, key=key, needle=needle)
                    for key in keys
                ]
                for future in futures:
                    records = future.result()
                    if records is None:
                        day_prefiltered += 1
                        continue
                    day_scanned += len(records)
                    day_kept.extend(r for r in records if keep is None or keep(r))
            kept.extend(day_kept)
            scanned += day_scanned
            prefiltered += day_prefiltered
            if cacheable:
                assert cache is not None and cache_scope is not None
                try:
                    cache.put(
                        cache_scope,
                        day,
                        {
                            "schema": _CACHE_SCHEMA,
                            "scope": cache_scope,
                            "day": day.isoformat(),
                            "objects": len(keys),
                            "keys_sha256": _keys_digest(keys),
                            "records_scanned": day_scanned,
                            "objects_prefiltered": day_prefiltered,
                            "records": day_kept,
                        },
                    )
                except Exception as exc:  # noqa: BLE001 - reported; the answer is unaffected
                    _note_cache_failure(cache_failures, "write", day, exc)
        day += dt.timedelta(days=1)
    return ArchiveRead(
        records=kept,
        objects_by_day=objects_by_day,
        records_scanned=scanned,
        objects_prefiltered=prefiltered,
        days_from_cache=days_from_cache,
        cache_failures=tuple(cache_failures),
    )


def trailing_calendar_month(render_day: dt.date) -> tuple[dt.date, dt.date]:
    """``[first day of render_day's month, render_day]``, inclusive: month-to-date.

    A CALENDAR window (a §4.12 exception), because the archive delivers on wall-clock time. For a
    closed month pass its last day as ``render_day``.
    """
    return render_day.replace(day=1), render_day


def count_operator_actions(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    start: dt.date,
    end: dt.date,
    marker: str = "crucible-v2",
    cfn: Any | None = None,
    reserved: frozenset[str] = frozenset(),
    cache: DayCache | None = None,
    today: dt.date | None = None,
) -> OperatorActionCount:
    """Count human-originated mutating calls against v2 over the window.

    ``client`` is an S3 client; there is deliberately no CloudTrail client (see the module
    docstring). ``cfn`` is an optional CloudFormation client for :func:`machine_principals`.

    ``reserved`` holds CloudTrail `eventName`s that are excluded although human and mutating (§11
    row 9). It is config (`crucible.config.Settings.autonomy_reserved_events`), applied on the
    event's own name after the machine allowlist, and empty by default.

    **Coverage is asserted PER CALENDAR DAY.** Any uncovered day raises
    :class:`ArchiveMissingError` naming it, because a count over part of a window reads exactly
    like a count over all of it.

    **``cache`` stores the RAW candidates, never the count.** The machine allowlist and
    ``reserved`` change with config, so they are applied fresh on every read.
    """
    if not bucket:
        raise ArchiveMissingError(
            "no CloudTrail archive bucket is configured. The autonomy gate counts "
            "human mutating calls from the delivered archive over the full window; "
            "without a trail there is nothing to read, and reporting 0 would make "
            "'no trail' and 'no human touched it' the same answer."
        )

    def _is_candidate(record: dict[str, Any]) -> bool:
        # An ABSENT `readOnly` counts as mutating: CloudTrail omits the field for some services.
        return record.get("readOnly") is not True and _touches(record, marker)

    read = iter_archive_records(
        client,
        bucket=bucket,
        prefix=prefix,
        start=start,
        end=end,
        keep=_is_candidate,
        cache=cache,
        # Names `_is_candidate` exactly. Bump the version whenever `_is_candidate` or `_touches`
        # changes.
        cache_scope=f"operator-candidates/v1/marker={marker}",
        today=today,
    )
    uncovered = read.uncovered_days
    if uncovered:
        shown = ", ".join(day.isoformat() for day in uncovered[:8])
        more = "" if len(uncovered) <= 8 else f" (and {len(uncovered) - 8} more)"
        raise ArchiveMissingError(
            f"the CloudTrail archive s3://{bucket}/{prefix} delivered no objects for "
            f"{len(uncovered)} of the {len(read.objects_by_day)} calendar days in "
            f"{start.isoformat()}..{end.isoformat()}: {shown}{more}. A trail always "
            "delivers — even a silent account gets periodic objects — so an uncovered "
            "day means the trail does not cover it. Counting over the covered days "
            "would report a fraction of the window as if it were the whole. "
            "UNMEASURABLE, not zero."
        )
    # Derived ONCE per call, after the coverage checks, so a bad bucket or an uncovered window
    # raises with no CloudFormation call in between.
    principals = machine_principals(cfn)
    actions: list[OperatorAction] = []
    for raw_record in read.records:
        # Validated only here, on the few kept records: validating every scanned record would be too
        # slow (`CloudTrailRecord`'s docstring has the measured cost).
        record = CloudTrailRecord.model_validate(raw_record)
        name, kind = _principal(record)
        if name in principals:
            continue
        if record.eventName in reserved:
            continue
        actions.append(
            OperatorAction(
                event_time=record.eventTime,
                event_name=record.eventName,
                event_source=record.eventSource,
                principal=name,
                principal_type=kind,
                request_id=record.requestID,
            )
        )
    return OperatorActionCount(
        start=start,
        end=end,
        objects_read=read.objects_read,
        records_scanned=read.records_scanned,
        actions=tuple(sorted(actions, key=lambda a: a.event_time)),
    )


# ── Which pointer flips were HUMAN (alpha-engine-config-I10608) ─────────────
# The autonomy window restarts on a human-originated change only: a release-pointer flip written
# by a stack machine principal IS the autonomy the phase certifies. The pointer document names no
# writer, so the writer is read from the CloudTrail archive.

#: The S3 calls that can move `releases/current`. `crucible.release` issues `PutObject`; the others
#: are here because an attribution set narrower than the API would let a flip go unseen.
_POINTER_WRITE_EVENTS = frozenset({"PutObject", "CopyObject", "CompleteMultipartUpload"})

#: How far apart the pointer's `LastModified` and the CloudTrail `eventTime` may sit and still be
#: the same write. The real distance is seconds. Only decides whether the flip we see is the flip we
#: attributed; one with no matching record is treated as human by the caller.
POINTER_ATTRIBUTION_TOLERANCE = dt.timedelta(minutes=5)


@dataclass(frozen=True)
class PointerWrite:
    """One archived write of the release pointer, and who issued it."""

    at: dt.datetime
    event_name: str
    principal: str
    principal_type: str
    machine: bool


@dataclass(frozen=True)
class PointerAttribution:
    """What the archive could say about who has moved the pointer.

    ``unattributable`` is a REASON string when the archive could not settle it, else `None`. The
    caller (`crucible.gate._last_system_change`) treats any reason as "human", which restarts the
    window: the safe direction for a clause asserting zero.
    """

    writes: tuple[PointerWrite, ...]
    latest_human: dt.datetime | None
    unattributable: str | None
    objects_read: int
    records_scanned: int


def attribute_pointer_writes(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    object_bucket: str,
    object_key: str,
    since: dt.datetime,
    until: dt.datetime,
    cfn: Any | None = None,
    cache: DayCache | None = None,
    today: dt.date | None = None,
) -> PointerAttribution:
    """Who wrote ``object_key`` in ``(since, until]``, from the archive.

    ``bucket``/``prefix`` locate the archive; ``object_bucket``/``object_key`` are the store's
    bucket and the pointer's FULL key, matched against the record's `requestParameters` rather
    than by substring.

    ``since`` is the stack's last apply, which already starts the window. The scan walks BACKWARD
    from ``until`` and stops at the first day with a human write, because nothing older can
    change the answer.

    A day the trail delivered nothing for is `unattributable`, not "no writes that day": a trail
    always delivers, so an empty day is uncovered.
    """
    if not bucket:
        raise ArchiveMissingError(
            "no CloudTrail archive bucket is configured, so no release-pointer write "
            "can be attributed to a principal."
        )

    def _is_pointer_write(record: dict[str, Any]) -> bool:
        if record.get("eventName") not in _POINTER_WRITE_EVENTS:
            return False
        params = record.get("requestParameters")
        if not isinstance(params, dict):
            return False
        if params.get("bucketName") != object_bucket:
            return False
        return str(params.get("key") or "").lstrip("/") == object_key

    # ``_is_pointer_write`` accepts a record only when its key's decoded text ends with
    # ``object_key``. A letter-bearing path can only be a JSON string, so :func:`literal_needle`
    # proves the raw bytes carry it. `None` (unfiltered) when that proof does not cover the key.
    needle = literal_needle(object_key)
    # Names `_is_pointer_write` and the needle exactly. The machine allowlist is applied below on
    # every read, never cached.
    scope = (
        f"pointer-writes/v1/events={','.join(sorted(_POINTER_WRITE_EVENTS))}"
        f"/bucket={object_bucket}/key={object_key}/needle={needle!r}"
    )
    principals: tuple[str, ...] | None = None
    writes: list[PointerWrite] = []
    objects_read = 0
    records_scanned = 0
    day = until.date()
    floor_day = since.date()
    while day >= floor_day:
        read = iter_archive_records(
            client,
            bucket=bucket,
            prefix=prefix,
            start=day,
            end=day,
            keep=_is_pointer_write,
            needle=needle,
            cache=cache,
            cache_scope=scope,
            today=today,
        )
        objects_read += read.objects_read
        records_scanned += read.records_scanned
        if read.uncovered_days:
            return PointerAttribution(
                writes=tuple(sorted(writes, key=lambda w: w.at)),
                latest_human=None,
                unattributable=(
                    f"the CloudTrail archive s3://{bucket}/{prefix} delivered no objects "
                    f"for {day.isoformat()}, so who moved the pointer that day cannot be "
                    "read. A trail always delivers, so an uncovered day is a gap, not "
                    "silence"
                ),
                objects_read=objects_read,
                records_scanned=records_scanned,
            )
        found_human = False
        for raw_record in read.records:
            record = CloudTrailRecord.model_validate(raw_record)
            instant = _pointer_event_instant(record.eventTime)
            if instant is None:
                return PointerAttribution(
                    writes=tuple(sorted(writes, key=lambda w: w.at)),
                    latest_human=None,
                    unattributable=(
                        f"a pointer write carried an eventTime that will not parse "
                        f"({record.eventTime!r}), so it cannot be placed relative to the "
                        "window's floor"
                    ),
                    objects_read=objects_read,
                    records_scanned=records_scanned,
                )
            if principals is None:
                # Derived lazily and ONCE: a span with no pointer write needs no CloudFormation
                # call.
                principals = machine_principals(cfn)
            name, kind = _principal(record)
            write = PointerWrite(
                at=instant,
                event_name=record.eventName,
                principal=name,
                principal_type=kind,
                machine=name in principals,
            )
            writes.append(write)
            if not write.machine and write.at > since:
                found_human = True
        if found_human:
            break
        day -= dt.timedelta(days=1)
    ordered = tuple(sorted(writes, key=lambda w: w.at))
    humans = [w.at for w in ordered if not w.machine and w.at > since]
    if humans:
        return PointerAttribution(ordered, max(humans), None, objects_read, records_scanned)
    if not any(abs(w.at - until) <= POINTER_ATTRIBUTION_TOLERANCE for w in ordered):
        return PointerAttribution(
            writes=ordered,
            latest_human=None,
            unattributable=(
                f"the pointer's own flip instant {until.isoformat()} matches no archived "
                f"{'/'.join(sorted(_POINTER_WRITE_EVENTS))} on s3://{object_bucket}/"
                f"{object_key} within {POINTER_ATTRIBUTION_TOLERANCE}, so the writer of "
                f"the flip that is actually there is unknown ({len(ordered)} pointer "
                "write(s) were archived over the scanned days)"
            ),
            objects_read=objects_read,
            records_scanned=records_scanned,
        )
    return PointerAttribution(ordered, None, None, objects_read, records_scanned)


def _pointer_event_instant(event_time: str) -> dt.datetime | None:
    """A CloudTrail `eventTime` as a UTC instant, or `None` if it will not parse. Mirrors
    `crucible.gate._event_instant`, which cannot be imported: that module imports this one.
    """
    try:
        parsed = dt.datetime.fromisoformat(event_time.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(dt.UTC)


# ── Which stack applies were HUMAN (alpha-engine-config-I10609) ─────────────
# The stack apply runs on merge under a machine role. `DescribeStacks` reports WHEN the stack last
# changed and never WHO changed it, so the answer comes from the archive, as it does for the release
# pointer. The apply role is declared in the stack's own template, so :func:`machine_principals`
# already covers it.

#: The CloudFormation calls that can change a stack. Broad for the same reason as
#: `_POINTER_WRITE_EVENTS`. `CreateChangeSet` changes nothing by itself, but
#: `count_operator_actions` counts it as a human action and the two readings must agree.
_STACK_APPLY_EVENTS = frozenset(
    {"CreateStack", "UpdateStack", "ExecuteChangeSet", "CreateChangeSet", "DeleteStack"}
)

#: The service the calls above are recorded under.
_CLOUDFORMATION_SOURCE = "cloudformation.amazonaws.com"

#: How far apart the stack's change instant and the CloudTrail `eventTime` that caused it may sit.
#: Wider than `POINTER_ATTRIBUTION_TOLERANCE` because `crucible.gate._stack_last_updated` reports
#: the newest RESOURCE settle time, which trails `ExecuteChangeSet` by the length of the apply (2-4
#: minutes here; over ten is treated as stuck).
STACK_APPLY_ATTRIBUTION_TOLERANCE = dt.timedelta(minutes=15)

#: How many calendar days back the apply attribution walks before answering UNATTRIBUTABLE, which
#: the caller reads as HUMAN. Needed because this walk's floor is the stack's CREATION, so it would
#: otherwise read months of archive inside the board job's timeout.
_STACK_ATTRIBUTION_MAX_DAYS = 45


@dataclass(frozen=True)
class StackApply:
    """One archived call that changed the graded stack, and who issued it."""

    at: dt.datetime
    event_name: str
    principal: str
    principal_type: str
    machine: bool


@dataclass(frozen=True)
class StackApplyAttribution:
    """What the archive could say about who has applied the stack. ``unattributable`` works as in
    :class:`PointerAttribution`; the caller is `crucible.gate._human_stack_apply`.
    """

    applies: tuple[StackApply, ...]
    latest_human: dt.datetime | None
    unattributable: str | None
    objects_read: int
    records_scanned: int


def _names_stack(record: dict[str, Any], stack_name: str) -> bool:
    """Whether ``record``'s `requestParameters` name ``stack_name``.

    Accepts both spellings, because `ExecuteChangeSet` names the stack by ARN where `UpdateStack`
    names it bare. Matched on the parameter, not by substring, which would match any mention of
    the stack.
    """
    params = record.get("requestParameters")
    if not isinstance(params, dict):
        return False
    named = str(params.get("stackName") or "")
    return named == stack_name or f":stack/{stack_name}/" in named


def attribute_stack_applies(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    stack_name: str,
    since: dt.datetime,
    until: dt.datetime,
    cfn: Any | None = None,
    cache: DayCache | None = None,
    today: dt.date | None = None,
) -> StackApplyAttribution:
    """Who applied ``stack_name`` in ``(since, until]``, from the archive.

    ``bucket``/``prefix`` locate the archive. ``since`` is the stack's CREATION, whose apply was
    human. The walk goes BACKWARD from ``until`` and stops at the first day with a human apply.

    Unattributable when a day was not delivered (the trail does not cover it) or when
    :data:`_STACK_ATTRIBUTION_MAX_DAYS` runs out before ``since``.
    """
    if not bucket:
        raise ArchiveMissingError(
            "no CloudTrail archive bucket is configured, so no stack apply can be "
            "attributed to a principal."
        )

    def _is_stack_apply(record: dict[str, Any]) -> bool:
        if record.get("eventSource") != _CLOUDFORMATION_SOURCE:
            return False
        if record.get("eventName") not in _STACK_APPLY_EVENTS:
            return False
        return _names_stack(record, stack_name)

    # ``_is_stack_apply`` accepts a record only when ``eventSource == _CLOUDFORMATION_SOURCE``. The
    # constant has no character JSON must escape, so the raw bytes carry it literally unless a
    # ``\u`` escape is present.
    needle = literal_needle(_CLOUDFORMATION_SOURCE)
    # Names `_is_stack_apply` and the needle exactly. The machine allowlist is applied below on
    # every read, never cached.
    scope = (
        f"stack-applies/v1/source={_CLOUDFORMATION_SOURCE}"
        f"/events={','.join(sorted(_STACK_APPLY_EVENTS))}/stack={stack_name}/needle={needle!r}"
    )
    principals: tuple[str, ...] | None = None
    applies: list[StackApply] = []
    objects_read = 0
    records_scanned = 0
    day = until.date()
    floor_day = since.date()
    scanned_days = 0
    while day >= floor_day:
        if scanned_days >= _STACK_ATTRIBUTION_MAX_DAYS:
            return StackApplyAttribution(
                applies=tuple(sorted(applies, key=lambda a: a.at)),
                latest_human=None,
                unattributable=(
                    f"scanned {scanned_days} calendar day(s) back from "
                    f"{until.date().isoformat()} without reaching the stack's creation "
                    f"({floor_day.isoformat()}) or finding a human apply, which is this "
                    "read's bound — so who last applied the stack by hand is unknown"
                ),
                objects_read=objects_read,
                records_scanned=records_scanned,
            )
        read = iter_archive_records(
            client,
            bucket=bucket,
            prefix=prefix,
            start=day,
            end=day,
            keep=_is_stack_apply,
            needle=needle,
            cache=cache,
            cache_scope=scope,
            today=today,
        )
        objects_read += read.objects_read
        records_scanned += read.records_scanned
        scanned_days += 1
        if read.uncovered_days:
            return StackApplyAttribution(
                applies=tuple(sorted(applies, key=lambda a: a.at)),
                latest_human=None,
                unattributable=(
                    f"the CloudTrail archive s3://{bucket}/{prefix} delivered no objects "
                    f"for {day.isoformat()}, so who applied the stack that day cannot be "
                    "read. A trail always delivers, so an uncovered day is a gap, not "
                    "silence"
                ),
                objects_read=objects_read,
                records_scanned=records_scanned,
            )
        found_human = False
        for raw_record in read.records:
            record = CloudTrailRecord.model_validate(raw_record)
            instant = _pointer_event_instant(record.eventTime)
            if instant is None:
                return StackApplyAttribution(
                    applies=tuple(sorted(applies, key=lambda a: a.at)),
                    latest_human=None,
                    unattributable=(
                        f"a stack apply carried an eventTime that will not parse "
                        f"({record.eventTime!r}), so it cannot be placed relative to the "
                        "window's floor"
                    ),
                    objects_read=objects_read,
                    records_scanned=records_scanned,
                )
            if principals is None:
                # Derived lazily and ONCE: a span with no apply needs no CloudFormation call.
                principals = machine_principals(cfn)
            name, kind = _principal(record)
            applied = StackApply(
                at=instant,
                event_name=record.eventName,
                principal=name,
                principal_type=kind,
                machine=name in principals,
            )
            applies.append(applied)
            if not applied.machine and applied.at > since:
                found_human = True
        if found_human:
            break
        day -= dt.timedelta(days=1)
    ordered = tuple(sorted(applies, key=lambda a: a.at))
    humans = [a.at for a in ordered if not a.machine and a.at > since]
    if humans:
        return StackApplyAttribution(ordered, max(humans), None, objects_read, records_scanned)
    if not any(abs(a.at - until) <= STACK_APPLY_ATTRIBUTION_TOLERANCE for a in ordered):
        return StackApplyAttribution(
            applies=ordered,
            latest_human=None,
            unattributable=(
                f"the stack's own change instant {until.isoformat()} matches no archived "
                f"{'/'.join(sorted(_STACK_APPLY_EVENTS))} on stack {stack_name!r} within "
                f"{STACK_APPLY_ATTRIBUTION_TOLERANCE}, so the principal behind the change "
                f"that is actually there is unknown ({len(ordered)} stack apply call(s) "
                "were archived over the scanned days)"
            ),
            objects_read=objects_read,
            records_scanned=records_scanned,
        )
    return StackApplyAttribution(ordered, None, None, objects_read, records_scanned)
