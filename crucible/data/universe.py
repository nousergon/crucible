"""The declared universe a data job measures its coverage against.

`run_daily` and `run_weekly` REFUSE to run without ``expected_symbols``. When ``--symbols`` is
absent the membership comes from the document ``CRUCIBLE_UNIVERSE_URI`` names, and is copied into
the store beside the run so `explain` can name it. The price source's own symbol set is never the
denominator: a name whose data stopped arriving would leave both sides of the ratio.
Point-in-time constituents from a provider would replace the document (plan §9.6).

Two document shapes are accepted, from ``s3://`` or a local path:

* a **membership document**: a JSON object with a non-empty ``tickers`` list of strings;
* a **pointer**: a JSON object with ``s3_prefix`` and no ``tickers``, naming the prefix whose
  ``constituents.json`` is the membership document. Followed exactly once.

**The pointer has one writer, `nousergon-data`'s weekly Phase 1**, which runs on its own schedule
before the v2 weekly. So a caller that knows which week it grades passes ``expected_date``, and a
pointer with another ``date`` is refused by name (`StaleUniversePointerError`). `data.daily`
passes nothing: between Saturdays it legitimately reads last Friday's pointer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict, cast

from crucible.keys import declared_universe_key
from crucible.models import DeclaredUniverseDocument
from crucible.runner import RunContext
from crucible.store import sha256_hex

__all__ = [
    "DECLARED_UNIVERSE_SCHEMA_VERSION",
    "DanglingUniversePointerError",
    "DeclaredUniverse",
    "MalformedUniverseError",
    "StaleUniversePointerError",
    "load_declared_universe",
    "universe_from_argv",
]

#: Stamped on the store copy a data job writes beside its run. Bumped when the document's shape
#: changes.
DECLARED_UNIVERSE_SCHEMA_VERSION = "declared_universe.v1"

#: The constituents artifact's own field names and the file a pointer's prefix is joined with.
_TICKERS_FIELD = "tickers"
_POINTER_FIELD = "s3_prefix"
#: The pointer's own week label, written beside ``s3_prefix``.
_POINTER_DATE_FIELD = "date"
_POINTER_TARGET = "constituents.json"


class MalformedUniverseError(ValueError):
    """The declared-universe document was read and is not a universe. A run must fail on it, never
    fall back to the source's own symbol set.
    """


class DanglingUniversePointerError(FileNotFoundError):
    """A pointer was read and names a target that does not exist.

    The producer advanced the pointer to a prefix it never wrote ``constituents.json`` into.
    Carries BOTH keys, so the message points at the pointer's writer. A ``FileNotFoundError`` so
    callers that treat a missing document as missing still do.
    """

    def __init__(self, pointer_uri: str, target_uri: str) -> None:
        self.pointer_uri = pointer_uri
        self.target_uri = target_uri
        super().__init__(
            f"universe pointer {pointer_uri} names {target_uri}, which does not exist: "
            "the pointer's writer advanced it to a prefix without a membership "
            "document (a data-pointer fault upstream, not a fault in this run)"
        )


class StaleUniversePointerError(MalformedUniverseError):
    """A pointer was read and names a different week than the caller is grading.

    The collector has not advanced it, and following it would silently grade this week against
    last week's membership. Carries both dates and the pointer URI.
    """

    def __init__(self, pointer_uri: str, pointer_date: object, expected_date: str) -> None:
        self.pointer_uri = pointer_uri
        self.pointer_date = pointer_date
        self.expected_date = expected_date
        super().__init__(
            f"universe pointer {pointer_uri} is dated {pointer_date!r} but this run grades "
            f"the week ending {expected_date}: its writer (nousergon-data weekly Phase 1) "
            "has not advanced it for this week, so following it would grade last week's "
            "universe. Refused rather than followed."
        )


@dataclass(frozen=True)
class DeclaredUniverse:
    """A resolved universe, with the provenance a manifest needs."""

    symbols: tuple[str, ...]
    #: Where the membership came from: a URI or path, or ``argv:--symbols``.
    source_uri: str
    #: sha256 of the source document's bytes (or of the argv literal).
    source_sha256: str
    #: `Settings.origins`-style provenance: ``argument`` / ``environ:...``.
    origin: str

    def record(self, ctx: RunContext) -> str:
        """Copy the membership into the store beside the run and record it as an output, so
        `explain` names the exact denominator. Returns the store key written.
        """
        key = declared_universe_key(ctx.trading_day.isoformat())
        document = {
            "schema_version": DECLARED_UNIVERSE_SCHEMA_VERSION,
            "trading_day": ctx.trading_day.isoformat(),
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "origin": self.origin,
            "count": len(self.symbols),
            "symbols": list(self.symbols),
        }
        # Validated before it is written: a `count`/`symbols` mismatch would defeat a declared
        # denominator.
        DeclaredUniverseDocument.model_validate(document)
        payload = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
        ctx.record_output(key, payload, schema_version=DECLARED_UNIVERSE_SCHEMA_VERSION)
        return key


def _normalise(raw: object, *, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise MalformedUniverseError(
            f"{where}: `{_TICKERS_FIELD}` must be a non-empty list of symbols; got "
            f"{type(cast(object, raw)).__name__} of length "
            f"{len(cast(list[object], raw)) if isinstance(raw, list) else 'n/a'}"
        )
    items = cast(list[object], raw)
    cleaned = {s.strip().upper() for s in items if isinstance(s, str) and s.strip()}
    if len(cleaned) != len({s for s in items if isinstance(s, str) and s.strip()}):
        # Two spellings of one symbol would count twice in the denominator and once in the
        # numerator.
        raise MalformedUniverseError(f"{where}: duplicate symbols after normalisation")
    non_strings = [s for s in items if not isinstance(s, str) or not s.strip()]
    if non_strings:
        raise MalformedUniverseError(
            f"{where}: {len(non_strings)} entr(y/ies) in `{_TICKERS_FIELD}` are not "
            f"non-empty strings: {non_strings[:5]!r}"
        )
    return tuple(sorted(cleaned))


def universe_from_argv(raw: str) -> DeclaredUniverse:
    """The ``--symbols AAA,BBB`` form, with the same normalisation and the
    same provenance shape as a document."""
    # A stray comma on a command line is not a malformed document, so only the argv form drops
    # empties.
    symbols = _normalise([s for s in raw.split(",") if s.strip()], where="--symbols")
    return DeclaredUniverse(
        symbols=symbols,
        source_uri="argv:--symbols",
        source_sha256=sha256_hex(raw.encode("utf-8")),
        origin="argument",
    )


class _StreamingBody(Protocol):
    def read(self) -> bytes: ...


class _GetObjectOutput(TypedDict):
    Body: _StreamingBody


class _S3Client(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> _GetObjectOutput: ...


class _Boto3(Protocol):
    def client(self, service_name: str) -> _S3Client: ...


def _read_s3(uri: str) -> bytes:
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # noqa: PLC0415 - lazy; dependency has no stubs
    from botocore.exceptions import (  # pyright: ignore[reportMissingTypeStubs]  # noqa: PLC0415 - lazy; dependency has no stubs
        ClientError,
    )

    rest = uri.removeprefix("s3://")
    bucket, _, key = rest.partition("/")
    if not bucket or not key:
        raise MalformedUniverseError(f"{uri}: an s3:// universe URI needs a bucket and a key")
    try:
        s3 = cast(_Boto3, boto3)
        return s3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        # A missing object raises the same `FileNotFoundError` the local branch does, so a dangling
        # target is one type. Denied or throttled is not "missing" and propagates unchanged.
        # botocore ships no types; this is its documented error shape.
        response = cast(dict[str, object], exc.response)
        error = response.get("Error")
        code = cast(dict[str, object], error).get("Code") if isinstance(error, dict) else None
        if code in ("NoSuchKey", "404"):
            raise FileNotFoundError(uri) from exc
        raise


def _read(uri: str) -> bytes:
    if uri.startswith("s3://"):
        return _read_s3(uri)
    return Path(uri).expanduser().read_bytes()


def _sibling(uri: str, prefix: str) -> str:
    """The pointer's target: ``prefix`` + ``constituents.json``, in the same
    bucket (or the same local root) as the pointer itself."""
    target = f"{prefix.rstrip('/')}/{_POINTER_TARGET}"
    if uri.startswith("s3://"):
        bucket = uri.removeprefix("s3://").partition("/")[0]
        return f"s3://{bucket}/{target}"
    # Local: the pointer lives at `<root>/<prefix-head>/<name>`, and its `s3_prefix` is relative to
    # `<root>`.
    root = Path(uri).expanduser().resolve().parent.parent
    return str(root / target)


def load_declared_universe(
    uri: str,
    *,
    origin: str,
    read: Callable[[str], bytes] | None = None,
    expected_date: str | None = None,
) -> DeclaredUniverse:
    """Resolve ``uri`` to a universe, following a pointer at most once.

    ``read`` is the fetch seam a test supplies; production reads S3 or a local path by scheme.
    Every failure raises.

    ``expected_date`` (ISO ``YYYY-MM-DD``) is the week the caller grades. When given and ``uri``
    is a POINTER, a different or missing ``date`` raises `StaleUniversePointerError` before the
    target is fetched. A membership document carries no week and is unaffected.
    """
    fetch = read or _read
    if not uri:
        raise MalformedUniverseError("an empty universe URI resolves nothing")
    payload = fetch(uri)
    document = _parse(payload, where=uri)
    if _TICKERS_FIELD not in document:
        prefix = document.get(_POINTER_FIELD)
        if not isinstance(prefix, str) or not prefix:
            raise MalformedUniverseError(
                f"{uri}: neither a membership document (`{_TICKERS_FIELD}`) nor a pointer "
                f"(`{_POINTER_FIELD}`)"
            )
        if expected_date is not None:
            pointer_date = document.get(_POINTER_DATE_FIELD)
            if pointer_date != expected_date:
                raise StaleUniversePointerError(uri, pointer_date, expected_date)
        target = _sibling(uri, prefix)
        try:
            payload = fetch(target)
        except FileNotFoundError as exc:
            raise DanglingUniversePointerError(uri, target) from exc
        document = _parse(payload, where=target)
        if _TICKERS_FIELD not in document:
            raise MalformedUniverseError(
                f"{target}: the pointer's target is not a membership document; a pointer "
                "to a pointer is refused"
            )
        uri = target
    symbols = _normalise(document[_TICKERS_FIELD], where=uri)
    return DeclaredUniverse(
        symbols=symbols,
        source_uri=uri,
        source_sha256=sha256_hex(payload),
        origin=origin,
    )


def _parse(payload: bytes, *, where: str) -> dict[str, object]:
    try:
        # ``json.loads`` is untyped; narrow its result before exposing it.
        document = cast(object, json.loads(payload))
    except ValueError as exc:
        raise MalformedUniverseError(f"{where}: not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise MalformedUniverseError(
            f"{where}: expected a JSON object, got {type(document).__name__}"
        )
    return cast(dict[str, object], document)
