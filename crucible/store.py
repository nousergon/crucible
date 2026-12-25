"""The artifact store: one interface, an S3 backend and a local-directory backend (plan
§4.11, §4.12).

The local backend exists so that the whole system runs from a laptop. Manifests record
store keys and never URIs, so they are portable between the two.

**Keys are trading days.** Any date in a key is an NYSE session (§4.12);
:meth:`Store.assert_keys_bind_to_trading_days` walks the store to check it.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import threading
import urllib.parse
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crucible.calendar import (
    ISO_DATE_RE,
    NEAR_MISS_DATE_RE,
    NonTradingDayKeyError,
    is_trading_day,
)

__all__ = [
    "CAPTURED_URL_SCHEME",
    "ETAG_ABSENT",
    "PRESIGN_MAX_S",
    "DEFAULT_READ_ONLY_REASON",
    "CaptureLedger",
    "CapturedWrite",
    "DryRunWriteRefusedError",
    "LocalStore",
    "PointerConflictError",
    "READ_CACHE_DIR_VAR",
    "S3ReadCache",
    "S3Store",
    "Store",
    "CONDITIONAL_APPEND_ATTEMPTS",
    "ConditionalAppendError",
    "active_capture_ledger",
    "append_conditionally",
    "begin_capture",
    "capture_ledger_of",
    "capturing",
    "end_capture",
    "is_capturing",
    "open_store",
    "parse_store_scheme",
    "read_cache_from_env",
    "read_only",
    "resolve_store_uri",
    "sha256_hex",
]

#: The longest lifetime an S3 presigned GET may have. S3 rejects a longer one only when the
#: link is used, so :meth:`Store.presigned_url` refuses it up front.
PRESIGN_MAX_S = 7 * 24 * 3600

#: The version token that means "this key does not exist yet". Passed as ``expected`` to
#: :meth:`Store.compare_and_swap` it creates the key, and fails if someone else was first.
ETAG_ABSENT = "\x00absent"

#: What a :func:`read_only` refusal leads with when its caller named no other reason.
DEFAULT_READ_ONLY_REASON = "--dry-run"


class PointerConflictError(RuntimeError):
    """A conditional write lost. The caller re-reads and decides.

    Never retried inside the store: a silent retry would overwrite what the winner published.
    """


class DryRunWriteRefusedError(RuntimeError):
    """A :data:`Store.MUTATORS` method was called on a store that :func:`read_only` wrapped.

    A job body that never checks its own flag still fails loudly on the write it attempts.
    """


_READ_ONLY_CLASS_CACHE: dict[type, type] = {}


def _read_only_class(base: type) -> type:
    """A subclass of ``base`` whose every :data:`Store.MUTATORS` method refuses. Cached.

    A subclass and not a wrapper, because several callers check `isinstance(store, S3Store)`.
    """
    cached = _READ_ONLY_CLASS_CACHE.get(base)
    if cached is not None:
        return cached

    def _refuse(self: Any, key: str = "<unknown key>", *args: Any, **kwargs: Any) -> Any:
        # Carried on the instance, because the class is cached and `--dry-run` is not the only
        # reason a store is read-only.
        why = getattr(self, "_read_only_reason", None) or DEFAULT_READ_ONLY_REASON
        raise DryRunWriteRefusedError(
            f"{why}: refusing to write {key!r} — this store was resolved read-only "
            "(crucible.store.read_only, reached via open_store(..., dry_run=True), "
            "crucible.config.Settings.store(dry_run=True), or a handler that wraps "
            "its own store). A read must not reach the backend; see "
            "DryRunWriteRefusedError's own docstring."
        )

    namespace = {name: _refuse for name in Store.MUTATORS}
    cls = type(f"ReadOnly{base.__name__}", (base,), namespace)
    _READ_ONLY_CLASS_CACHE[base] = cls
    return cls


def read_only(store: Store, *, reason: str | None = None) -> Store:
    """``store``, with every :data:`Store.MUTATORS` call raising
    :class:`DryRunWriteRefusedError`. Reads and attributes are those of ``store``.

    ``reason`` leads the refusal message and names what made the store read-only.
    """
    cls = _read_only_class(type(store))
    wrapped = object.__new__(cls)
    wrapped.__dict__.update(store.__dict__)
    if reason:
        wrapped._read_only_reason = reason
    return wrapped


def sha256_hex(payload: bytes) -> str:
    """The content hash recorded in `inputs[]` and `outputs[]`. It is what makes a rerun that
    produces the same bytes a no-op.
    """
    return hashlib.sha256(payload).hexdigest()


class Store(ABC):
    """The artifact interface every job reads and writes through.

    Small on purpose: anything beyond bytes, existence and listing would tie the callers to
    one provider (principle 8).
    """

    #: Every method on this interface that writes. Guards derive from this tuple, and
    #: :data:`READERS` holds the rest: a test checks that the two partition the interface, so a
    #: new method cannot be missed. Note that `compare_and_swap` does not go through `put_bytes`.
    MUTATORS: tuple[str, ...] = ("put_bytes", "compare_and_swap")

    #: Every method on this interface that only reads.
    READERS: tuple[str, ...] = (
        "get_bytes",
        "exists",
        "list_keys",
        "etag",
        "presigned_url",
        "assert_keys_bind_to_trading_days",
    )

    @abstractmethod
    def put_bytes(
        self,
        key: str,
        payload: bytes,
        *,
        object_lock_mode: str | None = None,
        object_lock_retain_until: dt.datetime | None = None,
    ) -> str:
        """Write ``payload`` at ``key``; return its sha256 hex digest.

        ``object_lock_mode`` and ``object_lock_retain_until`` ask for S3 Object Lock in the same
        request, because a later call would leave the object unlocked for a moment
        (`alpha-engine-config-I9787`). A backend that cannot honour them refuses.
        """

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Read ``key``. Raises :class:`KeyError` when it does not exist, never returns ``None``."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Whether ``key`` is present. Absence is a first-class fact here —
        it is one of the two page conditions (§4.6)."""

    @abstractmethod
    def list_keys(self, prefix: str = "") -> Iterator[str]:
        """Every key under ``prefix``, in no guaranteed order."""

    @abstractmethod
    def etag(self, key: str) -> str:
        """An opaque version token for ``key``, or :data:`ETAG_ABSENT`. Either can be passed
        straight back to :meth:`compare_and_swap`.
        """

    @abstractmethod
    def compare_and_swap(self, key: str, expected: str, payload: bytes) -> str:
        """Write ``payload`` at ``key`` only if its version is ``expected``.

        Returns the new version token; raises :class:`PointerConflictError` when the current
        version differs. For pointers that more than one actor writes.
        """

    @abstractmethod
    def presigned_url(self, key: str, expires_s: int) -> str:
        """A URL that reads ``key`` without the reader holding a credential.

        A missing key raises `KeyError`, because S3 would sign a link that fails on use.
        ``expires_s`` is checked, never clamped; see :data:`PRESIGN_MAX_S`.
        """

    def _assert_writable_key(self, key: str) -> None:
        """Raise whatever this backend would raise for ``key`` on a write, without writing.

        For :func:`capturing`, so that a dry run refuses the keys a real run refuses. Private,
        because it is neither a reader nor a mutator. S3 refuses no key, so neither does this
        base version.
        """
        return None

    @staticmethod
    def _validated_expiry(expires_s: int) -> int:
        """``expires_s``, or a refusal naming the bound it broke."""
        if not isinstance(expires_s, int) or isinstance(expires_s, bool):
            raise TypeError(
                f"expires_s must be an int number of seconds, not {type(expires_s).__name__}"
            )
        if expires_s < 1 or expires_s > PRESIGN_MAX_S:
            raise ValueError(
                f"expires_s={expires_s} is outside 1..{PRESIGN_MAX_S} seconds. S3 does not "
                "clamp an over-long lifetime — it rejects the URL on use, so a link built "
                "from it looks correct and 403s."
            )
        return expires_s

    def assert_keys_bind_to_trading_days(self, prefix: str = "") -> None:
        """Walk the store and refuse any key whose date is not a session (§4.12).

        A well-formed date must be a session. A key without a date is legal. A malformed date
        (``2026-8-29``) is an error, because a strict pattern alone would read it as no date.

        Below ``runs/<job>/<trading_day>/<discriminator>/`` only the trading day is checked: a
        discriminator may hold a calendar day. All offenders are reported in one raise.
        """
        offenders: list[str] = []
        for key in self.list_keys(prefix):
            parts = key.split("/")
            candidate_source = parts[2] if len(parts) >= 5 and parts[0] == "runs" else key
            candidates = NEAR_MISS_DATE_RE.findall(candidate_source)
            for candidate in candidates:
                if not ISO_DATE_RE.fullmatch(candidate):
                    offenders.append(f"{key}: {candidate!r} is not a well-formed ISO-8601 date")
                    continue
                if not is_trading_day(dt.date.fromisoformat(candidate)):
                    offenders.append(f"{key}: {candidate} is not an NYSE trading day")
        if offenders:
            raise NonTradingDayKeyError(
                "store keys must bind to NYSE trading days (plan §4.12); "
                f"{len(offenders)} offending key(s):\n"
                + "\n".join(f"  - {o}" for o in sorted(offenders))
            )


#: How many lost conditional writes :func:`append_conditionally` absorbs before it raises.
#: Each loss means that another writer's append landed.
CONDITIONAL_APPEND_ATTEMPTS = 8


class ConditionalAppendError(RuntimeError):
    """An append-only log could not be extended without dropping someone's rows."""


def append_conditionally(
    store: Store,
    key: str,
    extend: Callable[[bytes], bytes | None],
    *,
    attempts: int = CONDITIONAL_APPEND_ATTEMPTS,
) -> bool:
    """Extend the object at ``key`` with a version-checked write. True if it wrote.

    For every append-only JSONL log here, because S3 has no append
    (`alpha-engine-config-I12562`). ``extend`` gets the current body and returns the full new
    one, or ``None`` for nothing to add. After a lost race it is called again with the new
    body, so it must work only from what it is handed. A returned body that does not start
    with the bytes it was given is refused.
    """
    for _attempt in range(attempts):
        token = store.etag(key)
        current = b"" if token == ETAG_ABSENT else store.get_bytes(key)
        new = extend(current)
        if new is None:
            return False
        if not new.startswith(current):
            raise ConditionalAppendError(
                f"refusing to write {key!r}: the new body does not begin with the "
                f"{len(current)} byte(s) already there, so writing it would drop or "
                "rewrite existing rows of an append-only log."
            )
        try:
            store.compare_and_swap(key, token, new)
        except PointerConflictError:
            # Another writer's append landed first: read again and decide again.
            continue
        return True
    raise ConditionalAppendError(
        f"lost the conditional write of {key!r} to a concurrent writer {attempts} times in "
        "a row; nothing from this call was recorded. Each loss means another writer "
        "appended, so the log itself is intact — re-run this append."
    )


def _writer_tag() -> str:
    """A temp-file tag unique to this process and thread."""
    return f"{os.getpid()}.{threading.get_ident()}"


@contextlib.contextmanager
def _exclusive_directory_lock(directory: Path) -> Generator[None]:
    """An exclusive `flock` on ``directory``, released on exit. Advisory: it only excludes
    writers that take it. It creates no file.
    """
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        # Closing the descriptor releases the lock.
        os.close(fd)


class LocalStore(Store):
    """A directory on disk: the laptop backend and the test backend. Not a mock; hashing, key
    shapes and the trading-day walk are the code the S3 backend runs.
    """

    def __init__(self, root: Path | str, *, create: bool = True) -> None:
        self.root = Path(root)
        # A dry run passes ``create=False``, because making the root is a write. A missing root
        # then reads as an empty store.
        if create:
            self.root.mkdir(parents=True, exist_ok=True)

    def _assert_writable_key(self, key: str) -> None:
        """The same refusal :meth:`put_bytes` gives for an absolute or traversing key."""
        self._path(key)

    def _path(self, key: str) -> Path:
        if key.startswith("/") or ".." in key.split("/"):
            raise ValueError(
                f"refusing key {key!r}: store keys are relative and never traverse. "
                "An absolute or traversing key would write outside the store root."
            )
        return self.root / key

    def put_bytes(
        self,
        key: str,
        payload: bytes,
        *,
        object_lock_mode: str | None = None,
        object_lock_retain_until: dt.datetime | None = None,
    ) -> str:
        if object_lock_mode is not None or object_lock_retain_until is not None:
            # Reached only by a caller that builds these arguments itself: a release publish goes
            # through `crucible.release.release_object_lock_params`, which asks a local store for no
            # lock.
            raise NotImplementedError(
                f"LocalStore has no Object Lock concept and cannot honour "
                f"object_lock_mode={object_lock_mode!r} for {key!r}. Accepting and "
                "silently discarding it would make the test suite green over a "
                "guarantee the local backend does not provide. Use S3Store for a "
                "release publish that needs retention."
            )
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return sha256_hex(payload)

    def get_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise KeyError(f"{key!r} is not present in {self.root}")
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def etag(self, key: str) -> str:
        """The object's sha256, or :data:`ETAG_ABSENT`. It survives a copy of the store
        directory.
        """
        path = self._path(key)
        if not path.is_file():
            return ETAG_ABSENT
        return sha256_hex(path.read_bytes())

    def compare_and_swap(self, key: str, expected: str, payload: bytes) -> str:
        """Check, then write, under an exclusive lock on the key's parent directory.

        Atomic among writers that use this method (`alpha-engine-config-I12562`). The lock is on
        the directory because `os.replace` swaps the file's inode. :meth:`put_bytes` takes no
        lock.

        With ``expected`` = :data:`ETAG_ABSENT` the new file is published with ``os.link``, which
        fails if the key exists, and :meth:`etag` is not called.
        """
        if expected == ETAG_ABSENT:
            return self._create_if_absent(key, payload)
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _exclusive_directory_lock(path.parent):
            current = self.etag(key)
            if current != expected:
                raise PointerConflictError(
                    f"{key!r} is at version {current[:12]!r}, not the expected "
                    f"{expected[:12]!r}. Re-read it and decide — a retry here would "
                    "overwrite whatever the winning writer just published."
                )
            tmp = path.with_name(f".{path.name}.{_writer_tag()}.tmp")
            with open(tmp, "xb") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        return sha256_hex(payload)

    def _create_if_absent(self, key: str, payload: bytes) -> str:
        """Publish ``payload`` at ``key`` only if nothing is there; atomically."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{_writer_tag()}.create.tmp")
        with open(tmp, "xb") as fh:
            fh.write(payload)
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise PointerConflictError(
                f"{key!r} already exists, not at the expected version (absent): the "
                "create-if-absent write lost. Re-read it and decide — a retry here would "
                "overwrite whatever the winning writer just published."
            ) from exc
        finally:
            tmp.unlink()
        return sha256_hex(payload)

    def presigned_url(self, key: str, expires_s: int) -> str:
        """A `file://` URL for the object on disk.

        Nothing is signed and nothing expires. ``expires_s`` is still checked, so that a value S3
        would refuse is refused here too.
        """
        self._validated_expiry(expires_s)
        path = self._path(key)
        if not path.is_file():
            raise KeyError(
                f"{key!r} is not present in {self.root}, so a URL to it would be a link "
                "to nothing on the operator's phone."
            )
        return path.resolve().as_uri()

    def list_keys(self, prefix: str = "") -> Iterator[str]:
        # Walk only the directory that can hold the prefix. An absolute or traversing prefix
        # matches no key; it keeps the full walk and yields nothing.
        head = prefix.rpartition("/")[0]
        base = self.root
        if head and not head.startswith("/") and ".." not in head.split("/"):
            base = self.root / head
            if not base.is_dir():
                return
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            key = path.relative_to(self.root).as_posix()
            if key.startswith(prefix):
                yield key


# ── The job-scoped read-through cache (alpha-engine-config-I11792) ──────────

#: The environment variable that turns the S3 read cache on, naming its directory. Unset
#: means no cache.
READ_CACHE_DIR_VAR = "CRUCIBLE_S3_READ_CACHE_DIR"


class S3ReadCache:
    """Each object body is downloaded at most once per job, and is never stale.

    Some GitHub-hosted jobs start one process per phase and read the same large manifests in
    each, all of it billed egress (`alpha-engine-config-I11792`). So the cache lives on disk,
    where the processes share it. Every later read is a conditional GET: S3 answers `304`
    without a body when nothing changed. A write through the same store drops the entry.

    Opt-in through :data:`READ_CACHE_DIR_VAR`, because a job inside AWS gains nothing from it.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self._memory: dict[str, tuple[str, bytes]] = {}

    def _path(self, bucket: str, s3_key: str) -> Path:
        digest = hashlib.sha256(f"{bucket}/{s3_key}".encode()).hexdigest()
        return self.root / digest

    def lookup(self, bucket: str, s3_key: str) -> tuple[str, bytes] | None:
        """The kept ``(etag, body)`` for this object, or ``None``. An unreadable entry is a miss."""
        mem_key = f"{bucket}/{s3_key}"
        if mem_key in self._memory:
            return self._memory[mem_key]
        try:
            raw = self._path(bucket, s3_key).read_bytes()
        except OSError:
            return None
        header, sep, body = raw.partition(b"\n")
        if not sep or not header:
            return None
        entry = (header.decode("ascii", errors="replace"), body)
        self._memory[mem_key] = entry
        return entry

    def keep(self, bucket: str, s3_key: str, etag: str, body: bytes) -> None:
        """Keep ``body`` under ``etag``. A failure to write leaves no entry."""
        if not etag or "\n" in etag:
            return
        self._memory[f"{bucket}/{s3_key}"] = (etag, body)
        path = self._path(bucket, s3_key)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(etag.encode("ascii") + b"\n" + body)
            os.replace(tmp, path)
        except (OSError, UnicodeEncodeError):
            tmp.unlink(missing_ok=True)

    def forget(self, bucket: str, s3_key: str) -> None:
        self._memory.pop(f"{bucket}/{s3_key}", None)
        try:
            self._path(bucket, s3_key).unlink(missing_ok=True)
        except OSError:
            pass


#: One cache per directory, shared by every :class:`S3Store` in this process.
_READ_CACHES: dict[str, S3ReadCache] = {}


def read_cache_from_env() -> S3ReadCache | None:
    """The cache :data:`READ_CACHE_DIR_VAR` names, or ``None`` when unset."""
    root = os.environ.get(READ_CACHE_DIR_VAR, "").strip()
    if not root:
        return None
    cache = _READ_CACHES.get(root)
    if cache is None:
        cache = _READ_CACHES[root] = S3ReadCache(root)
    return cache


# ── The S3-compatible endpoint setting (alpha-engine-config-I12531, S-44) ────

#: The environment variable naming an S3-compatible endpoint, such as MinIO, for
#: :class:`S3Store`. Unset, as in production, means AWS.
ENDPOINT_URL_VAR = "CRUCIBLE_S3_ENDPOINT_URL"


def endpoint_url_from_env() -> str | None:
    """The endpoint :data:`ENDPOINT_URL_VAR` names, or ``None`` when unset.

    Any value that is not an ``http(s)://`` URL with a host raises: falling back to AWS would
    send a test run to production.
    """
    raw = os.environ.get(ENDPOINT_URL_VAR, "").strip()
    if not raw:
        return None
    return _validated_endpoint_url(raw, origin=f"${ENDPOINT_URL_VAR}")


def _validated_endpoint_url(url: str, *, origin: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"{origin} is {url!r}, which is not an http(s) URL with a host. An S3-compatible "
            "endpoint looks like `http://localhost:9000` or "
            "`https://<account>.r2.cloudflarestorage.com`. It is refused rather than "
            "ignored, because ignoring it would point this store at AWS S3."
        )
    return url


class S3Store(Store):
    """The production backend: one bucket and one prefix.

    * It paginates, so a truncated listing is never read as complete.
    * It tells absent from unreadable: an `AccessDenied` is never "not there".
    * It swaps conditionally at the service (`IfMatch`, `IfNoneMatch`).

    ``boto3`` is imported on first use, so that importing this module needs no AWS SDK.
    ``endpoint_url`` points at an S3-compatible store and wins over :data:`ENDPOINT_URL_VAR`.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        client: Any = None,
        endpoint_url: str | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3Store needs a bucket; an empty one would write nowhere")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._client = client
        self.endpoint_url = (
            _validated_endpoint_url(endpoint_url, origin="endpoint_url")
            if endpoint_url is not None
            else endpoint_url_from_env()
        )

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3  # noqa: PLC0415 - lazy on purpose; see the class docstring

            if self.endpoint_url is None:
                self._client = boto3.client("s3")
            else:
                self._client = boto3.client("s3", endpoint_url=self.endpoint_url)
        return self._client

    def _s3_key(self, key: str) -> str:
        if key.startswith("/") or ".." in key.split("/"):
            raise ValueError(f"refusing key {key!r}: store keys are relative and never traverse.")
        return f"{self.prefix}/{key}" if self.prefix else key

    def _strip(self, s3_key: str) -> str:
        if self.prefix and s3_key.startswith(f"{self.prefix}/"):
            return s3_key[len(self.prefix) + 1 :]
        return s3_key

    @staticmethod
    def _error_code(exc: Any) -> str:
        return str(exc.response.get("Error", {}).get("Code", ""))

    def _forget_cached(self, key: str) -> None:
        cache = read_cache_from_env()
        if cache is not None:
            cache.forget(self.bucket, self._s3_key(key))

    def put_bytes(
        self,
        key: str,
        payload: bytes,
        *,
        object_lock_mode: str | None = None,
        object_lock_retain_until: dt.datetime | None = None,
    ) -> str:
        lock_kwargs: dict[str, Any] = {}
        if object_lock_mode is not None:
            lock_kwargs["ObjectLockMode"] = object_lock_mode
        if object_lock_retain_until is not None:
            lock_kwargs["ObjectLockRetainUntilDate"] = object_lock_retain_until
        self.client.put_object(
            Bucket=self.bucket,
            Key=self._s3_key(key),
            Body=payload,
            ContentType=(
                "application/json" if key.endswith(".json") else "application/octet-stream"
            ),
            Metadata={"sha256": sha256_hex(payload)},
            **lock_kwargs,
        )
        self._forget_cached(key)
        return sha256_hex(payload)

    def get_bytes(self, key: str) -> bytes:
        from botocore.exceptions import ClientError  # noqa: PLC0415

        s3_key = self._s3_key(key)
        cache = read_cache_from_env()
        kept = cache.lookup(self.bucket, s3_key) if cache is not None else None
        try:
            if kept is None:
                resp = self.client.get_object(Bucket=self.bucket, Key=s3_key)
            else:
                resp = self.client.get_object(Bucket=self.bucket, Key=s3_key, IfNoneMatch=kept[0])
            body: bytes = resp["Body"].read()
            if cache is not None:
                cache.keep(self.bucket, s3_key, str(resp.get("ETag", "")).strip('"'), body)
            return body
        except ClientError as exc:
            if kept is not None and self._error_code(exc) in ("304", "NotModified"):
                return kept[1]
            if cache is not None and self._error_code(exc) in ("NoSuchKey", "404"):
                cache.forget(self.bucket, s3_key)
            if self._error_code(exc) in ("NoSuchKey", "404"):
                raise KeyError(
                    f"{key!r} is not present in s3://{self.bucket}/{self.prefix}"
                ) from exc
            raise

    def exists(self, key: str) -> bool:
        """True for present, False for absent; raises for unreadable."""
        from botocore.exceptions import ClientError  # noqa: PLC0415

        try:
            self.client.head_object(Bucket=self.bucket, Key=self._s3_key(key))
            return True
        except ClientError as exc:
            if self._error_code(exc) in ("404", "NoSuchKey"):
                return False
            raise

    def list_keys(self, prefix: str = "") -> Iterator[str]:
        paginator = self.client.get_paginator("list_objects_v2")
        scope = self._s3_key(prefix) if prefix else self.prefix
        for page in paginator.paginate(Bucket=self.bucket, Prefix=scope):
            for obj in page.get("Contents", []):
                yield self._strip(obj["Key"])

    def presigned_url(self, key: str, expires_s: int) -> str:
        """A SigV4 presigned GET, signed with whatever credential this process holds.

        The lifetime is an upper bound: signed by an assumed role, the link stops working when
        that role's session ends.
        """
        self._validated_expiry(expires_s)
        if not self.exists(key):
            raise KeyError(
                f"{key!r} is not present in s3://{self.bucket}/{self.prefix}, so a URL to "
                "it would be a link that 403s under a report claiming a successful render."
            )
        return str(
            self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": self._s3_key(key)},
                ExpiresIn=expires_s,
            )
        )

    def etag(self, key: str) -> str:
        from botocore.exceptions import ClientError  # noqa: PLC0415

        try:
            head = self.client.head_object(Bucket=self.bucket, Key=self._s3_key(key))
        except ClientError as exc:
            if self._error_code(exc) in ("404", "NoSuchKey"):
                return ETAG_ABSENT
            raise
        return str(head["ETag"]).strip('"')

    def compare_and_swap(self, key: str, expected: str, payload: bytes) -> str:
        """`IfNoneMatch='*'` to create, `IfMatch=<etag>` to replace.

        Some SDK versions report a lost race as `PreconditionFailed` and others as `412`.
        """
        from botocore.exceptions import ClientError  # noqa: PLC0415

        condition = {"IfNoneMatch": "*"} if expected == ETAG_ABSENT else {"IfMatch": expected}
        try:
            resp = self.client.put_object(
                Bucket=self.bucket,
                Key=self._s3_key(key),
                Body=payload,
                ContentType="application/json",
                Metadata={"sha256": sha256_hex(payload)},
                **condition,
            )
        except ClientError as exc:
            conflicts = ("PreconditionFailed", "412", "ConditionalRequestConflict", "409")
            if self._error_code(exc) in conflicts:
                raise PointerConflictError(
                    f"conditional write of {key!r} lost: expected version "
                    f"{expected[:12]!r}. Re-read the pointer and decide."
                ) from exc
            raise
        self._forget_cached(key)
        return str(resp.get("ETag", "")).strip('"')


# ── The write-capturing store (alpha-engine-config-I11012) ──────────────────

#: The scheme :meth:`presigned_url` returns for a key that exists only as a captured write.
#: Not openable on purpose.
CAPTURED_URL_SCHEME = "crucible-dry-run://captured/"


@dataclass(frozen=True)
class CapturedWrite:
    """One write a dry run would have made, recorded instead of performed.

    ``schema_version`` is what the payload itself declares, or ``None``.
    """

    key: str
    method: str
    size_bytes: int
    sha256: str
    schema_version: str | None
    object_lock_mode: str | None = None


class CaptureLedger:
    """The ordered record of what a dry run would have written. One per invocation, not one per
    store.
    """

    def __init__(self) -> None:
        self._writes: list[CapturedWrite] = []

    def record(self, write: CapturedWrite) -> None:
        self._writes.append(write)

    @property
    def writes(self) -> tuple[CapturedWrite, ...]:
        """Every captured write, in order. A key written twice appears twice."""
        return tuple(self._writes)

    @property
    def keys(self) -> tuple[str, ...]:
        """The distinct keys, first-write order. This is the set the
        Closes-when property compares against a real run's written keys."""
        seen: dict[str, None] = {}
        for write in self._writes:
            seen.setdefault(write.key, None)
        return tuple(seen)

    def render(self) -> str:
        """The operator-facing report. One line per write, key first."""
        if not self._writes:
            return "dry_run: no store writes captured — this command would write nothing."
        lines = [f"dry_run: {len(self._writes)} store write(s) captured, none performed:"]
        for write in self._writes:
            schema = write.schema_version or "-"
            lock = f" object_lock={write.object_lock_mode}" if write.object_lock_mode else ""
            lines.append(
                f"  {write.key}  ({write.method}, {write.size_bytes} bytes, schema {schema}){lock}"
            )
        return "\n".join(lines)


#: The ledger shared by every :func:`capturing` store of this invocation, or ``None``, in
#: which case each such store gets its own.
_ACTIVE_LEDGER: CaptureLedger | None = None


def begin_capture() -> CaptureLedger:
    """Declare this invocation's capture ledger and return it.

    Returns the active ledger when there is one, because `crucible weekly --dry-run` enters
    the CLI once per stage. The caller that found none active calls :func:`end_capture`.
    """
    global _ACTIVE_LEDGER
    if _ACTIVE_LEDGER is None:
        _ACTIVE_LEDGER = CaptureLedger()
    return _ACTIVE_LEDGER


def active_capture_ledger() -> CaptureLedger | None:
    """This invocation's ledger, or ``None`` outside a declared capture."""
    return _ACTIVE_LEDGER


def end_capture() -> None:
    """Clear the invocation ledger. Idempotent."""
    global _ACTIVE_LEDGER
    _ACTIVE_LEDGER = None


def _schema_version_of(payload: bytes) -> str | None:
    """The `schema_version` a JSON payload declares, or ``None`` when it declares none, as with
    parquet and YAML.
    """
    if payload[:1] != b"{":
        return None
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict):
        return None
    version = document.get("schema_version")
    return version if isinstance(version, str) else None


_CAPTURING_CLASS_CACHE: dict[type, type] = {}


def _capturing_class(base: type) -> type:
    """A subclass of ``base`` that records every :data:`Store.MUTATORS` call and serves the
    recorded bytes back to its readers.

    There is no flag: the overrides contain no path to the backend's own write. It is a
    subclass for the same reason as :func:`_read_only_class`.

    Reads consult the recorded writes first and then the real backend, because jobs read back
    what they wrote. `compare_and_swap` still raises on a version mismatch.
    """
    cached = _CAPTURING_CLASS_CACHE.get(base)
    if cached is not None:
        return cached

    def _capture(
        self: Any,
        key: str,
        payload: bytes,
        *,
        method: str,
        object_lock_mode: str | None = None,
    ) -> None:
        # Refuse what the real run would refuse.
        self._assert_writable_key(key)
        self._captured_bytes[key] = payload
        self._capture_ledger.record(
            CapturedWrite(
                key=key,
                method=method,
                size_bytes=len(payload),
                sha256=sha256_hex(payload),
                schema_version=_schema_version_of(payload),
                object_lock_mode=object_lock_mode,
            )
        )

    def put_bytes(
        self: Any,
        key: str,
        payload: bytes,
        *,
        object_lock_mode: str | None = None,
        object_lock_retain_until: dt.datetime | None = None,
    ) -> str:
        _capture(self, key, payload, method="put_bytes", object_lock_mode=object_lock_mode)
        return sha256_hex(payload)

    def compare_and_swap(self: Any, key: str, expected: str, payload: bytes) -> str:
        current = self.etag(key)
        if current != expected:
            raise PointerConflictError(
                f"{key!r} is at version {current[:12]!r}, not the expected "
                f"{expected[:12]!r}. This is a DRY RUN: the conflict is real — the "
                "pointer in the store really is at another version — and the real run "
                "would take it too."
            )
        _capture(self, key, payload, method="compare_and_swap")
        return sha256_hex(payload)

    def get_bytes(self: Any, key: str) -> bytes:
        staged = self._captured_bytes.get(key)
        if staged is not None:
            return staged
        return base.get_bytes(self, key)

    def exists(self: Any, key: str) -> bool:
        return key in self._captured_bytes or base.exists(self, key)

    def etag(self: Any, key: str) -> str:
        staged = self._captured_bytes.get(key)
        if staged is not None:
            # Only ever compared with itself, inside this dry run.
            return sha256_hex(staged)
        return base.etag(self, key)

    def list_keys(self: Any, prefix: str = "") -> Iterator[str]:
        seen: set[str] = set()
        for key in base.list_keys(self, prefix):
            seen.add(key)
            yield key
        for key in sorted(self._captured_bytes):
            if key.startswith(prefix) and key not in seen:
                yield key

    def presigned_url(self: Any, key: str, expires_s: int) -> str:
        if key in self._captured_bytes:
            # Checked as the backend checks it.
            self._validated_expiry(expires_s)
            return f"{CAPTURED_URL_SCHEME}{key}"
        return base.presigned_url(self, key, expires_s)

    namespace = {
        "put_bytes": put_bytes,
        "compare_and_swap": compare_and_swap,
        "get_bytes": get_bytes,
        "exists": exists,
        "etag": etag,
        "list_keys": list_keys,
        "presigned_url": presigned_url,
    }
    missing = set(Store.MUTATORS) - set(namespace)
    if missing:
        # A new mutator without an override here would reach the real backend under `--dry-run`.
        raise RuntimeError(
            f"crucible.store.capturing has no override for {sorted(missing)}, which "
            "Store.MUTATORS declares. A mutator with no capture override writes to the "
            "real backend under --dry-run."
        )
    cls = type(f"Capturing{base.__name__}", (base,), namespace)
    _CAPTURING_CLASS_CACHE[base] = cls
    return cls


def capturing(store: Store, *, ledger: CaptureLedger | None = None) -> Store:
    """``store``, with its writes recorded instead of performed. What `--dry-run` resolves.

    A dry run on a :func:`read_only` store stops at its first write and so cannot fail the
    way the real run fails (`alpha-engine-config-I11012`). `read_only` stays for real runs
    that must not write, such as `crucible gate` without `--publish`.

    ``ledger`` defaults to this invocation's ledger, or to a private one outside
    :func:`begin_capture`.
    """
    cls = _capturing_class(type(store))
    wrapped = object.__new__(cls)
    wrapped.__dict__.update(store.__dict__)
    wrapped._captured_bytes = {}
    wrapped._capture_ledger = ledger or active_capture_ledger() or CaptureLedger()
    return wrapped


def is_capturing(store: Any) -> bool:
    """Whether ``store`` records its writes instead of performing them."""
    return isinstance(getattr(store, "_capture_ledger", None), CaptureLedger)


def capture_ledger_of(store: Any) -> CaptureLedger | None:
    """``store``'s ledger, or ``None`` when it is not a capturing store."""
    ledger = getattr(store, "_capture_ledger", None)
    return ledger if isinstance(ledger, CaptureLedger) else None


def resolve_store_uri(uri: str | None) -> str:
    """The store URI a caller actually gets: `--store` or `$CRUCIBLE_STORE`."""
    target = uri or os.environ.get("CRUCIBLE_STORE")
    if not target:
        raise ValueError(
            "no store: pass --store s3://bucket/prefix or a directory path, or set "
            "CRUCIBLE_STORE. There is no default production bucket on purpose — a job "
            "that wrote to production because a flag was missing is noticed once."
        )
    return target


def parse_store_scheme(uri: str) -> tuple[str, str]:
    """Classify ``uri``'s scheme: ``("s3", rest)`` or ``("local", uri)``.

    ``rest`` is what follows ``s3://``. Any other ``://`` scheme raises: read as a directory
    name, it would write a production run into a folder and report success. `open_store` and
    `crucible.config.store_from_uri` share this and differ in how they build the path.
    """
    if uri.startswith("s3://"):
        return "s3", uri[len("s3://") :]
    if "://" in uri:
        scheme = uri.split("://", 1)[0]
        raise ValueError(
            f"unsupported store scheme {scheme!r} in {uri!r}. The supported "
            "backends are `s3://bucket/prefix` and a local directory path; an "
            "unknown scheme is a typo, and reading it as a directory name would "
            "write a production run into a folder named after the scheme and "
            "report success."
        )
    return "local", uri


def open_store(uri: str | None, *, dry_run: bool = False) -> Store:
    """`s3://bucket/prefix` or a directory path, resolved to a backend.

    The default is `CRUCIBLE_STORE`. There is no built-in production bucket: a missing flag
    must not write to production.

    ``dry_run=True`` returns the backend wrapped by :func:`capturing`. Every CLI handler
    resolves its store here or through `crucible.config.Settings.store`, so `--dry-run` holds
    for every job, whether or not its own body checks the flag.
    """
    target = resolve_store_uri(uri)
    kind, rest = parse_store_scheme(target)
    if kind == "s3":
        bucket, _, prefix = rest.partition("/")
        store: Store = S3Store(bucket, prefix)
    else:
        store = LocalStore(target, create=not dry_run)
    store = with_read_through(store)
    return capturing(store) if dry_run else store


#: The environment variable that turns on :class:`ReadThroughStore`. Set on staging boxes
#: only, to the production store whose history staging reads (`alpha-engine-config-I13900`).
READ_THROUGH_URI_ENV = "CRUCIBLE_READ_THROUGH_URI"
#: The first trading day staging computes for itself. A key dated on or after it never falls
#: back.
READ_THROUGH_BEFORE_ENV = "CRUCIBLE_READ_THROUGH_BEFORE"
#: The prefixes whose keys may be read through: research history only. Never `runs/`,
#: `champions/`, `trader/`, `releases/` or any other record a job checks to decide whether it
#: already ran, or staging would skip its own work and file production's result as its own.
READ_THROUGH_PREFIXES: tuple[str, ...] = (
    "data/",
    "features/",
    "universe/",
    "arm_predictions/",
    "experiments/",
)
#: What staging writes itself under `experiments/`, and so never reads through: verdicts,
#: which `explain` traces to the run that made them, and the event feed, which `promote`
#: extends by compare-and-swap against a version of its own store.
GRADED_OUTPUTS: tuple[str, ...] = (
    "/verdict.json",
    "/cross_section_settled.json",
    "/events.jsonl",
)
#: History where production wins over a staging copy of the same key, before the cutoff.
#: Staging's early copies of these cover only a part of the universe. `experiments/` is not
#: here: those are staging's own records.
PROD_WINS_PREFIXES: tuple[str, ...] = ("data/", "features/", "universe/", "arm_predictions/")
_KEY_DAY = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


class ReadThroughWriteError(ValueError):
    """A conditional write in staging named a version read from prod."""


class ReadThroughStore(Store):
    """Staging's store, reading the research history it never computed from production.

    Every write goes to ``primary``. A read of a key under :data:`READ_THROUGH_PREFIXES`,
    dated before ``before`` or without a date, falls back to ``fallback`` when ``primary``
    lacks it, and a listing returns both. Every other key is ``primary``'s alone.
    """

    def __init__(self, primary: Store, fallback: Store, *, before: str) -> None:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", before):
            raise ValueError(f"{READ_THROUGH_BEFORE_ENV} must be YYYY-MM-DD, not {before!r}")
        self.primary = primary
        self.fallback = fallback
        self.before = before

    def _may_fall_back(self, key: str) -> bool:
        if not key.startswith(READ_THROUGH_PREFIXES):
            return False
        if key.endswith(GRADED_OUTPUTS):
            return False
        day = _KEY_DAY.search(key)
        return day is None or day.group(1) < self.before

    def put_bytes(
        self,
        key: str,
        payload: bytes,
        *,
        object_lock_mode: str | None = None,
        object_lock_retain_until: dt.datetime | None = None,
    ) -> str:
        return self.primary.put_bytes(
            key,
            payload,
            object_lock_mode=object_lock_mode,
            object_lock_retain_until=object_lock_retain_until,
        )

    def compare_and_swap(self, key: str, expected: str, payload: bytes) -> str:
        """Conditional write to ``primary``, refused on a version read from ``fallback``.

        ``primary`` could never match such a version, and its answer would look like a lost race
        that a caller retries for ever.
        """
        if expected != ETAG_ABSENT:
            own = self.primary.etag(key)
            if expected != own and expected == self.fallback.etag(key):
                raise ReadThroughWriteError(
                    f"conditional write of {key!r} names prod's version {expected[:12]!r}, "
                    "read through from the fallback store; staging cannot write against a "
                    "version it does not hold. A key staging writes by compare-and-swap is "
                    "staging's own record: exclude it from read-through "
                    "(GRADED_OUTPUTS / READ_THROUGH_PREFIXES)."
                )
        return self.primary.compare_and_swap(key, expected, payload)

    def _assert_writable_key(self, key: str) -> None:
        self.primary._assert_writable_key(key)  # noqa: SLF001 - same interface, delegated

    def _prod_wins(self, key: str) -> bool:
        return key.startswith(PROD_WINS_PREFIXES) and self._may_fall_back(key)

    def get_bytes(self, key: str) -> bytes:
        if self._prod_wins(key):
            try:
                return self.fallback.get_bytes(key)
            except KeyError:
                return self.primary.get_bytes(key)
        try:
            return self.primary.get_bytes(key)
        except KeyError:
            if not self._may_fall_back(key):
                raise
        return self.fallback.get_bytes(key)

    def exists(self, key: str) -> bool:
        if self.primary.exists(key):
            return True
        return self._may_fall_back(key) and self.fallback.exists(key)

    def etag(self, key: str) -> str:
        if self._prod_wins(key):
            tag = self.fallback.etag(key)
            return tag if tag != ETAG_ABSENT else self.primary.etag(key)
        tag = self.primary.etag(key)
        if tag != ETAG_ABSENT or not self._may_fall_back(key):
            return tag
        return self.fallback.etag(key)

    def presigned_url(self, key: str, expires_s: int) -> str:
        return self.primary.presigned_url(key, expires_s)

    def list_keys(self, prefix: str = "") -> Iterator[str]:
        seen: set[str] = set()
        for key in self.primary.list_keys(prefix):
            seen.add(key)
            yield key
        for scope in READ_THROUGH_PREFIXES:
            if scope.startswith(prefix):
                query = scope
            elif prefix.startswith(scope):
                query = prefix
            else:
                continue
            for key in self.fallback.list_keys(query):
                if key not in seen and self._may_fall_back(key):
                    seen.add(key)
                    yield key


def with_read_through(store: Store) -> Store:
    """``store`` wrapped by :class:`ReadThroughStore` when the environment asks for it.

    Both variables or neither: without a cutoff, staging would read production for the days
    it is being graded on.
    """
    uri = os.environ.get(READ_THROUGH_URI_ENV, "")
    before = os.environ.get(READ_THROUGH_BEFORE_ENV, "")
    if not uri and not before:
        return store
    if not uri or not before:
        raise ValueError(
            f"set both {READ_THROUGH_URI_ENV} and {READ_THROUGH_BEFORE_ENV}, or neither "
            f"(got {READ_THROUGH_URI_ENV}={uri!r}, {READ_THROUGH_BEFORE_ENV}={before!r})"
        )
    kind, rest = parse_store_scheme(uri)
    if kind != "s3":
        fallback: Store = LocalStore(uri, create=False)
    else:
        bucket, _, prefix = rest.partition("/")
        fallback = S3Store(bucket, prefix)
    return ReadThroughStore(store, fallback, before=before)
