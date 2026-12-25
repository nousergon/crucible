"""Where the store, the strategy tree and the price source come from (plan §4.11, §4.12, principle
8).

**No literal bucket, prefix or path appears anywhere in the package**, because this repository is
public. Each value has one resolution order: explicit argument, then environment variable, then
the declared default:

* the **store** (`--store` / ``CRUCIBLE_STORE``): an ``s3://bucket/prefix`` URI or a directory
  path;
* the **strategy tree** (``--strategy-dir`` / ``CRUCIBLE_STRATEGY_DIR``): a checkout; absent,
  arms are read from the store under ``strategy/current/``, which is what a spot instance sees;
* the **ArcticDB bucket** (``CRUCIBLE_ARCTIC_BUCKET``): the production price source;
* the **declared universe** (``CRUCIBLE_UNIVERSE_URI``): the document the data jobs measure
  coverage against without ``--symbols`` (:mod:`crucible.data.universe`);
* the **CloudTrail archive** (``CRUCIBLE_CLOUDTRAIL_ARCHIVE``): what the autonomy gate reads;
* the **stack name** (``CRUCIBLE_STACK``): the CloudFormation stack the tag audit and
  `crucible.autonomy.machine_principals` both read.

:attr:`Settings.origins` records where each value came from, so `explain` can report *why* a run
read what it read.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crucible.llm import DEFAULT_LLM_CAP_USD, DEFAULT_LLM_CAP_USD_MEASURED
from crucible.store import (
    LocalStore,
    S3Store,
    Store,
    capturing,
    parse_store_scheme,
    with_read_through,
)

__all__ = [
    "CLOUDTRAIL_ARCHIVE_VAR",
    "DEFAULT_ARCTIC_BUCKET",
    "DEFAULT_AUTONOMY_RESERVED_EVENTS",
    "DEFAULT_CLOUDTRAIL_ARCHIVE",
    "CLOUDTRAIL_DAY_CACHE_VAR",
    "DEFAULT_CLOUDTRAIL_DAY_CACHE",
    "DEFAULT_CONSOLE_URL",
    "DEFAULT_IAC_DECLARED_INVENTORY_PARAM",
    "DEFAULT_STACK_NAME",
    "DEFAULT_LLM_CAP_USD",
    "DEFAULT_LLM_CAP_USD_MEASURED",
    "DEFAULT_STORE_URI",
    "DEFAULT_UNIVERSE_URI",
    "STRATEGY_PREFIX",
    "Settings",
    "settings",
    "store_from_uri",
]

#: **There is no default store, deliberately**: a job must not write to production because a flag
#: was missing. :meth:`Settings.store` refuses with the same message `open_store` uses.
DEFAULT_STORE_URI: str | None = None

#: **No default, deliberately**: the bucket name is an infrastructure identifier this public
#: repository may not hold. `ArcticPriceSource.__init__` raises on an empty bucket.
DEFAULT_ARCTIC_BUCKET = ""

#: **No default, deliberately**: the value is an `s3://` URI this public repository may not hold,
#: and an empty one must keep producing `UndeclaredUniverseError` rather than a guessed document.
DEFAULT_UNIVERSE_URI = ""

#: The strategy tree's home inside the store. `current` is a pointer prefix: a strategy change syncs
#: a new tree, and the run manifest records that tree's hash as an input.
STRATEGY_PREFIX = "strategy/current"

#: The CloudFormation stack the tag audit reads. One name, here, so a second account is one
#: variable.
DEFAULT_STACK_NAME = "crucible-v2"

#: Named once, so `crucible.gate.GATE_REQUIRED_ENV` cannot drift from what `_resolve` reads.
CLOUDTRAIL_ARCHIVE_VAR = "CRUCIBLE_CLOUDTRAIL_ARCHIVE"

#: Empty, and NOT a guess: `crucible.autonomy` raises `ArchiveMissingError` on it. `crucible gate`
#: and `gate.close` refuse at startup when the variable is unset
#: (`crucible.gate.missing_required_env`), so a laptop without it cannot overwrite a correct reading
#: with UNMEASURABLE.
DEFAULT_CLOUDTRAIL_ARCHIVE = ""

#: Names the per-day CloudTrail result cache (`crucible.autonomy.configured_day_cache`).
CLOUDTRAIL_DAY_CACHE_VAR = "CRUCIBLE_CLOUDTRAIL_DAY_CACHE"

#: Empty: no cache. An `s3://bucket/prefix` URI, set per WORKFLOW and never defaulted, because a
#: cache one identity writes must not become another's grading input.
DEFAULT_CLOUDTRAIL_DAY_CACHE = ""

#: The SSM parameter `crucible.iac_conformance.declared_inventory_from_ssm` reads. **No default,
#: deliberately**: an infrastructure identifier, set by an operator outside the template it is
#: checked against. Empty means UNMEASURABLE, never "zero roles declared".
DEFAULT_IAC_DECLARED_INVENTORY_PARAM = ""

#: The fleet console's base URL, scheme and host with no trailing slash. Empty by default because a
#: hostname is an infrastructure identifier; unset, the morning report links the presigned page and
#: SAYS so.
DEFAULT_CONSOLE_URL = ""

#: The CloudTrail `eventName`s the monthly autonomy count EXCLUDES although they are human and
#: mutating (§11 row 9). Empty by default and set in CONFIG, so widening the list is auditable and
#: not a literal here. Applied after the machine-principal allowlist
#: (`crucible.autonomy.count_operator_actions`).
DEFAULT_AUTONOMY_RESERVED_EVENTS = ""


@dataclass(frozen=True)
class Settings:
    """One resolved configuration, with the provenance of every value."""

    #: `None` when nothing resolved it. Not an error at resolution time, because some commands need
    #: no store; :meth:`store` refuses instead.
    store_uri: str | None
    arctic_bucket: str
    strategy_dir: Path | None
    #: See :data:`DEFAULT_UNIVERSE_URI`. Empty means the data jobs refuse.
    universe_uri: str = DEFAULT_UNIVERSE_URI
    cloudtrail_archive: str = DEFAULT_CLOUDTRAIL_ARCHIVE
    #: See :data:`DEFAULT_CLOUDTRAIL_DAY_CACHE`. Empty means no cache.
    cloudtrail_day_cache: str = DEFAULT_CLOUDTRAIL_DAY_CACHE
    stack_name: str = DEFAULT_STACK_NAME
    #: See :data:`DEFAULT_IAC_DECLARED_INVENTORY_PARAM`.
    iac_declared_inventory_param: str = DEFAULT_IAC_DECLARED_INVENTORY_PARAM
    #: See :data:`DEFAULT_CONSOLE_URL`. Read by `crucible.morning` only.
    console_url: str = DEFAULT_CONSOLE_URL
    #: See :data:`DEFAULT_AUTONOMY_RESERVED_EVENTS`. Resolved from a comma-separated variable. Empty
    #: is a valid exclusion list, unlike an empty :attr:`cloudtrail_archive`, which is refused.
    autonomy_reserved_events: tuple[str, ...] = ()
    origins: dict[str, str] = field(default_factory=dict)
    #: The per-weekly-run LLM spend ceiling, in USD (plan §2 row 3). `crucible.llm.SpendCap` refuses
    #: the call that would cross it before the provider is reached.
    llm_cap_usd: float = DEFAULT_LLM_CAP_USD
    #: Tracks `crucible.llm.DEFAULT_LLM_CAP_USD_MEASURED`, and ONLY that: whether the default comes
    #: from a measured cost. An operator override never flips it, because an assertion is not a
    #: measurement; the override's provenance is in ``origins["llm_cap_usd"]``.
    llm_cap_usd_measured: bool = False
    #: Set from `--dry-run` at resolution, so every handler's store is read-only without threading
    #: the flag.
    dry_run: bool = False

    def store(self) -> Store:
        """The resolved store, or the same refusal `crucible.store.open_store` gives.

        Wrapped by :func:`crucible.store.capturing` when :attr:`dry_run` is set, as
        `open_store(..., dry_run=True)` does, so neither entry point can write for real in a dry
        run.
        """
        if not self.store_uri:
            raise ValueError(
                "no store was resolved. Pass `--store s3://bucket/prefix` or a "
                "directory path, or set CRUCIBLE_STORE. There is deliberately no "
                "hardcoded production bucket fallback — a job that wrote to "
                "production because a flag was missing is noticed once."
            )
        resolved = with_read_through(store_from_uri(self.store_uri))
        return capturing(resolved) if self.dry_run else resolved

    def cloudtrail_bucket_prefix(self) -> tuple[str, str]:
        """The archive URI split into bucket and prefix, or ("", "") if unset."""
        if not self.cloudtrail_archive:
            return "", ""
        rest = self.cloudtrail_archive.removeprefix("s3://").strip("/")
        bucket, _, prefix = rest.partition("/")
        return bucket, prefix

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_uri": self.store_uri,
            "arctic_bucket": self.arctic_bucket,
            "universe_uri": self.universe_uri,
            "cloudtrail_archive": self.cloudtrail_archive,
            "cloudtrail_day_cache": self.cloudtrail_day_cache,
            "stack_name": self.stack_name,
            "iac_declared_inventory_param": self.iac_declared_inventory_param,
            "console_url": self.console_url,
            "autonomy_reserved_events": list(self.autonomy_reserved_events),
            "strategy_dir": str(self.strategy_dir) if self.strategy_dir else None,
            "llm_cap_usd": self.llm_cap_usd,
            "llm_cap_usd_measured": self.llm_cap_usd_measured,
            "origins": dict(self.origins),
        }


def _resolve(explicit: str | None, variable: str, default: str | None) -> tuple[Any, str]:
    if explicit:
        return explicit, "argument"
    from_environment = os.environ.get(variable)
    if from_environment:
        return from_environment, f"environ:{variable}"
    return default, "default" if default is not None else "unresolved"


def settings(
    *,
    store_uri: str | None = None,
    arctic_bucket: str | None = None,
    strategy_dir: str | os.PathLike[str] | None = None,
    universe_uri: str | None = None,
    llm_cap_usd: float | None = None,
    cloudtrail_archive: str | None = None,
    cloudtrail_day_cache: str | None = None,
    stack_name: str | None = None,
    console_url: str | None = None,
    autonomy_reserved_events: str | None = None,
    iac_declared_inventory_param: str | None = None,
    dry_run: bool = False,
) -> Settings:
    """Resolve configuration once, and record where each value came from."""
    origins: dict[str, str] = {}
    resolved_store, origins["store_uri"] = _resolve(store_uri, "CRUCIBLE_STORE", DEFAULT_STORE_URI)
    resolved_arctic, origins["arctic_bucket"] = _resolve(
        arctic_bucket, "CRUCIBLE_ARCTIC_BUCKET", DEFAULT_ARCTIC_BUCKET
    )
    resolved_universe, origins["universe_uri"] = _resolve(
        universe_uri, "CRUCIBLE_UNIVERSE_URI", DEFAULT_UNIVERSE_URI
    )
    resolved_cap, origins["llm_cap_usd"] = _resolve(
        None if llm_cap_usd is None else str(llm_cap_usd),
        "CRUCIBLE_LLM_CAP_USD",
        str(DEFAULT_LLM_CAP_USD),
    )
    resolved_archive, origins["cloudtrail_archive"] = _resolve(
        cloudtrail_archive, CLOUDTRAIL_ARCHIVE_VAR, DEFAULT_CLOUDTRAIL_ARCHIVE
    )
    resolved_day_cache, origins["cloudtrail_day_cache"] = _resolve(
        cloudtrail_day_cache, CLOUDTRAIL_DAY_CACHE_VAR, DEFAULT_CLOUDTRAIL_DAY_CACHE
    )
    resolved_stack, origins["stack_name"] = _resolve(
        stack_name, "CRUCIBLE_STACK", DEFAULT_STACK_NAME
    )
    resolved_console, origins["console_url"] = _resolve(
        console_url, "CRUCIBLE_CONSOLE_URL", DEFAULT_CONSOLE_URL
    )
    resolved_reserved, origins["autonomy_reserved_events"] = _resolve(
        autonomy_reserved_events,
        "CRUCIBLE_AUTONOMY_RESERVED_EVENTS",
        DEFAULT_AUTONOMY_RESERVED_EVENTS,
    )
    reserved_events = tuple(
        sorted({name.strip() for name in (resolved_reserved or "").split(",") if name.strip()})
    )
    resolved_iac_param, origins["iac_declared_inventory_param"] = _resolve(
        iac_declared_inventory_param,
        "CRUCIBLE_IAC_DECLARED_INVENTORY_PARAM",
        DEFAULT_IAC_DECLARED_INVENTORY_PARAM,
    )
    raw_dir = strategy_dir or os.environ.get("CRUCIBLE_STRATEGY_DIR")
    if raw_dir:
        origins["strategy_dir"] = "argument" if strategy_dir else "environ:CRUCIBLE_STRATEGY_DIR"
        resolved_dir: Path | None = Path(raw_dir).expanduser()
    else:
        origins["strategy_dir"] = f"store:{STRATEGY_PREFIX}"
        resolved_dir = None
    # A code-level fact nothing at runtime can flip; see :attr:`Settings.llm_cap_usd_measured`.
    cap_measured = DEFAULT_LLM_CAP_USD_MEASURED
    return Settings(
        store_uri=resolved_store,
        arctic_bucket=resolved_arctic,
        strategy_dir=resolved_dir,
        universe_uri=resolved_universe,
        cloudtrail_archive=resolved_archive,
        cloudtrail_day_cache=resolved_day_cache or DEFAULT_CLOUDTRAIL_DAY_CACHE,
        stack_name=resolved_stack,
        console_url=resolved_console.rstrip("/") if resolved_console else DEFAULT_CONSOLE_URL,
        autonomy_reserved_events=reserved_events,
        iac_declared_inventory_param=resolved_iac_param or DEFAULT_IAC_DECLARED_INVENTORY_PARAM,
        llm_cap_usd=_positive_cap(resolved_cap, origins["llm_cap_usd"]),
        llm_cap_usd_measured=cap_measured,
        origins=origins,
        dry_run=dry_run,
    )


def _positive_cap(raw: str, origin: str) -> float:
    """The cap as a positive float, or a refusal naming where it came from. A malformed or
    non-positive cap RAISES rather than falling back to the default.
    """
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"the LLM cap {raw!r} (from {origin}) is not a number. It is USD per weekly "
            "run; a cap that cannot be parsed is not a cap."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"the LLM cap {value} (from {origin}) must be positive. A run budget of zero "
            "is expressed by registering no call sites, not by a ceiling no call clears."
        )
    return value


def store_from_uri(uri: str) -> Store:
    """``s3://bucket/prefix`` to an :class:`S3Store`; anything else to a directory.

    `crucible.store.parse_store_scheme` classifies the scheme, as it does for `open_store`. An
    unknown scheme RAISES: read as a directory name, it would write a production run into a local
    folder and report success.
    """
    kind, rest = parse_store_scheme(uri)
    if kind == "s3":
        stripped = rest.strip("/")
        if not stripped:
            raise ValueError(f"{uri!r} names no bucket")
        bucket, _, prefix = stripped.partition("/")
        return S3Store(bucket=bucket, prefix=prefix)
    return LocalStore(Path(uri).expanduser())
