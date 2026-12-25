"""The run manifest: the one record every job writes, and its validator (plan §4.2, §9.2).

A manifest is the durable artifact a verdict is reconstructed from, and what the two page
conditions read (§4.6). Enforced here:

1. **Two statuses, exhaustively**, `ok` or `failed`, with a `reason` exactly on failure.
2. **Trading day is the key.** `calendar_date` is a separate field and never a key.
3. **All five signal classes in one document**, under one `run_id`.

A `run_manifest.v2` document is validated through `crucible.models.RunManifestV2`, from
which the published schema is generated. `run_manifest.v1` is FROZEN and is checked
against its own schema file.

**The money-path hash chain (`alpha-engine-config-I10414`, plan §9.5).**
:func:`write_manifest` is the single writer. A run that wrote a money-path artifact
(:data:`MONEY_PATH_PREDICATES`) joins a chain in which every record carries the sha256 of
its predecessor's *stored bytes*. :func:`crucible.explain.verify_money_path_chain` walks it.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator
from pydantic import ValidationError as PydanticValidationError

from crucible.documents import load_store_document
from crucible.keys import (  # noqa: F401 - manifest_key/manifest_prefix re-exported
    RUNS_ROOT,
    champion_key,
    execution_shortfall_key,
    holdout_unseal_prefix,
    is_manifest_key,
    manifest_key,
    manifest_prefix,
    money_path_claim_key,
    predictions_key,
    slot_bench_key,
    strategy_holdout_key,
    trader_reconciliation_key,
)
from crucible.models import RunManifestV2
from crucible.store import ETAG_ABSENT, PointerConflictError, Store, sha256_hex

#: The version every producer writes TODAY. v2 is v1 plus the REQUIRED `run_mode`
#: (`alpha-engine-config-I9918`). A document is checked against the version it declares, so v1
#: manifests stay valid as v1 and are never rewritten: backfilling one would invent a
#: `run_mode` that nobody observed.
RUN_MANIFEST_SCHEMA_VERSION = "run_manifest.v2"

#: Frozen. No producer writes it, but objects written under it are still read.
PREDECESSOR_SCHEMA_VERSION = "run_manifest.v1"

SCHEMA_DIR = Path(__file__).parent / "schemas"

#: Every version this package can check a document against, newest first.
SCHEMA_PATHS: dict[str, Path] = {
    RUN_MANIFEST_SCHEMA_VERSION: SCHEMA_DIR / "run_manifest.v2.json",
    PREDECESSOR_SCHEMA_VERSION: SCHEMA_DIR / "run_manifest.v1.json",
}

SCHEMA_PATH = SCHEMA_PATHS[RUN_MANIFEST_SCHEMA_VERSION]

#: The exhaustive status set. There is no third state.
STATUSES: tuple[str, ...] = ("ok", "failed")

#: The declared transient-retry class (§11 risk 2). A failure outside it pages immediately. It
#: grows only by PR with the failure named.
TRANSIENT_RETRY_REASONS: tuple[str, ...] = (
    "spot_interruption",
    "provider_5xx",
    "provider_timeout",
    "s3_throttling",
)


class ManifestValidationError(ValueError):
    """A manifest that does not conform. Always raised: an invalid manifest read as valid is
    worse than none.
    """


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    """The CURRENT run-manifest schema, as a dict.

    A test that mutates what this returns must call ``load_schema.cache_clear()``.
    """
    return load_schema_for(RUN_MANIFEST_SCHEMA_VERSION)


@lru_cache(maxsize=len(SCHEMA_PATHS))
def load_schema_for(version: str) -> dict[str, Any]:
    """The run-manifest schema for ``version``. An unknown version is refused, never checked
    against the newest schema.
    """
    path = SCHEMA_PATHS.get(version)
    if path is None:
        raise ManifestValidationError(
            f"run manifest declares schema_version {version!r}; this build carries "
            f"{sorted(SCHEMA_PATHS)}. A document whose contract this process does not "
            "ship cannot be checked, and an unchecked manifest read as valid is worse "
            "than none."
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"run manifest schema missing at {path}. It ships inside the "
            "package; a missing schema means a broken build, not a degraded run."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=len(SCHEMA_PATHS))
def _validator(version: str) -> Draft202012Validator:
    """A checked validator per version.

    A test that mutates a schema must clear FIVE caches, or it grades the file on disk: this
    one, :func:`load_schema`, :func:`load_schema_for`, and
    `crucible.gate._manifest_property_names` and `_manifest_status_values`.
    """
    schema = load_schema_for(version)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate(manifest: dict[str, Any]) -> None:
    """Raise :class:`ManifestValidationError` unless ``manifest`` conforms.

    **Checked, strictly, against the version the document itself declares**
    (`alpha-engine-config-I9918`): the current one through `crucible.models.RunManifestV2`, v1
    against its JSON Schema. Every error is reported, not just the first.
    """
    declared = manifest.get("schema_version")
    if not isinstance(declared, str):
        raise ManifestValidationError(
            f"run manifest declares no schema_version (got {declared!r}). The version "
            "is what says which contract the document was written to; a consumer that "
            "cannot read it refuses the document rather than guessing."
        )
    if declared == RUN_MANIFEST_SCHEMA_VERSION:
        try:
            RunManifestV2.model_validate(manifest)
        except PydanticValidationError as exc:
            detail = "\n".join(
                f"  - {'/'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ManifestValidationError(
                f"run manifest does not conform to {declared}:\n{detail}"
            ) from exc
        return
    errors = sorted(_validator(declared).iter_errors(manifest), key=lambda e: list(e.absolute_path))
    if not errors:
        return
    detail = "\n".join(
        f"  - {'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors
    )
    raise ManifestValidationError(f"run manifest does not conform to {declared}:\n{detail}")


def read_manifest(
    store: Any, job: str, trading_day: str, *, discriminator: str | None = None
) -> dict[str, Any]:
    """Read and validate one manifest from ``store``.

    Raises :class:`KeyError` when the manifest is absent and never returns ``None``, because
    absence is one of the two page conditions (§4.6).
    """
    document = load_store_document(
        store, manifest_key(job, trading_day, discriminator=discriminator)
    )
    validate(document)
    return document


# ── The money-path hash chain (alpha-engine-config-I10414, plan §9.5) ───────

#: What "on the money path" means, as predicates over a store key. They are built from
#: `crucible.keys` functions, because a restated prefix drifts the day a prefix moves.
#:
#: The champion contract the trader reads and the sealed holdout decide where money goes on
#: the harness side. On the trader's side (plan §9.5) the set holds the daily broker
#: RECONCILIATION and the per-session EXECUTION SHORTFALL, which carries the real fills.
#:
#: **Deliberately NOT chained:** the shadow books, which are simulated and which no money
#: follows, and the broker statement, whose hash is already in the reconciliation's manifest.
#: The NAV series joins when it has a key.
#:
#: `tests/test_money_path_chain.py` pins the membership in both directions. This is not a
#: suppression list (`AGENTS.md` rule 4): it only ADMITS keys to a check.
MONEY_PATH_PREDICATES: tuple[Callable[[str], bool], ...] = (
    # The four champion pointers — the trader's whole read surface.
    lambda key: key in {champion_key(slot) for slot in ("u", "r", "m", "s")},
    # A ruled slot bench: it decides that the M champion's alpha reaches the book at weight ZERO
    # (`alpha-engine-config-I12024`).
    lambda key: key in {slot_bench_key(slot) for slot in ("u", "r", "m", "s")},
    # The champion's serving feed for one trading day. Matched by rebuilding the key from the day
    # it claims, so `arm_predictions/` can never match by sharing a prefix.
    lambda key: (
        key == predictions_key(key.rsplit("/", 1)[-1].removesuffix(".json"))
        if key.endswith(".json")
        else False
    ),
    # The sealed holdout, which every grading that reaches the money path is measured outside of.
    lambda key: key == strategy_holdout_key(),
    # Every unseal audit record: WHO ruled, on WHICH session, unsealing WHAT.
    lambda key: key.startswith(holdout_unseal_prefix()),
    # The trader's broker reconciliation and its fills, matched the same way. `_day_key_matches`
    # answers no for a day that is not a date instead of raising.
    lambda key: _day_key_matches(key, trader_reconciliation_key),
    lambda key: _day_key_matches(key, execution_shortfall_key),
)


def _day_key_matches(key: str, helper: Callable[[str], str]) -> bool:
    """Whether ``key`` is exactly ``helper(day)`` for the day its basename names."""
    if not key.endswith(".json"):
        return False
    day = key.rsplit("/", 1)[-1].removesuffix(".json")
    try:
        return key == helper(day)
    except ValueError:
        return False


class MoneyPathChainError(RuntimeError):
    """The money-path chain could not be extended or could not be verified."""


def on_money_path(key: str) -> bool:
    """Whether ``key`` is a money-path artifact (:data:`MONEY_PATH_PREDICATES`)."""
    return any(predicate(key) for predicate in MONEY_PATH_PREDICATES)


def money_path_writes(manifest: dict[str, Any]) -> tuple[str, ...]:
    """The money-path keys ``manifest`` claims as OUTPUTS, sorted.

    Outputs only: a run that READ the champion pointer has not changed where money goes.

    It tolerates a malformed document, because :func:`money_path_manifests` applies it BEFORE
    validating. A malformed manifest that does claim a money-path key is refused there.
    """
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list):
        return ()
    return tuple(
        sorted(
            {
                output["key"]
                for output in outputs
                if isinstance(output, dict)
                and isinstance(output.get("key"), str)
                and on_money_path(output["key"])
            }
        )
    )


def money_path_manifests(store: Store) -> list[tuple[str, dict[str, Any]]]:
    """Every money-path run manifest in ``store`` as ``(key, manifest)``, oldest first by
    ``(finished, run_id)``. Every ADMITTED document is validated.

    **Membership is decided before validation.** This runs on the WRITE path, so validating
    everything under `runs/` would let one malformed document veto an unrelated run's manifest.

    ``run_id`` breaks a `finished` tie, or one store could give two chains on two reads.
    """
    found: list[tuple[str, dict[str, Any]]] = []
    for candidate in store.list_keys(RUNS_ROOT):
        if not is_manifest_key(candidate):
            continue
        document = load_store_document(store, candidate)
        if not money_path_writes(document):
            continue
        validate(document)
        found.append((candidate, document))
    return sorted(found, key=lambda pair: (pair[1]["finished"], pair[1]["run_id"]))


def digest_of_stored(store: Store, key: str) -> str:
    """The sha256 of what ``store`` actually holds at ``key``.

    **The chain rests on this being a content digest and nothing else.** `Store.etag` is an
    opaque version token that matches a content hash only on the local backend and on S3
    objects not uploaded in parts (`nous-ergon-ops-I1145`). `tests/test_money_path_chain.py`
    asserts that no chain code calls it.
    """
    return sha256_hex(store.get_bytes(key))


def _next_link(
    store: Store, manifest: dict[str, Any], writes: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The link ``manifest`` would carry against the chain as it reads NOW,
    and the head manifest it chains to (``None`` for the genesis)."""
    chain = money_path_manifests(store)
    # A rerun of the same job and day writes the SAME key and replaces that record, so it must
    # not chain to the bytes it is about to overwrite.
    key = manifest_key(
        manifest["job"], manifest["trading_day"], discriminator=manifest.get("discriminator")
    )
    chain = [pair for pair in chain if pair[0] != key]
    if not chain:
        genesis = {
            "index": 0,
            "prev_sha256": None,
            "prev_run_id": None,
            "money_path_writes": list(writes),
        }
        return genesis, None
    head_key, head = chain[-1]
    head_link = head.get("money_path_link")
    if head_link is None:
        raise MoneyPathChainError(
            f"the latest money-path manifest in this store ({head['run_id']} at "
            f"{head_key}) carries no `money_path_link`, so this run has nothing to "
            "chain to. Either it predates the chain — in which case the chain must be "
            "started deliberately against a store whose money-path history is known, "
            "not by silently electing this run the genesis — or the link was removed, "
            "which is the tamper this record exists to make visible."
        )
    link = {
        "index": head_link["index"] + 1,
        "prev_sha256": digest_of_stored(store, head_key),
        "prev_run_id": head["run_id"],
        "money_path_writes": list(writes),
    }
    return link, head


# ── Index claims: one writer per chain index (alpha-engine-config-I12020) ───
#
# Reading the head and writing `head.index + 1` is a read-modify-write, and the manifests
# live at DIFFERENT keys, so two concurrent writers could take one index and fork the chain.
# So before a money-path manifest is written, its writer creates
# `money_path_claim_key(index)` with create-if-absent. Exactly one can. The loser re-reads
# the head and claims the next index, a bounded number of times.

#: How many times :func:`write_manifest` tries to claim the next index. A winner writes its
#: manifest within milliseconds of its claim, so six attempts (about 7.75 s of backoff)
#: absorb several concurrent writers.
MONEY_PATH_CLAIM_ATTEMPTS = 6

#: The first retry's sleep; each later one doubles it.
MONEY_PATH_CLAIM_BACKOFF_S = 0.25

#: The longest :func:`write_manifest` waits for the wall clock to pass the head's `finished`
#: second (:func:`_ordered_after_head`). A head stamped further ahead is a fault to look at,
#: so the write refuses.
MONEY_PATH_ORDER_MAX_WAIT_S = 5.0

#: The claim object's shape. It says which run took which index, and the exhaustion message
#: below names the holder from it.
MONEY_PATH_CLAIM_SCHEMA_VERSION = "money_path_claim.v1"

_FINISHED_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _parse_finished(value: str) -> dt.datetime:
    try:
        return dt.datetime.strptime(value, _FINISHED_FORMAT).replace(tzinfo=dt.UTC)
    except ValueError as exc:
        raise MoneyPathChainError(
            f"`finished`={value!r} is not a {_FINISHED_FORMAT} UTC instant, so this "
            "write cannot tell whether its record would sort after the chain head."
        ) from exc


def _ordered_after_head(
    candidate: dict[str, Any],
    head: dict[str, Any],
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], dt.datetime],
) -> dict[str, Any]:
    """``candidate``, guaranteed to sort strictly after ``head`` by `(finished, run_id)`.

    The verifier requires that order to equal index order. Two runs finishing in the same
    second sort by `run_id`, which is minted at START, so the loser of an index race can still
    sort first and fork the chain.

    When it would, `finished` is moved FORWARD to the wall clock, waiting at most
    :data:`MONEY_PATH_ORDER_MAX_WAIT_S`. That is a true time: `finished` is when the manifest
    lands. A record that already sorts after the head is returned unchanged.
    """
    if (candidate["finished"], candidate["run_id"]) > (head["finished"], head["run_id"]):
        return candidate
    earliest = _parse_finished(head["finished"])
    if candidate["run_id"] <= head["run_id"]:
        # Same second would sort by run_id, and ours does not sort after.
        earliest += dt.timedelta(seconds=1)
    now = clock()
    if now < earliest:
        wait = (earliest - now).total_seconds()
        if wait > MONEY_PATH_ORDER_MAX_WAIT_S:
            raise MoneyPathChainError(
                f"the money-path chain head ({head['run_id']}) finished at "
                f"{head['finished']}, {wait:.1f}s after this process's clock "
                f"({now.strftime(_FINISHED_FORMAT)}). This run's record must sort after "
                "its predecessor, and waiting longer than "
                f"{MONEY_PATH_ORDER_MAX_WAIT_S}s for a clock to catch up is not a race to "
                "wait out — check this host's clock and that record's `finished`."
            )
        sleep(wait)
        now = max(clock(), earliest)
    return {**candidate, "finished": now.strftime(_FINISHED_FORMAT)}


def _claim_index(store: Store, key: str, candidate: dict[str, Any]) -> dict[str, Any] | None:
    """Claim ``candidate``'s chain index for the manifest at ``key``.

    Returns ``None`` when the index is this writer's to write, or the claim document of whoever
    holds it.

    A rerun replaces its own record at its own index, so an existing claim that names this same
    key is honoured. That also heals a run that claimed an index and died before writing. It is
    honoured only while no SUCCESSOR has claimed the next index, because `prev_sha256` was
    computed over these bytes.
    """
    link = candidate["money_path_link"]
    index = link["index"]
    claim_key = money_path_claim_key(index)
    claim = {
        "schema_version": MONEY_PATH_CLAIM_SCHEMA_VERSION,
        "index": index,
        "run_id": candidate["run_id"],
        "manifest_key": key,
        "prev_run_id": link["prev_run_id"],
        "prev_sha256": link["prev_sha256"],
    }
    try:
        store.compare_and_swap(
            claim_key,
            ETAG_ABSENT,
            json.dumps(claim, indent=2, sort_keys=True).encode("utf-8"),
        )
    except PointerConflictError:
        holder = load_store_document(store, claim_key)
        if holder.get("manifest_key") == key and not store.exists(money_path_claim_key(index + 1)):
            return None
        return holder
    return None


def write_manifest(
    store: Store,
    key: str,
    manifest: dict[str, Any],
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], dt.datetime] = _utc_now,
) -> dict[str, Any]:
    """Attach the money-path chain link, validate, and write. The single writer.

    Validation comes AFTER the link is attached, so the bytes stored are the bytes checked.

    **A money-path manifest claims its index before it is written**
    (`alpha-engine-config-I12020`), and is linked, ordered and VALIDATED before that, so a
    refused manifest never takes an index. A lost claim tries the next index, up to
    :data:`MONEY_PATH_CLAIM_ATTEMPTS` times, then raises :class:`MoneyPathChainError`.
    ``sleep`` and ``clock`` are for the tests of that interleaving.

    Returns the manifest as written, link included.
    """
    writes = money_path_writes(manifest)
    if writes:
        _refuse_overwrite_of_chained_record(store, key, manifest["run_id"])
        manifest = _claim_chain_link(store, key, manifest, writes, sleep=sleep, clock=clock)
    else:
        validate(manifest)
    store.put_bytes(key, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    return manifest


def _refuse_overwrite_of_chained_record(store: Store, key: str, run_id: str) -> None:
    """Refuse a write over a record a successor has already chained past
    (`alpha-engine-config-I15039`).

    A rerun writes the SAME key. When the old record sits mid-chain, overwriting it leaves a gap
    at its index and a `prev_sha256` mismatch at its successor, and the trader then refuses its
    session. "Chained past" means the claim for the NEXT index exists. A rerun of the head, or
    of a key holding no money-path record, is not affected.
    """
    if not store.exists(key):
        return
    existing = load_store_document(store, key)
    link = existing.get("money_path_link")
    if not isinstance(link, dict):
        return
    index = cast("dict[str, object]", link).get("index")
    if not isinstance(index, int):
        return
    successor_claim = money_path_claim_key(index + 1)
    if not store.exists(successor_claim):
        return
    successor = load_store_document(store, successor_claim)
    raise MoneyPathChainError(
        f"run {run_id} would overwrite {key}, which holds money-path chain "
        f"record {index} (run {existing.get('run_id')!r}), but record "
        f"{index + 1} (run {successor.get('run_id')!r}, "
        f"{successor.get('manifest_key')!r}) has already chained past it: its "
        "`prev_sha256` was computed over the bytes this write would replace, so the "
        "chain would break and the trader would refuse its session. This manifest "
        "was NOT written and the existing record is untouched. A repair rerun of a "
        "chained day must go under a different discriminator, not over this key."
    )


def _claim_chain_link(
    store: Store,
    key: str,
    manifest: dict[str, Any],
    writes: tuple[str, ...],
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], dt.datetime],
) -> dict[str, Any]:
    """``manifest`` linked at an index this writer has claimed, validated."""
    lost: list[dict[str, Any]] = []
    for attempt in range(MONEY_PATH_CLAIM_ATTEMPTS):
        if attempt:
            sleep(MONEY_PATH_CLAIM_BACKOFF_S * 2 ** (attempt - 1))
        link, head = _next_link(store, manifest, writes)
        candidate = {**manifest, "money_path_link": link}
        if head is not None:
            candidate = _ordered_after_head(candidate, head, sleep=sleep, clock=clock)
        validate(candidate)
        holder = _claim_index(store, key, candidate)
        if holder is None:
            return candidate
        lost.append(holder)
    last = lost[-1]
    holder_key = last.get("manifest_key")
    # Failure path only, so the second listing costs nothing a success pays.
    landed = any(doc["run_id"] == last.get("run_id") for _, doc in money_path_manifests(store))
    raise MoneyPathChainError(
        f"run {manifest['run_id']} ({key}) could not claim a money-path chain index in "
        f"{MONEY_PATH_CLAIM_ATTEMPTS} attempts; every index it read as next was already "
        f"claimed. Last lost: index {last.get('index')!r} at "
        f"{money_path_claim_key(int(last.get('index', 0)))}, held by run "
        f"{last.get('run_id')!r} for {holder_key!r}, whose manifest "
        f"{'is in the chain' if landed else 'is NOT in the chain'}. "
        + (
            "Concurrent money-path writers outran the retry budget; re-run this job."
            if landed
            else "A claim whose manifest never landed is a writer that died between "
            "claiming and writing: re-running THAT job for that trading day rewrites "
            "the same key, reuses its claim and unblocks the chain."
        )
        + " This manifest was NOT written: an index another run owns cannot be "
        "written over, and a linkless money-path manifest is the break the verifier "
        "refuses."
    )
