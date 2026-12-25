"""`crucible explain <run_id|key>`: the lineage walk, from manifests alone (plan §10 component 8;
principle 1).

**It reads manifests and nothing else.** A run's `inputs[].key` is some other run's
`outputs[].key`, so walking back from a verdict reaches the arena cycle, the shadows, the feature
layer, the panel and the source, with each hop's `code_sha`, `seed`, `cost_usd` and `llm_calls`.
A lineage graph (OpenLineage, MLflow) would be a second store of the same edges.

**An unresolvable hop is reported, never elided**: `produced by: UNKNOWN`, with the key.

**A walk that crosses the money path verifies the hash chain** (`alpha-engine-config-I10414`,
plan §9.5). Each money-path manifest carries `money_path_link.prev_sha256`, the digest of its
predecessor's stored bytes. :func:`verify_money_path_chain` grades the chain `ok` or `failed`; a
break names the record, the run, the digest it claims and the digest the store holds.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from crucible.documents import load_store_document, read_manifests_under
from crucible.keys import EXPERIMENTS_ROOT, RUNS_ROOT, manifest_key
from crucible.manifest import (
    ManifestValidationError,
    MoneyPathChainError,
    digest_of_stored,
    money_path_manifests,
    money_path_writes,
    on_money_path,
    validate,
)

if TYPE_CHECKING:
    from crucible.store import Store

__all__ = [
    "ChainRecord",
    "ChainVerification",
    "Lineage",
    "ManifestLoad",
    "MoneyPathChainError",
    "NoSettledVerdictError",
    "explain",
    "load_manifests",
    "render",
    "select_newest_settled_verdict",
    "verify_money_path_chain",
]


class NoSettledVerdictError(RuntimeError):
    """No `verdict.json` exists under `experiments/`, so a scheduled `explain
    --select-newest-verdict` has nothing to walk. Raised inside the job body, so a `failed`
    manifest still names it.
    """


def select_newest_settled_verdict(store: Store) -> str:
    """The key of the most recently SETTLED `verdict.json`, across every slot and arm, for the
    scheduled `explain` stage (`alpha-engine-config-I10858`).

    "Newest" is the document's own `trading_day`, not the key's order (arm segments are hashes)
    and not last-modified (a backfill writes old dates late). A tie breaks on the key. Every
    verdict is settled by construction (`crucible.slots.grading`).

    Raises :class:`NoSettledVerdictError` rather than returning `None`.
    """
    best_key: str | None = None
    best_day: dt.date | None = None
    for key in sorted(store.list_keys(EXPERIMENTS_ROOT)):
        if not key.endswith("/verdict.json"):
            continue
        document = load_store_document(store, key)
        day = dt.date.fromisoformat(document["trading_day"])
        if best_day is None or day > best_day or (day == best_day and key > (best_key or "")):
            best_day = day
            best_key = key
    if best_key is None:
        raise NoSettledVerdictError(
            "no settled verdict.json exists anywhere under experiments/ in this store — "
            "nothing for a scheduled explain refresh to walk"
        )
    return best_key


#: How deep the walk goes. A cycle is impossible by construction, so reaching the limit is a bug to
#: surface.
MAX_DEPTH = 12


@dataclass
class Lineage:
    """One node of the chain: a run, the key it explains, and what fed it.

    ``collisions`` is the OTHER run ids that also claimed this key as an output, oldest first.
    :func:`_index` already picked the later run; this shows the reader that a key had more than
    one writer.
    """

    key: str
    manifest: dict[str, Any] | None
    depth: int
    parents: list[Lineage] = field(default_factory=list)
    collisions: tuple[str, ...] = ()
    #: The money-path chain verdict, on the ROOT node only and only when this walk crosses the money
    #: path. `None` is not "the chain verified", and `render` prints the two differently.
    chain: ChainVerification | None = None
    #: Every manifest under `runs/` that could not be validated, `{key: reason}`, on the ROOT node
    #: only. A store-wide count, not about this walk's hops.
    unreadable: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        run = self.manifest or {}
        return {
            "key": self.key,
            "produced_by": run.get("run_id", "UNKNOWN"),
            "job": run.get("job"),
            "trading_day": run.get("trading_day"),
            "status": run.get("status"),
            "reason": run.get("reason"),
            "code_sha": run.get("code_sha"),
            "release_sha": run.get("release_sha"),
            "seed": run.get("seed"),
            "cost_usd": run.get("cost_usd"),
            "llm_calls": len(run.get("llm_calls") or []),
            "inputs": [i["key"] for i in run.get("inputs") or []],
            "also_claimed_by": list(self.collisions),
            "money_path_chain": self.chain.to_dict() if self.chain is not None else None,
            "unreadable_manifests": {
                "count": len(self.unreadable),
                "keys": dict(self.unreadable),
            },
            "parents": [p.to_dict() for p in self.parents],
        }


@dataclass(frozen=True)
class ChainRecord:
    """One verified (or refuted) record of the money-path hash chain."""

    index: int
    run_id: str
    key: str
    #: The digest of this record's OWN stored bytes, as the store holds them now.
    sha256: str
    #: What this record CLAIMS its predecessor's digest is. `None` at index 0.
    prev_sha256: str | None
    #: What the predecessor's digest ACTUALLY is, read back from the store; `None` at index 0. Kept
    #: beside the claimed one so a break can name both.
    actual_prev_sha256: str | None
    money_path_writes: tuple[str, ...]

    @property
    def intact(self) -> bool:
        return self.prev_sha256 == self.actual_prev_sha256

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "run_id": self.run_id,
            "manifest": self.key,
            "sha256": self.sha256,
            "prev_sha256_claimed": self.prev_sha256,
            "prev_sha256_actual": self.actual_prev_sha256,
            "money_path_writes": list(self.money_path_writes),
            "intact": self.intact,
        }


@dataclass(frozen=True)
class ChainVerification:
    """The money-path chain's verdict: `ok` or `failed`, and nothing else. A third state is where a
    tampered history would settle.
    """

    status: str
    reason: str
    records: tuple[ChainRecord, ...]
    #: Money-path manifests written at or after the genesis record that carry NO link, oldest first.
    #: Each is a `failed` finding: a record leaves a hash chain only by losing its link.
    unlinked: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "records": [r.to_dict() for r in self.records],
            "unlinked": list(self.unlinked),
        }

    def raise_if_broken(self) -> None:
        """Raise :class:`crucible.manifest.MoneyPathChainError` unless `ok`, for a caller that must
        STOP on a break. `explain` itself never raises: the operator needs to see the walk.
        """
        if not self.ok:
            raise MoneyPathChainError(self.reason)


def verify_money_path_chain(store: Store) -> ChainVerification:
    """Walk the money-path hash chain in ``store`` and grade it.

    Manifests are ordered by `(finished, run_id)` and checked three ways:

    1. **Indices are 0..N-1, contiguous.** A gap is a removed record.
    2. **Each `prev_sha256` equals the digest of the predecessor's bytes AS THE STORE HOLDS THEM
      NOW**, hashed here, never taken from `Store.etag`, which is an opaque version token.
    3. **No money-path manifest at or after the genesis lacks a link.**

    An empty chain is `ok`, with a reason saying it is empty.
    """
    chain = money_path_manifests(store)
    linked = [(k, m) for k, m in chain if m.get("money_path_link") is not None]
    unlinked = [(k, m) for k, m in chain if m.get("money_path_link") is None]

    if not linked:
        if unlinked:
            return ChainVerification(
                status="failed",
                reason=(
                    f"{len(unlinked)} money-path manifest(s) exist and NOT ONE carries a "
                    f"`money_path_link`: {[k for k, _ in unlinked]}. Either every link was "
                    "removed, or these runs predate the chain and it has never been started "
                    "against this store — and those two are indistinguishable from here, "
                    "which is why this is `failed` rather than a quiet pass over a store "
                    "with no chain in it."
                ),
                records=(),
                unlinked=tuple(k for k, _ in unlinked),
            )
        return ChainVerification(
            status="ok",
            reason="no money-path artifact has been written in this store; the chain is empty.",
            records=(),
        )

    genesis_finished = linked[0][1]["finished"]
    orphans = tuple(k for k, m in unlinked if m["finished"] >= genesis_finished)

    records: list[ChainRecord] = []
    findings: list[str] = []
    previous: tuple[str, dict[str, Any], str] | None = None  # (key, manifest, digest)
    for position, (key, manifest) in enumerate(linked):
        link = manifest["money_path_link"]
        actual_prev = digest_of_stored(store, previous[0]) if previous is not None else None
        record = ChainRecord(
            index=link["index"],
            run_id=manifest["run_id"],
            key=key,
            sha256=digest_of_stored(store, key),
            prev_sha256=link["prev_sha256"],
            actual_prev_sha256=actual_prev,
            money_path_writes=money_path_writes(manifest),
        )
        records.append(record)
        if record.index != position:
            findings.append(
                f"record at chain position {position} declares index {record.index} "
                f"(run {record.run_id}, {key}). Indices are contiguous from 0; a gap is a "
                "record that was removed, and a chain renumbered around one would report "
                "the deletion as health."
            )
        if not record.intact:
            # The claimed predecessor and the positional one are named SEPARATELY. They differ when
            # the chain forked, which would otherwise read as byte corruption.
            findings.append(
                f"CHAIN BROKEN at record {record.index} (run {record.run_id}, {key}): it "
                f"claims prev_sha256={record.prev_sha256!r} (written against run "
                f"{link['prev_run_id']!r}), and the record before it in the chain "
                f"({previous[1]['run_id'] if previous else None}, "
                f"{previous[0] if previous else None}) actually hashes to "
                f"{record.actual_prev_sha256!r}. The predecessor's bytes are not "
                "the bytes this record was written against."
            )
        if previous is not None and link["prev_run_id"] != previous[1]["run_id"]:
            findings.append(
                f"record {record.index} (run {record.run_id}) names predecessor "
                f"{link['prev_run_id']!r}, but the record before it in the chain is run "
                f"{previous[1]['run_id']!r}. The digest and the run id must point at the "
                "same predecessor or the chain is describing two different histories."
            )
        previous = (key, manifest, record.sha256)

    for orphan in orphans:
        findings.append(
            f"{orphan} wrote a money-path artifact at or after the chain's genesis and "
            "carries no `money_path_link`. A record leaves a hash chain by having its link "
            "removed, so an unlinked money-path manifest is the tamper, or a producer that "
            "bypassed `crucible.manifest.write_manifest`."
        )

    if findings:
        return ChainVerification(
            status="failed",
            reason="money-path chain verification FAILED:\n  - " + "\n  - ".join(findings),
            records=tuple(records),
            unlinked=orphans,
        )
    return ChainVerification(
        status="ok",
        reason=f"{len(records)} money-path record(s) verified, indices 0..{len(records) - 1}.",
        records=tuple(records),
    )


@dataclass(frozen=True)
class ManifestLoad:
    """Every readable, conformant manifest under `runs/`, and every one that was not, named
    (`alpha-engine-config-I10626`).

    `unreadable` covers a JSON-level fault (`crucible.documents.read_manifests_under`) and a
    schema-level one (`crucible.manifest.validate`), each with its reason. A bad manifest never
    stops the walk.
    """

    manifests: tuple[dict[str, Any], ...] = ()
    unreadable: dict[str, str] = field(default_factory=dict)


def load_manifests(store: Store) -> ManifestLoad:
    """Every run manifest in the store: those that validate, and those that do not, named. A listing
    failure still raises (`raise_if_unlistable`), because it is about our access and not about
    one manifest.
    """
    listing = read_manifests_under(store, RUNS_ROOT)
    listing.raise_if_unlistable()
    manifests: list[dict[str, Any]] = []
    unreadable: dict[str, str] = dict(listing.faults)
    for key, document in listing.documents:
        try:
            validate(document)
        except ManifestValidationError as exc:
            unreadable[key] = str(exc)
            continue
        manifests.append(document)
    return ManifestLoad(tuple(manifests), unreadable)


def _index(
    manifests: list[dict[str, Any]],
) -> tuple[dict[str, dict], dict[str, dict], dict[str, tuple[str, ...]]]:
    """`{run_id: manifest}`, `{output key: manifest}`, and `{output key: other claimants}`.

    A key claimed by two runs resolves to the LATER one by `finished`; every other claimant is
    kept, oldest first, so the collision stays visible.
    """
    by_run: dict[str, dict] = {}
    by_output: dict[str, dict] = {}
    claimants: dict[str, list[str]] = {}
    for manifest in sorted(manifests, key=lambda m: m["finished"]):
        by_run[manifest["run_id"]] = manifest
        for output in manifest.get("outputs") or []:
            key = output["key"]
            by_output[key] = manifest
            claimants.setdefault(key, []).append(manifest["run_id"])
    collisions = {
        key: tuple(run_ids[:-1]) for key, run_ids in claimants.items() if len(run_ids) > 1
    }
    return by_run, by_output, collisions


def explain(store: Store, target: str) -> Lineage:
    """Walk backwards from a run id or an artifact key. A `run_id` resolves to that run; an artifact
    key to the run that wrote it.
    """
    load = load_manifests(store)
    manifests = list(load.manifests)
    if not manifests:
        suffix = (
            f" {len(load.unreadable)} manifest(s) ARE present but did not validate: "
            f"{', '.join(sorted(load.unreadable))}."
            if load.unreadable
            else ""
        )
        raise FileNotFoundError(
            "no CONFORMANT run manifests under `runs/` in this store. Nothing readable "
            "has run here, so there is no lineage — which is a different answer from "
            "'this verdict has no explanation'." + suffix
        )
    by_run, by_output, collisions = _index(manifests)

    if target in by_run:
        root_manifest: dict[str, Any] | None = by_run[target]
        root_key = manifest_key(
            root_manifest["job"],
            root_manifest["trading_day"],
            discriminator=root_manifest.get("discriminator"),
        )
    elif target in by_output:
        root_manifest = by_output[target]
        root_key = target
    else:
        raise KeyError(
            f"{target!r} is neither a run_id nor a key any run claims as an output. "
            f"The store holds {len(manifests)} manifest(s) claiming "
            f"{len(by_output)} output key(s); `crucible explain` never guesses a near "
            "match, because an explanation of the wrong run is worse than none."
        )

    root = _walk(root_key, root_manifest, by_output, collisions, depth=0, seen=set())
    root.unreadable = dict(load.unreadable)
    if _crosses_money_path(root):
        # Verified over the WHOLE store: a chain is only evidence if the records before the one you
        # are looking at are checked too.
        root.chain = verify_money_path_chain(store)
    return root


def _crosses_money_path(node: Lineage) -> bool:
    """Whether any hop of this walk touches a money-path artifact.

    Three signals, because each alone has a blind spot: the node's own key, a money-path OUTPUT
    of the run at that node, and a `money_path_link` on the manifest (whose output key may since
    have left `MONEY_PATH_PREDICATES`).
    """
    if on_money_path(node.key):
        return True
    if node.manifest is not None and (
        money_path_writes(node.manifest) or node.manifest.get("money_path_link") is not None
    ):
        return True
    return any(_crosses_money_path(parent) for parent in node.parents)


def _walk(
    key: str,
    manifest: dict[str, Any] | None,
    by_output: dict[str, dict],
    collisions: dict[str, tuple[str, ...]],
    *,
    depth: int,
    seen: set[str],
) -> Lineage:
    node = Lineage(key=key, manifest=manifest, depth=depth, collisions=collisions.get(key, ()))
    if manifest is None or depth >= MAX_DEPTH:
        return node
    for entry in manifest.get("inputs") or []:
        input_key = entry["key"]
        if input_key in seen:
            continue
        seen.add(input_key)
        node.parents.append(
            _walk(
                input_key,
                by_output.get(input_key),
                by_output,
                collisions,
                depth=depth + 1,
                seen=seen,
            )
        )
    return node


def render(node: Lineage) -> str:
    """The chain, as an operator reads it: one line per hop, indented by depth. The money-path
    verdict goes FIRST, so a tampered history is the first thing the reader learns.
    """
    lines: list[str] = []
    if node.chain is not None:
        if node.chain.ok:
            lines.append(f"MONEY-PATH CHAIN: ok — {node.chain.reason}")
        else:
            lines.append(f"MONEY-PATH CHAIN: FAILED — {node.chain.reason}")
        lines.append("")

    # A zero is printed too, never omitted.
    lines.append(f"{len(node.unreadable)} manifest(s) in this store could not be validated.")
    for key, reason in sorted(node.unreadable.items()):
        lines.append(f"  - {key}: {reason}")
    lines.append("")

    def emit(current: Lineage) -> None:
        pad = "  " * current.depth
        run = current.manifest
        if run is None:
            lines.append(
                f"{pad}- {current.key}\n{pad}    produced by: UNKNOWN — no run in this "
                "store claims this key as an output"
            )
        else:
            lines.append(
                f"{pad}- {current.key}\n"
                f"{pad}    run {run['run_id']}  job={run['job']}  "
                f"trading_day={run['trading_day']}  status={run['status']}"
                + (f"  reason={run['reason']}" if run["reason"] else "")
                + f"\n{pad}    code_sha={run['code_sha'][:12]}  release_sha="
                f"{run['release_sha'][:12]}  seed={run['seed']}  "
                f"cost_usd={run['cost_usd']}  llm_calls={len(run.get('llm_calls') or [])}"
            )
            if current.collisions:
                lines.append(
                    f"{pad}    ALSO CLAIMED BY: {', '.join(current.collisions)} — "
                    "this key was written by more than one run; the run above is only "
                    "the LATEST by `finished`, and the others are not shown in this walk"
                )
        for parent in current.parents:
            emit(parent)

    emit(node)
    return "\n".join(lines)
