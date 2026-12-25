"""The champion pointer: the one contract the trader reads (plan §3, §4.4, §9.1;
`champion-challenger-policy.md` §11).

Everything the trader knows about a slot arrives through `champions/{slot}/current.json`, so this
is a **product contract**: another trader must be able to consume it from the schema alone.

**The refusals live on the READER.** A producer cannot un-write a pointer whose run died a second
later. So :func:`read_champion` re-derives both gates from durable artifacts on every call:

1. **The producing manifest must be `status: ok`.**
2. **An S-slot champion needs a `pit_parity` attestation of `PASS`.** `PARTIAL`, `UNKNOWN` and a
  missing one are all refusals.

Both raise :class:`ChampionUnusableError`. Neither returns ``None``, because "no champion" and "a
champion I must not serve" need different answers.

**The WRITE is conditional.** Several actors may write one key, so :func:`write_champion` is a
compare-and-swap against a token the caller read (:func:`read_champion_etag`). A losing writer
raises and its run fails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from crucible.documents import UnreadableDocumentError, load_store_document
from crucible.keys import champion_key
from crucible.models import ChampionPointerDocument
from crucible.store import Store

__all__ = [
    "ATTESTATION_METRIC",
    "ATTESTED_SLOTS",
    "CHAMPION_SCHEMA_VERSION",
    "PROMOTION_SOURCES",
    "ChampionPointer",
    "ChampionUnusableError",
    "champion_key",
    "read_champion",
    "read_champion_etag",
    "write_champion",
]

CHAMPION_SCHEMA_VERSION = "champion_pointer.v1"

#: How this pointer came to be, exhaustively.
#:
#: * ``evidence``: the anytime-valid sequence supported the lead (policy §5).
#: * ``operator_bootstrap``: a human placed it. Policy §11: a pointer that has never moved on
#:   evidence is a finding.
#: * ``bootstrap``: the §9.1 cold start, with no incumbent; the highest Copeland arm was taken.
PROMOTION_SOURCES: tuple[str, ...] = ("evidence", "operator_bootstrap", "bootstrap")

#: Slots whose champion is unusable without a contamination attestation. Only S: its grade is a
#: backtest, which cannot report its own look-ahead (plan §9.1).
ATTESTED_SLOTS: tuple[str, ...] = ("s",)

#: The one attestation status that lets a card render as a grade.
ATTESTATION_PASS = "PASS"

#: The `experiment.grade` manifest row carrying one arm's measured `pit_parity` verdict, which both
#: pointer writers in `crucible.promote` read back. One row per graded arm: the verdict under
#: `attestation`, the arm under `arm_id`.
ATTESTATION_METRIC = "pit_parity_attestation"


class ChampionUnusableError(RuntimeError):
    """The stored champion exists and must not be served. Distinct from ``KeyError`` (no pointer at
    all): a caller that merged the two would quietly trade nothing where it should page.
    """


@dataclass(frozen=True)
class ChampionPointer:
    """Which arm serves a slot, and the evidence that put it there."""

    slot: str
    arm_id: str
    as_of: str
    decided_at: str
    run_id: str
    code_sha: str
    promotion_source: str
    manifest_key: str
    evidence: dict[str, object] = field(default_factory=dict)
    attestation: dict[str, object] | None = None
    schema_version: str = CHAMPION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.promotion_source not in PROMOTION_SOURCES:
            raise ValueError(
                f"promotion_source {self.promotion_source!r} is not one of "
                f"{PROMOTION_SOURCES}. The set is closed so that an operator-placed "
                "pointer can never be mistaken for one the evidence won — which is "
                "exactly what R's 2026-07-13 bootstrap did for seven weeks."
            )
        if self.schema_version != CHAMPION_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version {self.schema_version!r} is not {CHAMPION_SCHEMA_VERSION!r}"
            )
        if not self.manifest_key:
            raise ValueError(
                "manifest_key is mandatory: the reader re-derives the producing run's "
                "status from it, and a pointer with no producing run cannot be checked"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "slot": self.slot,
            "arm_id": self.arm_id,
            "as_of": self.as_of,
            "decided_at": self.decided_at,
            "run_id": self.run_id,
            "code_sha": self.code_sha,
            "promotion_source": self.promotion_source,
            "manifest_key": self.manifest_key,
            "evidence": self.evidence,
            "attestation": self.attestation,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ChampionPointer:
        """Validated whole against `crucible.models.ChampionPointerDocument`; a malformed payload
        raises `ChampionUnusableError`.
        """
        version = payload.get("schema_version")
        if version != CHAMPION_SCHEMA_VERSION:
            raise ChampionUnusableError(
                f"champion pointer declares schema_version {version!r}; this reader "
                f"speaks {CHAMPION_SCHEMA_VERSION!r} only. A consumer that guessed at "
                "an unknown version would trade on fields it does not understand."
            )
        try:
            document = ChampionPointerDocument.model_validate(payload)
        except ValidationError as exc:
            detail = "\n".join(
                f"  - {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ChampionUnusableError(
                f"champion pointer does not conform to {CHAMPION_SCHEMA_VERSION}:\n{detail}"
            ) from exc
        return cls(
            slot=document.slot,
            arm_id=document.arm_id,
            as_of=document.as_of,
            decided_at=document.decided_at,
            run_id=document.run_id,
            code_sha=document.code_sha,
            promotion_source=document.promotion_source,
            manifest_key=document.manifest_key,
            # `exclude_unset=True`: these are open, slot-specific documents, and dumping every
            # declared field would add a `None` for each one the payload never mentioned and break
            # the round trip.
            evidence=document.evidence.model_dump(exclude_unset=True),
            attestation=(
                document.attestation.model_dump(exclude_unset=True)
                if document.attestation
                else None
            ),
        )


def read_champion_etag(store: Store, slot: str) -> str:
    """The version token to hand :func:`write_champion` as ``expected``.

    Read this **before** the value the decision is taken against. If the pointer changes between
    the two reads, an older token makes the write fail, which is safe; a newer one would
    overwrite a pointer this process never looked at.

    Returns :data:`~crucible.store.ETAG_ABSENT` when no pointer exists, the create case.
    """
    return store.etag(champion_key(slot))


def write_champion(store: Store, pointer: ChampionPointer, *, expected: str) -> str:
    """Conditionally write ``pointer`` at its slot's key; return the new version. Validated before
    it is written.

    **``expected`` is required, never defaulted.** The weekly promote job, an operator revert and
    a replay may all write this key, and an unconditional PUT would silently drop the losing
    decision.

    **On a conflict the losing writer FAILS** with :class:`~crucible.store.PointerConflictError`.
    Its decision was taken against an incumbent that has since moved, so retrying would overwrite
    someone else's decision. The next cycle re-reads and decides afresh.
    """
    payload = pointer.to_dict()
    try:
        ChampionPointerDocument.model_validate(payload)
    except ValidationError as exc:
        detail = "\n".join(
            f"  - {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
            for e in exc.errors()
        )
        raise ValueError(f"refusing to write a non-conformant champion pointer:\n{detail}") from exc
    return store.compare_and_swap(
        champion_key(pointer.slot),
        expected,
        json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
    )


def read_champion(store: Store, slot: str) -> ChampionPointer:
    """The arm the trader may serve for ``slot``. Raises :class:`KeyError` when no pointer exists
    and :class:`ChampionUnusableError` when one exists but fails either gate.
    """
    try:
        # KeyError when absent, by the store's contract. A present but unreadable pointer is refused
        # here.
        payload = load_store_document(store, champion_key(slot))
    except UnreadableDocumentError as exc:
        raise ChampionUnusableError(
            f"champion pointer for slot {slot!r} is not readable JSON: {exc}"
        ) from exc

    pointer = ChampionPointer.from_dict(payload)
    _assert_producing_run_ok(store, pointer)
    _assert_attested(pointer)
    return pointer


def _assert_producing_run_ok(store: Store, pointer: ChampionPointer) -> None:
    try:
        manifest = load_store_document(store, pointer.manifest_key)
    except KeyError as exc:
        raise ChampionUnusableError(
            f"champion {pointer.arm_id} names manifest {pointer.manifest_key!r}, which is "
            "not in the store. A pointer whose producing run cannot be found is "
            "indistinguishable from one no run ever wrote."
        ) from exc
    except UnreadableDocumentError as exc:
        raise ChampionUnusableError(
            f"manifest {pointer.manifest_key!r} for champion {pointer.arm_id} is not "
            f"readable JSON: {exc}"
        ) from exc

    status = manifest.get("status")
    if status != "ok":
        raise ChampionUnusableError(
            f"champion {pointer.arm_id} was written by run {pointer.run_id}, whose "
            f"manifest {pointer.manifest_key!r} carries status {status!r}, not 'ok' "
            f"(reason: {manifest.get('reason') or 'none recorded'}). Serving it would "
            "be a record asserting an action that never completed "
            "(champion-challenger-policy.md §7.2)."
        )


def _assert_attested(pointer: ChampionPointer) -> None:
    if pointer.slot not in ATTESTED_SLOTS:
        return
    attestation: dict[str, object] = pointer.attestation or {}
    status = attestation.get("status")
    if status != ATTESTATION_PASS:
        raise ChampionUnusableError(
            f"champion {pointer.arm_id} renders UNVERIFIED: slot {pointer.slot!r} requires a "
            f"pit_parity attestation of {ATTESTATION_PASS!r} and carries {status!r} "
            f"({attestation.get('reason') or 'no reason recorded'}). Plan §9.1: a card "
            "without an attestation PASS renders UNVERIFIED, never a grade — and a "
            "pointer is a card the trader acts on with money."
        )
