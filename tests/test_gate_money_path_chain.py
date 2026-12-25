"""The phase-4 gate reads the verdict on the money-path hash chain.

One test calls the real `crucible.explain.verify_money_path_chain` on an empty store. The rest
use a stand-in with `ChainVerification`'s shape.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pytest

import crucible.explain as explain_module
from crucible.gate import _clause_money_path_chain_verified, _phase4
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)


@dataclass(frozen=True)
class _Record:
    """The shape of `crucible.explain.ChainRecord`."""

    index: int
    run_id: str
    key: str
    sha256: str
    prev_sha256: str | None
    actual_prev_sha256: str | None

    @property
    def intact(self) -> bool:
        return self.prev_sha256 == self.actual_prev_sha256


@dataclass(frozen=True)
class _Verification:
    """`crucible.explain.ChainVerification`'s shape."""

    status: str
    reason: str
    records: tuple[_Record, ...] = ()
    unlinked: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _install(monkeypatch: pytest.MonkeyPatch, verification: _Verification) -> None:
    monkeypatch.setattr(
        explain_module, "verify_money_path_chain", lambda store: verification, raising=False
    )


def _chain(*, links: int, break_at: int | None = None) -> tuple[_Record, ...]:
    records = []
    for index in range(links):
        claimed = None if index == 0 else f"{index - 1:064x}"
        actual = claimed
        if break_at is not None and index == break_at:
            actual = "f" * 64
        records.append(
            _Record(
                index=index,
                run_id=f"run{index}",
                key=f"runs/promote/2026-08-2{index}/run.json",
                sha256=f"{index:064x}",
                prev_sha256=claimed,
                actual_prev_sha256=actual,
            )
        )
    return tuple(records)


@pytest.fixture
def store(tmp_path: object) -> LocalStore:
    return LocalStore(tmp_path)  # type: ignore[arg-type]


class TestTheClauseMergesBeforeItsVerifier:
    def test_the_live_verifier_reads_an_empty_store_as_unmet(self, store: LocalStore) -> None:
        """The real verifier grades zero records `ok`, but that is no evidence the money path is
        protected.
        """
        assert hasattr(explain_module, "verify_money_path_chain")
        clause = _clause_money_path_chain_verified(store)
        assert not clause.unmeasurable, clause.detail
        assert not clause.met, clause.detail
        assert "empty" in clause.detail

    def test_the_clause_is_registered_on_phase_4(self, store: LocalStore) -> None:
        names = [c.name for c in _phase4(store, [FRIDAY], {}, trading_day=FRIDAY)]
        assert "money_path_chain_verified" in names


class TestTheThreeReadingsAreDistinct:
    def test_an_intact_chain_is_met_and_names_the_record_count(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(monkeypatch, _Verification("ok", "40 records verified", _chain(links=3)))
        clause = _clause_money_path_chain_verified(store)
        assert clause.met and not clause.unmeasurable, clause.detail
        assert "3 money-path record(s) verified" in clause.detail
        assert len(clause.evidence) == 3

    def test_a_broken_chain_is_unmet_and_names_the_index_and_both_digests(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The operator can see what broke without running anything again."""
        records = _chain(links=4, break_at=2)
        _install(monkeypatch, _Verification("failed", "link 2 does not verify", records))
        clause = _clause_money_path_chain_verified(store)
        assert not clause.met
        assert not clause.unmeasurable, "a chain we READ and refuted is a finding, not a gap"
        assert "record 2" in clause.detail
        assert records[2].prev_sha256 in clause.detail
        assert "f" * 64 in clause.detail

    def test_an_unlinked_manifest_is_named_even_with_every_link_intact(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(
            monkeypatch,
            _Verification(
                "failed",
                "1 money-path manifest carries no link",
                _chain(links=2),
                unlinked=("runs/promote/2026-08-29/run.json",),
            ),
        )
        clause = _clause_money_path_chain_verified(store)
        assert not clause.met
        assert "runs/promote/2026-08-29/run.json" in clause.detail

    def test_an_empty_chain_is_unmet_rather_than_inheriting_ok(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """By phase 4 the money path is written, so an empty chain is itself the finding."""
        _install(monkeypatch, _Verification("ok", "the chain is empty"))
        clause = _clause_money_path_chain_verified(store)
        assert not clause.met, clause.detail
        assert not clause.unmeasurable
        assert "empty" in clause.detail

    def test_a_store_that_cannot_be_walked_is_unmeasurable(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A verifier that raises must not take the other phase-4 clauses down."""

        def _raise(_: object) -> _Verification:
            raise PermissionError("AccessDenied")

        monkeypatch.setattr(explain_module, "verify_money_path_chain", _raise, raising=False)
        clause = _clause_money_path_chain_verified(store)
        assert clause.unmeasurable and not clause.met
        assert "AccessDenied" in clause.detail
