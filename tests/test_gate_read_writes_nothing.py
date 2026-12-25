"""`crucible gate` without `--publish` only reads the store.

A write from a laptop read counts as a human mutating call in phase 2's own autonomy window. The
default and `--dry-run` write nothing; `--publish` writes all three artifacts. The store records
every mutating call, because a listing would miss a refused or cleaned-up write.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from crucible.cli import main
from crucible.gate import GATE_DELIVERABLES, GATES, LADDER_KEY, Clause
from crucible.keys import gate_key
from crucible.store import LocalStore

#: A real NYSE session, fixed.
DAY = dt.date(2026, 8, 28)

GATE = "phase2"


class RecordingStore(LocalStore):
    """A `LocalStore` that appends every mutating call to `self.mutations`.

    A subclass, not a wrapper, because other code relies on `isinstance` checks of the store.
    """

    def __init__(self, root: Any) -> None:
        super().__init__(root)
        self.mutations: list[str] = []

    def put_bytes(self, key: str, payload: bytes, **kwargs: Any) -> Any:
        self.mutations.append(key)
        return super().put_bytes(key, payload, **kwargs)

    def compare_and_swap(self, key: str, expected: str, payload: bytes, **kwargs: Any) -> Any:
        self.mutations.append(key)
        return super().compare_and_swap(key, expected, payload, **kwargs)


@pytest.fixture
def recorder(tmp_path, monkeypatch) -> RecordingStore:
    """One `RecordingStore` over `tmp_path`, returned by `open_store` for
    every resolution inside the run under test."""
    store = RecordingStore(tmp_path)

    def fake_open_store(uri: str | None, *, dry_run: bool = False) -> Any:
        from crucible.store import read_only

        return read_only(store) if dry_run else store

    monkeypatch.setattr("crucible.track_f.open_store", fake_open_store)
    return store


@pytest.fixture(autouse=True)
def _a_readable_phase2(monkeypatch) -> None:
    """Two unmet clauses, and the two environment variables `crucible gate` needs to start.

    The clauses are faked because several real ones reach CloudTrail, Cost Explorer and SNS.
    """
    monkeypatch.setenv("CRUCIBLE_CLOUDTRAIL_ARCHIVE", "s3://example/trail")
    monkeypatch.setenv("CRUCIBLE_MUTED_TOPIC", "example-muted")
    monkeypatch.setenv("CRUCIBLE_RUN_MODE", "live")
    monkeypatch.setitem(
        GATES,
        GATE,
        (
            2,
            lambda *_a, **_k: [
                Clause("c", "req", False, "unmet", ()),
                Clause("d", "req", True, "met", ()),
            ],
        ),
    )
    monkeypatch.setitem(GATE_DELIVERABLES, GATE, ())


def _argv(*extra: str) -> list[str]:
    return [
        "gate",
        "--gate",
        GATE,
        "--store",
        "ignored-by-the-fake",
        "--date",
        DAY.isoformat(),
        *extra,
    ]


class TestTheDefaultInvocationWritesNothing:
    def test_no_publish_records_zero_mutating_calls(self, recorder, capsys) -> None:
        exit_code = main(_argv())

        # The reading was still printed, and the unmet gate still exits non-zero.
        assert exit_code == 1
        printed = capsys.readouterr().out
        assert GATE in printed

        assert recorder.mutations == []
        assert list(recorder.list_keys()) == []

    def test_the_printed_line_does_not_call_a_live_read_a_dry_run(self, recorder, capsys) -> None:
        """This run read live state, which is why `run_job` has `write_manifest` apart from
        `dry_run`.
        """
        main(_argv())

        printed = capsys.readouterr().out
        assert "read-only: gate" in printed
        assert "dry_run: gate" not in printed


class TestPublishWritesAllThree:
    def test_publish_writes_the_manifest_the_reading_and_the_ladder(self, recorder) -> None:
        exit_code = main(_argv("--publish"))

        assert exit_code == 1  # still unmet; publishing is not a verdict
        assert set(recorder.mutations) == {
            f"runs/gate/{DAY.isoformat()}/run.json",
            gate_key(GATE, DAY.isoformat()),
            LADDER_KEY,
        }


class TestDryRunStillWritesNothing:
    def test_dry_run_records_zero_mutating_calls(self, recorder, capsys) -> None:
        exit_code = main(_argv("--dry-run"))

        assert exit_code == 1
        assert recorder.mutations == []
        assert list(recorder.list_keys()) == []
        # The dry-run wording stays separate from the read-only wording.
        assert "dry_run: gate" in capsys.readouterr().out
