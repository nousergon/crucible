"""What the system consists of is read, or it is UNMEASURABLE. Never empty."""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path

import pytest

from crucible.components import load_registry
from crucible.deploy import main as deploy
from crucible.infrastructure import (
    InfrastructureUnreadableError,
    read_access,
    read_infrastructure,
)
from crucible.keys import (
    INFRASTRUCTURE_ACCESS_KEY,
    INFRASTRUCTURE_JOBS_KEY,
    OTHER_WRITERS,
    store_prefixes,
)
from crucible.store import LocalStore, S3Store
from tests.support.infrastructure import ACCESS, FUNCTION, JOBS, ROLE, TOPIC, publish


def test_both_documents_are_read_and_a_retired_role_is_still_a_machine(tmp_path) -> None:
    store = LocalStore(tmp_path)
    publish(store)
    read = read_infrastructure(store)
    assert read.resources == {ROLE, TOPIC, FUNCTION}
    assert read.access.machines == {"test-runtime", "test-retired"}
    assert "written at an unknown time" in read.access.provenance()


@pytest.mark.parametrize("missing", [INFRASTRUCTURE_ACCESS_KEY, INFRASTRUCTURE_JOBS_KEY])
def test_a_missing_document_raises_and_is_named(tmp_path, missing: str) -> None:
    store = LocalStore(tmp_path)
    publish(store)
    (tmp_path / missing).unlink()
    with pytest.raises(InfrastructureUnreadableError, match=missing):
        read_infrastructure(store)


@pytest.mark.parametrize(
    "broken",
    [
        {"machine_roles": []},
        {"resources": []},
        {"created_at": "2026-08-01T00:00:00"},
        {"machine_roles": None},
        {"schema_version": "crucible_infrastructure.v2"},
        {"machine_role": ["a-misspelt-key"]},
    ],
)
def test_an_empty_or_invalid_document_raises(tmp_path, broken: dict[str, object]) -> None:
    store = LocalStore(tmp_path)
    publish(store, **broken)
    with pytest.raises(InfrastructureUnreadableError, match="not valid"):
        read_access(store)


class _S3:
    def __init__(self, head: dict[str, object]) -> None:
        self._head = head

    def get_object(self, **_: object) -> dict[str, object]:
        return {"Body": io.BytesIO(json.dumps(ACCESS).encode())}

    def head_object(self, **_: object) -> dict[str, object]:
        return self._head


def test_the_store_says_when_the_document_was_written() -> None:
    """Not the document itself: a time the writer supplies is a claim."""
    at = dt.datetime(2026, 8, 20, 9, 0, tzinfo=dt.UTC)
    access = read_access(S3Store("a-test-store", "crucible", client=_S3({"LastModified": at})))
    assert at.isoformat() in access.provenance()


def test_an_unreadable_write_time_raises() -> None:
    """A store that answers without the time must not read as "never written"."""
    store = S3Store("a-test-store", "crucible", client=_S3({}))
    with pytest.raises(InfrastructureUnreadableError, match="write time"):
        read_access(store)


def test_a_rejected_value_reaches_the_published_reading(tmp_path) -> None:
    store = LocalStore(tmp_path)
    publish(store, resources="arn:aws:iam::123456789012:role/a-name")
    with pytest.raises(InfrastructureUnreadableError) as caught:
        read_infrastructure(store)
    assert str(caught.value) == f"{INFRASTRUCTURE_ACCESS_KEY} is not valid: resources (tuple_type)"
    assert caught.value.__cause__ is None


def _fit(root: Path, *, without: str = "", **also: list[str]) -> int:
    """Check this tree against lists that fit it, less ``without`` and plus ``also``."""
    lists = {
        "scheduled": [n for n, row in load_registry().items() if row.dispatch == "scheduler"],
        "on_event": [],
        "runtime_writes": [f"{prefix}/*" for prefix in store_prefixes() - OTHER_WRITERS.keys()],
    }
    lists = {k: [x for x in v if x != without] + also.get(k, []) for k, v in lists.items()}
    store = LocalStore(root)
    publish(store, runtime_writes=lists.pop("runtime_writes"))
    store.put_bytes(INFRASTRUCTURE_JOBS_KEY, json.dumps(JOBS | lists).encode())
    return deploy(["fit", "--sha", "a" * 40, "--store", str(root)])


def test_a_schedule_that_outlives_its_row_warns_and_blocks_no_release(tmp_path, capsys) -> None:
    assert _fit(tmp_path) == 0
    assert "::warning::" not in capsys.readouterr().out
    assert _fit(tmp_path, scheduled=["a.removed.job"]) == 0
    assert "::warning::a.removed.job is still started" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"without": "data.daily", "on_event": ["data.daily"]}, "data.daily: .* none does"),
        ({"scheduled": ["data.weekly"]}, "data.weekly: a stage"),
        ({"on_event": ["data.weekly"]}, "data.weekly: a stage"),
        ({"without": "universe/*"}, "universe/: keys.py names it"),
        ({"runtime_writes": ["gates/*"]}, "gates/: .* belongs to the gate workflows"),
    ],
)
def test_a_release_that_its_schedules_or_permissions_do_not_fit_is_refused(
    tmp_path, change, refusal: str
) -> None:
    with pytest.raises(SystemExit, match=refusal):
        _fit(tmp_path, **change)


@pytest.mark.parametrize("missing", [INFRASTRUCTURE_ACCESS_KEY, INFRASTRUCTURE_JOBS_KEY])
@pytest.mark.parametrize("content", [None, b"{", b"{}", b"without the lists"])
def test_a_release_is_refused_when_a_list_cannot_be_read(tmp_path, missing, content) -> None:
    assert _fit(tmp_path) == 0
    if content == b"without the lists":  # as published before they were added
        document = ACCESS if missing == INFRASTRUCTURE_ACCESS_KEY else JOBS
        content = json.dumps(document).encode()
    (tmp_path / missing).unlink()
    if content is not None:
        LocalStore(tmp_path).put_bytes(missing, content)
    with pytest.raises(SystemExit, match="infrastructure"):
        deploy(["fit", "--sha", "a" * 40, "--store", str(tmp_path)])


def test_a_prefix_named_only_by_a_constant_or_only_by_a_function_is_seen() -> None:
    """One that is not seen is never compared, and its job dies on the first write."""
    assert {"arm_predictions", "backfills", "universe"} | OTHER_WRITERS.keys() <= store_prefixes()
    assert "market_data" not in store_prefixes()  # another bucket's
