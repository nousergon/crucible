"""What the system consists of is read, or it is UNMEASURABLE. Never empty."""

from __future__ import annotations

import datetime as dt
import io
import json

import pytest

from crucible.infrastructure import (
    InfrastructureUnreadableError,
    read_access,
    read_infrastructure,
)
from crucible.keys import INFRASTRUCTURE_ACCESS_KEY, INFRASTRUCTURE_JOBS_KEY
from crucible.store import LocalStore, S3Store
from tests.support.infrastructure import ACCESS, FUNCTION, ROLE, TOPIC, publish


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
