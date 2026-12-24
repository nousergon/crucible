"""Which AWS resources and which roles are this system's own.

The code that declares the infrastructure publishes that in two documents in
the store, and every reader here takes it from them:

* ``access`` names the roles that act without a person, the retired ones that
  still stand in the audit trail, and the day the system was created. Only the
  owner's own apply writes it, so no job can add itself to the list it is
  graded by.
* ``jobs`` names what starts and watches the jobs.

A release whose code does not fit them does not go live (:func:`misfits`).

**A document that is missing or unreadable is UNMEASURABLE, never an empty
list.** With no roles every automatic call would count as a person's, and with
no resources every difference would be empty.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from crucible.components import Component
from crucible.documents import read_store_document
from crucible.keys import (
    INFRASTRUCTURE_ACCESS_KEY,
    INFRASTRUCTURE_JOBS_KEY,
    OTHER_WRITERS,
    store_prefixes,
)
from crucible.store import S3Store, Store

__all__ = [
    "Access",
    "Infrastructure",
    "InfrastructureUnreadableError",
    "Jobs",
    "misfits",
    "read_access",
    "read_infrastructure",
]


class InfrastructureUnreadableError(RuntimeError):
    """What the system consists of could not be read from the store."""


class Access(BaseModel):
    """What only the owner may change."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["crucible_infrastructure.v1"]
    created_at: AwareDatetime
    machine_roles: tuple[str, ...] = Field(min_length=1)
    #: Deleted or about to be. The audit trail still names them, so they stay
    #: machines until the longest reporting window has passed them.
    retired_roles: tuple[str, ...] = ()
    resources: tuple[str, ...] = Field(min_length=1)
    #: Tagged, not declared, and known: what is waiting to be deleted.
    leaving: tuple[str, ...] = ()
    #: Where the jobs may write in the store, as in their role's policy: `runs/*`.
    runtime_writes: tuple[str, ...] = ()
    #: When the store last wrote the document. `None` on a local store.
    written_at: dt.datetime | None = None

    @property
    def machines(self) -> frozenset[str]:
        return frozenset(self.machine_roles) | frozenset(self.retired_roles)

    def provenance(self) -> str:
        written = self.written_at.isoformat() if self.written_at else "at an unknown time"
        count = len(self.machines)
        return f"{count} machine roles from {INFRASTRUCTURE_ACCESS_KEY}, written {written}"


class Jobs(BaseModel):
    """What CI may change."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["crucible_infrastructure.v1"]
    resources: tuple[str, ...] = Field(min_length=1)
    #: EC2 types that each started machine brings along with the tag.
    launches: tuple[str, ...] = ()
    #: The jobs that start at a fixed time, and those that an event starts.
    scheduled: tuple[str, ...] = ()
    on_event: tuple[str, ...] = ()


@dataclass(frozen=True)
class Infrastructure:
    access: Access
    jobs: Jobs

    @property
    def resources(self) -> frozenset[str]:
        """Every declared resource that carries the tag, by ARN, roles included."""
        return frozenset(self.access.resources) | frozenset(self.jobs.resources)


def _read[T: BaseModel](store: Store, key: str, model: type[T]) -> T:
    read = read_store_document(store, key)
    if read.document is None:
        why = f"{key} is not there" if read.absent else read.problem
        raise InfrastructureUnreadableError(
            f"{why}. It is published with the infrastructure itself; without it "
            "nothing here can say what belongs to this system"
        )
    try:
        return model.model_validate(read.document)
    except ValidationError as exc:
        # Where and what kind only: the values are names, and this text is published.
        faults = ", ".join(
            f"{'.'.join(map(str, error['loc']))} ({error['type']})" for error in exc.errors()
        )
        raise InfrastructureUnreadableError(f"{key} is not valid: {faults}") from None


def read_access(store: Store) -> Access:
    """The roles, or :class:`InfrastructureUnreadableError`."""
    access = _read(store, INFRASTRUCTURE_ACCESS_KEY, Access)
    if not isinstance(store, S3Store):
        return access
    try:
        head = store.client.head_object(
            Bucket=store.bucket,
            Key=store._s3_key(INFRASTRUCTURE_ACCESS_KEY),  # pyright: ignore[reportPrivateUsage]
        )
        written_at = head["LastModified"]
    except Exception as exc:
        raise InfrastructureUnreadableError(
            f"the write time of {INFRASTRUCTURE_ACCESS_KEY} could not be read: {type(exc).__name__}"
        ) from exc
    return access.model_copy(update={"written_at": written_at})


def read_infrastructure(store: Store) -> Infrastructure:
    """Both documents, or :class:`InfrastructureUnreadableError`."""
    return Infrastructure(read_access(store), _read(store, INFRASTRUCTURE_JOBS_KEY, Jobs))


def misfits(infrastructure: Infrastructure, registry: Mapping[str, Component]) -> list[str]:
    """Where this code and the infrastructure disagree about who starts a job
    and who writes where. A list that is not published fits nothing."""
    scheduled = set(infrastructure.jobs.scheduled)
    started = scheduled | set(infrastructure.jobs.on_event)
    writes = infrastructure.access.runtime_writes
    writable = {path.split("/")[0] for path in writes}
    own = store_prefixes() - OTHER_WRITERS.keys()
    return [
        *(
            f"{name}: components.yaml says a schedule starts it, and none does"
            for name, row in registry.items()
            if row.dispatch == "scheduler" and name not in scheduled
        ),
        *(
            f"{name}: a stage of the weekly arc, and also started on its own"
            for name, row in registry.items()
            if row.dispatch == "arc" and name in started
        ),
        *(
            f"{prefix}/: keys.py names it, and the jobs may not write there"
            for prefix in sorted(own)
            if f"{prefix}/*" not in writes
        ),
        *(
            f"{prefix}/: the jobs may write there, and it belongs to {OTHER_WRITERS[prefix]}"
            for prefix in sorted(writable & OTHER_WRITERS.keys())
        ),
    ]
