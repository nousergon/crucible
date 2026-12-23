"""The two infrastructure documents, as the infrastructure code publishes them."""

from __future__ import annotations

import json

from crucible.keys import INFRASTRUCTURE_ACCESS_KEY, INFRASTRUCTURE_JOBS_KEY
from crucible.store import Store

ROLE = "arn:aws:iam::123456789012:role/test-runtime"
TOPIC = "arn:aws:sns:us-east-1:123456789012:test-topic"
FUNCTION = "arn:aws:lambda:us-east-1:123456789012:function:test-dispatcher"

ACCESS: dict[str, object] = {
    "schema_version": "crucible_infrastructure.v1",
    "created_at": "2026-08-01T00:00:00Z",
    "machine_roles": ["test-runtime"],
    "retired_roles": ["test-retired"],
    "resources": [ROLE, TOPIC],
    "leaving": [],
}
JOBS: dict[str, object] = {
    "schema_version": "crucible_infrastructure.v1",
    "resources": [FUNCTION],
    "launches": ["instance", "volume"],
}


def publish(store: Store, **access: object) -> None:
    """Write both documents, with ``access`` over the defaults."""
    store.put_bytes(INFRASTRUCTURE_ACCESS_KEY, json.dumps(ACCESS | access).encode())
    store.put_bytes(INFRASTRUCTURE_JOBS_KEY, json.dumps(JOBS).encode())
