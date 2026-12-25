"""`outputs[].sha256` is the content digest on every store backend.

`compare_and_swap` returns a version token: the digest on `LocalStore`, but an md5 ETag on S3. A
manifest that records the token fails validation after the work is done. The `fake_s3` ETag is an
md5 like the real one, so a local coincidence cannot hide the mistake.
"""

from __future__ import annotations

import datetime as dt
import re

from crucible.runner import run_job
from crucible.store import ETAG_ABSENT, LocalStore, S3Store, sha256_hex

FRIDAY = dt.date(2026, 9, 4)
PAYLOAD = b'{"phase": "phase0", "gate_state": "MET"}\n'
KEY = "gates/phase0/closing.json"


def _manifest(store, job: str = "gate.close") -> dict:
    import json

    key = next(k for k in store.list_keys() if k.startswith(f"runs/{job}/") and k.endswith(".json"))
    return json.loads(store.get_bytes(key))


class TestTheDoubleIsNotTheCoincidence:
    def test_the_fake_s3_etag_is_not_a_sha256(self, fake_s3) -> None:
        """If the fake's ETag were a sha256, the S3 tests below would prove nothing."""
        store = S3Store("bucket", client=fake_s3)
        store.compare_and_swap(KEY, ETAG_ABSENT, PAYLOAD)
        etag = store.etag(KEY)
        assert not re.fullmatch(r"[0-9a-f]{64}", etag), (
            f"the fake's ETag {etag!r} is a sha256, so a CAS write recording the version "
            "token in `sha256` would validate here and fail in production — which is "
            "exactly the blindness this file exists to remove"
        )
        assert etag != sha256_hex(PAYLOAD)


class TestCasOutputRecordsTheContentDigest:
    def test_on_s3_the_manifest_validates(self, fake_s3) -> None:
        """Recording the ETag would fail the manifest's own sha256 pattern."""
        store = S3Store("bucket", client=fake_s3)
        run_job(
            "gate.close",
            lambda c: c.record_output_cas(KEY, ETAG_ABSENT, PAYLOAD, schema_version="v1"),
            store=store,
            trading_day=FRIDAY,
            run_mode="live",
        )
        outputs = _manifest(store)["outputs"]
        assert [o["sha256"] for o in outputs] == [sha256_hex(PAYLOAD)]

    def test_the_version_token_is_still_returned_to_the_caller(self, fake_s3) -> None:
        """The caller passes the token as the next write's `expected`."""
        store = S3Store("bucket", client=fake_s3)
        returned: list[str] = []
        run_job(
            "gate.close",
            lambda c: returned.append(c.record_output_cas(KEY, ETAG_ABSENT, PAYLOAD)),
            store=store,
            trading_day=FRIDAY,
            run_mode="live",
        )
        assert returned == [store.etag(KEY)]
        assert returned[0] != sha256_hex(PAYLOAD)

    def test_on_the_local_backend_too(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_job(
            "gate.close",
            lambda c: c.record_output_cas(KEY, ETAG_ABSENT, PAYLOAD),
            store=store,
            trading_day=FRIDAY,
            run_mode="live",
        )
        assert [o["sha256"] for o in _manifest(store)["outputs"]] == [sha256_hex(PAYLOAD)]


class TestPlainOutputRecordsTheContentDigest:
    """`record_output` must not depend on what a backend's `put_bytes` returns either."""

    def test_on_s3(self, fake_s3) -> None:
        store = S3Store("bucket", client=fake_s3)
        run_job(
            "gate.close",
            lambda c: c.record_output("gates/ladder.json", PAYLOAD),
            store=store,
            trading_day=FRIDAY,
            run_mode="live",
        )
        assert [o["sha256"] for o in _manifest(store)["outputs"]] == [sha256_hex(PAYLOAD)]
