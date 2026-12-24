"""The deploy's three steps, and the workflow that drives them.

Normative source: plan §4.11; `pull-request-policy` §4.2.

The workflow assertions are here rather than in a separate guard workflow on
purpose: §4.11 says every guard the v1 repos carry as a per-repo workflow
becomes a pytest here, or is not carried.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pytest
import yaml

from crucible.deploy import _publish
from crucible.deploy import main as deploy_main
from crucible.manifest import manifest_key, validate
from crucible.release import (
    POINTER_KEY,
    ReleaseImmutabilityError,
    current_release,
    pin,
    provenance_key,
    publish_release,
    read_pointer,
    release_json_key,
    wheel_filename_for,
    wheel_key,
)
from crucible.store import LocalStore, S3Store, sha256_hex
from tests.support.manifests import manifests_filed, only_manifest
from tests.support.releases import (
    SYNTHETIC_DIGEST,
    publish_v4,
    release_json_v4,
    write_wheelhouse,
)


class _FakeS3Client:
    """Just enough of the boto3 S3 surface to prove `deploy._publish` asks
    S3 to lock what it writes, per I9782/I9787. See `test_release._FakeS3Client`
    for why this is not `tests/conftest.py`'s shared `FakeS3`."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.retentions: dict[str, dict] = {}

    def put_object(self, **kw) -> dict:
        self.objects[kw["Key"]] = kw["Body"]
        # I9787: the lock rides ON the PUT. No `put_object_retention` method
        # exists on this fake — a source path that still called it separately
        # would fail with an AttributeError, not silently no-op.
        if "ObjectLockMode" in kw or "ObjectLockRetainUntilDate" in kw:
            self.retentions[kw["Key"]] = {
                "Mode": kw.get("ObjectLockMode"),
                "RetainUntilDate": kw.get("ObjectLockRetainUntilDate"),
            }
        return {"ETag": '"fake"'}

    def head_object(self, **kw) -> dict:
        if kw["Key"] not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "404"}}, "head_object")
        return {"ETag": '"fake"'}


SHA = "a" * 40
OTHER = "b" * 40
PRIOR = "c" * 40
WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
DEPLOY_YML = WORKFLOWS / "deploy.yml"


WHEEL_BYTES = b"PK\x03\x04 a wheel"


def _release_json(
    sha=SHA, *, wheel: bytes = WHEEL_BYTES, wheel_sha256: str | None = None, wheelhouse=None
) -> str:
    """The DETERMINISTIC identity record (alpha-engine-config-I9786) that
    DESCRIBES its wheel — release.v4, carrying its wheelhouse
    (alpha-engine-config-I10812).

    `wheel_sha256` is derived from the bytes rather than stubbed, because a
    fixture that pre-supplies a placeholder digest is a fixture in which the
    publish step's integrity check cannot fail — which is how the check came
    to be absent and nothing noticed. `wheel_sha256=` is here only so a test
    can deliberately break the correspondence.
    """
    return release_json_v4(sha, wheel=wheel, wheel_sha256=wheel_sha256, wheelhouse=wheelhouse)


def _provenance_json(sha=SHA, *, run_id: str = "1", run_attempt: str = "1") -> str:
    """This attempt's provenance — the three fields that moved out of
    `release.json` because they change on every rebuild of the same commit."""
    return json.dumps(
        {
            "schema_version": "release_provenance.v1",
            "sha": sha,
            "run_id": run_id,
            "run_attempt": run_attempt,
            "built_at": "2026-08-28T21:00:00Z",
            "workflow_run_url": f"https://github.com/nousergon/crucible/actions/runs/{run_id}",
            "test_summary": "42 passed",
        }
    )


def _token(tmp_path, store, name="pointer.token") -> str:
    """The pointer version token as `capture` writes it, i.e. read BEFORE the
    smoke. Every flip test goes through this, so a flip that stopped
    requiring it would fail here rather than pass quietly."""
    path = tmp_path / name
    path.write_bytes(read_pointer(store, POINTER_KEY)[1].encode("utf-8"))
    return str(path)


def _write_smoke(
    store,
    sha=SHA,
    status="ok",
    *,
    trading_day=None,
    smoked_extras=("arcticdb",),
    wheelhouse_digest=SYNTHETIC_DIGEST,
    run_id="01JG0000000000000000000001",
    finished="2026-08-29T13:04:11Z",
    discriminator=None,
):
    """A conformant `run_manifest.v2` document (alpha-engine-config-I10682):
    `crucible.deploy._flip` now validates the smoke manifest whole through
    `crucible.manifest.validate`/`RunManifestV2` before reading any field off
    it, so a fixture missing a required field (this one used to write only
    five of the schema's ~twenty required fields) would fail every flip
    test at the new validation step rather than at the behaviour each test
    actually means to exercise. Shape matches `tests/test_manifest_schema.py
    ::_valid_manifest`, the floor fixture for the schema itself."""
    from crucible.calendar import resolve_trading_day

    day = (trading_day or resolve_trading_day()).isoformat()
    reason = "" if status == "ok" else "RuntimeError: live read failed"
    manifest: dict = {
        "schema_version": "run_manifest.v2",
        "run_id": run_id,
        "job": "smoke",
        "run_mode": "live",
        "trading_day": day,
        "calendar_date": day,
        "status": status,
        "reason": reason,
        "started": "2026-08-29T13:00:00Z",
        "finished": finished,
        "code_sha": "2" * 40,
        "release_sha": sha,
        "seed": 0,
        "inputs": [],
        "outputs": [],
        "rows_in": 0,
        "rows_out": 0,
        "rows_rejected": [],
        "cost_usd": 0.0,
        "llm_calls": [],
        "resource": {
            "instance_type": "r6i.large",
            "spot": False,
            "escalated_to_on_demand": False,
            "interruptions": 0,
            "mem_peak_mb": 512,
            "disk_free_mb": 10000,
        },
        "metrics": [],
        "attempts": [{"n": 1, "reason": "initial"}],
    }
    # alpha-engine-config-I10812: the smoke ran from the offline install of
    # the published wheelhouse, so its manifest names that digest. None
    # models a smoke that ran from anything else.
    if wheelhouse_digest is not None:
        manifest["wheelhouse_digest"] = wheelhouse_digest
    # alpha-engine-config-I10069: every flip test writes a manifest that
    # already covers the required extras (pyproject.toml declares
    # `arcticdb` today) unless a test deliberately asks for a different set
    # — a fixture that omitted this by default would make every existing
    # flip test pass by accident rather than by testing what it claims to.
    if smoked_extras is not None:
        manifest["metrics"] = [
            {
                "name": "smoke_ok",
                "module": "crucible.track_c",
                "metric_type": "operational",
                "n_floor": 0,
                "status": "OK",
                "status_reason": "fixture",
                "source_path": "runs/smoke/{trading_day}/run.json",
                "last_updated_utc": "2026-08-29T13:04:11Z",
                "smoked_extras": list(smoked_extras),
            }
        ]
    store.put_bytes(
        manifest_key("smoke", day, discriminator=discriminator), json.dumps(manifest).encode()
    )


class TestPublish:
    def _publish(
        self,
        tmp_path,
        store_dir,
        *,
        sha=SHA,
        wheel=WHEEL_BYTES,
        release_json=None,
        provenance_json=None,
        run_id="1",
        suffix="",
        wheelhouse_dir=None,
    ):
        # Named exactly what release.json's `wheel_filename` declares
        # (alpha-engine-config-I9908) — `_publish` now refuses a `--wheel`
        # whose basename disagrees with the record it is publishing.
        wheel_path = tmp_path / wheel_filename_for(sha)
        wheel_path.write_bytes(wheel)
        if wheelhouse_dir is None:
            wheelhouse_dir = tmp_path / f"wheelhouse-{sha[:6]}{suffix}"
            manifest = write_wheelhouse(wheelhouse_dir)
        else:
            from crucible.wheelhouse import build_manifest

            manifest = build_manifest(wheelhouse_dir, extras=["arcticdb"])
        meta = tmp_path / f"{sha[:6]}{suffix}-release.json"
        meta.write_text(
            release_json
            if release_json is not None
            else _release_json(sha, wheel=wheel, wheelhouse=manifest)
        )
        prov = tmp_path / f"{sha[:6]}{suffix}-provenance.json"
        prov.write_text(
            provenance_json if provenance_json is not None else _provenance_json(sha, run_id=run_id)
        )
        return deploy_main(
            [
                "publish",
                "--sha",
                sha,
                "--store",
                str(store_dir),
                "--wheel",
                str(wheel_path),
                "--release-json",
                str(meta),
                "--provenance-json",
                str(prov),
                "--wheelhouse",
                str(wheelhouse_dir),
            ]
        )

    def test_it_uploads_both_artifacts_and_promotes_nothing(self, tmp_path) -> None:
        store_dir = tmp_path / "store"
        self._publish(tmp_path, store_dir)
        store = LocalStore(store_dir)
        assert store.exists(wheel_key(SHA))
        assert current_release(store) is None

    def test_a_release_json_for_another_build_is_refused(self, tmp_path) -> None:
        """Publishing it under the wrong prefix would make the rollback target
        a build it does not describe."""
        with pytest.raises(SystemExit, match="not"):
            self._publish(tmp_path, tmp_path / "s", sha=SHA, release_json=_release_json(OTHER))

    def test_a_record_that_does_not_hash_its_own_wheel_is_refused(self, tmp_path) -> None:
        """`wheel_sha256` is the only statement anyone downstream has about
        what these bytes are. Until it is checked against the bytes it is a
        claim the publisher made about its own artifact, and every later
        verification against it is vacuous."""
        store_dir = tmp_path / "store"
        with pytest.raises(SystemExit, match="hashes to"):
            self._publish(
                tmp_path,
                store_dir,
                release_json=_release_json(SHA, wheel_sha256="0" * 64),
            )
        assert not LocalStore(store_dir).exists(wheel_key(SHA))

    def test_republishing_different_bytes_for_a_published_sha_is_refused(self, tmp_path) -> None:
        """§4.11 claims immutable versioned artifacts, and the rollback story
        rests on it: a `workflow_dispatch` re-run that rebuilt the wheel would
        overwrite the artifact a prior consumer installed."""
        store_dir = tmp_path / "store"
        self._publish(tmp_path, store_dir)
        original = LocalStore(store_dir).get_bytes(wheel_key(SHA))
        with pytest.raises(ReleaseImmutabilityError, match="already exists with different bytes"):
            self._publish(tmp_path, store_dir, wheel=b"PK\x03\x04 a DIFFERENT wheel")
        assert LocalStore(store_dir).get_bytes(wheel_key(SHA)) == original

    def test_republishing_identical_bytes_is_a_no_op_not_a_failure(self, tmp_path) -> None:
        """A re-run against the same artifact must stay idempotent: refusing
        it would make a retried deploy indistinguishable from a corrupted one."""
        store_dir = tmp_path / "store"
        self._publish(tmp_path, store_dir)
        assert self._publish(tmp_path, store_dir) == 0

    def test_a_workflow_dispatch_rerun_with_a_new_run_id_is_still_a_no_op(self, tmp_path) -> None:
        """alpha-engine-config-I9786, at the `deploy._publish` layer: a second
        `workflow_dispatch` for an unchanged commit gets a NEW `run_id` (and a
        new `built_at`, a new `workflow_run_url`) but the same identity
        record — that must stay a no-op, and both attempts must be
        reconstructible from their own provenance record."""
        store_dir = tmp_path / "store"
        assert self._publish(tmp_path, store_dir, run_id="33572214728") == 0
        assert self._publish(tmp_path, store_dir, run_id="33572299999") == 0
        store = LocalStore(store_dir)
        assert store.exists(provenance_key(SHA, "33572214728", "1"))
        assert store.exists(provenance_key(SHA, "33572299999", "1"))

    def test_two_publishes_naming_the_same_attempt_with_differing_bytes_raise(
        self, tmp_path
    ) -> None:
        """alpha-engine-config-I9817: before this fix, the provenance write at
        the end of `_publish` was a bare, unchecked `store.put_bytes` — two
        invocations carrying the SAME `run_id`/`run_attempt` silently
        overwrote each other, and the provenance record is the only durable
        trace that a given attempt happened. `provenance_key` already refuses
        an empty `run_id`/`run_attempt`, so this is about two invocations
        that both supply a real, identical one but describe the attempt
        differently (here: a different `test_summary`) — that must raise,
        not silently replace the first record.
        """
        store_dir = tmp_path / "store"
        first_provenance = _provenance_json(SHA, run_id="1", run_attempt="1")
        second_provenance = json.dumps(
            {**json.loads(first_provenance), "test_summary": "a different test run entirely"}
        )
        assert (
            self._publish(tmp_path, store_dir, provenance_json=first_provenance, suffix="-a") == 0
        )
        original = LocalStore(store_dir).get_bytes(provenance_key(SHA, "1", "1"))
        with pytest.raises(ReleaseImmutabilityError, match="already exists with different bytes"):
            self._publish(tmp_path, store_dir, provenance_json=second_provenance, suffix="-b")
        assert LocalStore(store_dir).get_bytes(provenance_key(SHA, "1", "1")) == original

    def test_publish_locks_the_wheel_and_release_json_on_s3_but_not_the_pointer(
        self, tmp_path
    ) -> None:
        """The `deploy._publish` half of I9782/I9787: the same Object Lock
        request `crucible.release.publish_release` makes, requested ON THE
        PUT itself, made here too, since this is the code path `deploy.yml`
        actually drives in CI."""
        wheel_path = tmp_path / wheel_filename_for(SHA)
        wheel_path.write_bytes(WHEEL_BYTES)
        wheelhouse_dir = tmp_path / "wheelhouse"
        manifest = write_wheelhouse(wheelhouse_dir)
        meta = tmp_path / "a-release.json"
        meta.write_text(_release_json(SHA, wheel=WHEEL_BYTES, wheelhouse=manifest))
        prov = tmp_path / "a-provenance.json"
        prov.write_text(_provenance_json(SHA))
        client = _FakeS3Client()
        store = S3Store("bucket", "crucible", client=client)
        args = argparse.Namespace(
            sha=SHA,
            wheel=str(wheel_path),
            release_json=str(meta),
            provenance_json=str(prov),
            wheelhouse=str(wheelhouse_dir),
        )
        assert _publish(args, store) == 0
        for key in (wheel_key(SHA), release_json_key(SHA)):
            s3_key = f"crucible/{key}"
            assert s3_key in client.retentions
            assert client.retentions[s3_key]["Mode"] == "GOVERNANCE"
        assert f"crucible/{POINTER_KEY}" not in client.retentions
        # The provenance object was written too, but never asked to be locked.
        assert f"crucible/{provenance_key(SHA, '1', '1')}" not in client.retentions

    def test_a_refused_overwrite_leaves_neither_key_half_written(self, tmp_path) -> None:
        """A wheel from one build beside a release.json from another is worse
        than either, so both keys are checked before either is written."""
        store_dir = tmp_path / "store"
        self._publish(tmp_path, store_dir)
        before = LocalStore(store_dir).get_bytes(release_json_key(SHA))
        with pytest.raises(ReleaseImmutabilityError):
            self._publish(tmp_path, store_dir, wheel=b"PK different")
        assert LocalStore(store_dir).get_bytes(release_json_key(SHA)) == before

    def test_the_reviewers_falsification_now_fails_loud(self, tmp_path) -> None:
        """alpha-engine-config-I9814: the independent adversarial review on
        PR25 published a `release.json` the module's own `release.v2.json`
        schema refuses — `schema_version: "release.v99"`,
        `lockfile_sha256: "zzzz..."` (fails `^[0-9a-f]{64}$`), an empty
        `python_requires` — plus a `provenance.json` with
        `schema_version: "nonsense.v0"` and `built_at: "not-a-timestamp"` —
        through `python -m crucible.deploy publish`, the exact CLI
        `deploy.yml` runs, and it exited 0 with both documents durable. This
        is that same publish, byte-for-byte, re-run against the fix: it must
        now fail loud, name both schema violations, and leave the store
        empty rather than half- or fully-written."""
        store_dir = tmp_path / "store"
        bad_release_json = json.dumps(
            {
                "schema_version": "release.v99",
                "sha": SHA,
                "lockfile_sha256": "z" * 64,
                "wheel_sha256": sha256_hex(WHEEL_BYTES),
                # Present (so construction reaches __post_init__ and the
                # schema reports every bad field at once, not just the
                # first missing kwarg) but non-conformant: I9908 requires
                # `wheel_filename` to match `^crucible-.+-py3-none-any\.whl$`.
                "wheel_filename": "not-a-wheel",
                "python_requires": "",
                "extra": {},
            }
        )
        bad_provenance_json = json.dumps(
            {
                "schema_version": "nonsense.v0",
                "sha": SHA,
                "run_id": "1",
                "run_attempt": "1",
                "built_at": "not-a-timestamp",
                "workflow_run_url": "https://github.com/nousergon/crucible/actions/runs/1",
                "test_summary": "42 passed",
            }
        )
        with pytest.raises(SystemExit) as excinfo:
            self._publish(
                tmp_path,
                store_dir,
                release_json=bad_release_json,
                provenance_json=bad_provenance_json,
            )
        message = str(excinfo.value)
        assert "release.v4.json" in message
        assert "lockfile_sha256" in message
        assert "python_requires" in message
        # The store must be untouched: the CLI's own construction of
        # `ReleaseRecord` is what raises, before `provenance.json` is even
        # parsed and before either identity key is written.
        store = LocalStore(store_dir)
        assert not store.exists(wheel_key(SHA))
        assert not store.exists(release_json_key(SHA))
        assert not store.exists(provenance_key(SHA, "1", "1"))

    def test_a_schema_refused_provenance_also_fails_loud_before_any_write(self, tmp_path) -> None:
        """Finding 2 in `alpha-engine-config-I9814`'s non-inferable gotcha:
        `_publish` writes `provenance.json` unconditionally and unlocked,
        AFTER the identity writes — so a malformed provenance record must be
        refused before either identity key lands too, not only after."""
        store_dir = tmp_path / "store"
        bad_provenance_json = json.dumps(
            {
                "schema_version": "nonsense.v0",
                "sha": SHA,
                "run_id": "1",
                "run_attempt": "1",
                "built_at": "not-a-timestamp",
                "workflow_run_url": "https://github.com/nousergon/crucible/actions/runs/1",
                "test_summary": "42 passed",
            }
        )
        with pytest.raises(SystemExit, match="release_provenance.v1.json"):
            self._publish(tmp_path, store_dir, provenance_json=bad_provenance_json)
        store = LocalStore(store_dir)
        assert not store.exists(wheel_key(SHA))
        assert not store.exists(release_json_key(SHA))


class TestFlip:
    def _published(self, tmp_path, sha=SHA):
        store = LocalStore(tmp_path)
        publish_v4(store, sha=sha)
        return store

    def test_an_ok_smoke_flips_the_pointer(self, tmp_path) -> None:
        store = self._published(tmp_path)
        _write_smoke(store)
        token = _token(tmp_path, store)
        assert (
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
            == 0
        )
        assert current_release(store) == SHA

    def test_a_smoke_missing_a_required_extra_refuses_the_flip(self, tmp_path) -> None:
        """alpha-engine-config-I10069: a smoke that reports `ok` without ever
        proving the box's required extra installs and imports is a smoke
        that passed against a wheel the box cannot run — the defect that
        shipped e329f205 and died on its first replay arc,
        `No module named 'arcticdb'`."""
        store = self._published(tmp_path)
        _write_smoke(store, smoked_extras=())
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match=r"arcticdb"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) is None

    def test_a_smoke_manifest_with_no_smoked_extras_field_refuses_the_flip(self, tmp_path) -> None:
        """Absence must not read as coverage: a manifest from before this
        field existed at all — no `smoked_extras` key anywhere — must refuse
        exactly like one that names an incomplete set."""
        store = self._published(tmp_path)
        _write_smoke(store, smoked_extras=None)
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match=r"arcticdb"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) is None

    def test_a_smoke_that_smoked_more_than_required_is_not_refused(self, tmp_path) -> None:
        """A superset of the required extras is not a defect — only a missing
        required extra is."""
        store = self._published(tmp_path)
        _write_smoke(store, smoked_extras=("arcticdb", "something-else"))
        token = _token(tmp_path, store)
        assert (
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
            == 0
        )
        assert current_release(store) == SHA

    def test_a_failed_smoke_fails_the_deploy_and_leaves_the_pointer(self, tmp_path) -> None:
        """ "Nothing was promoted" and "nothing needed promoting" must not look
        the same on the surface."""
        store = self._published(tmp_path)
        _write_smoke(store, status="failed")
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match="untouched"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) is None

    def test_a_missing_smoke_manifest_refuses_rather_than_promoting(self, tmp_path) -> None:
        """Promoting without one would flip the pointer on a step that may
        never have executed."""
        store = self._published(tmp_path)
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match="no smoke manifest"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )

    def _flip(self, tmp_path, store, sha=SHA):
        token = _token(tmp_path, store)
        return deploy_main(
            ["flip", "--sha", sha, "--store", str(tmp_path), "--expect-pointer-file", token]
        )

    def test_the_flip_reads_its_own_releases_smoke_among_several_on_one_day(self, tmp_path) -> None:
        """`alpha-engine-config-I11033`: `smoke` files one manifest per
        invocation, so a day holding two deploys holds two smokes, and the
        flip SELECTS the one for its release. Here the other release's
        failed smoke finished LATER — under the old bare key it would have
        been the only manifest left, and this deploy would have read it."""
        store = self._published(tmp_path)
        _write_smoke(store, discriminator="2026-08-29-01JG0000000000000000000001")
        _write_smoke(
            store,
            sha=OTHER,
            status="failed",
            run_id="01JG0000000000000000000002",
            finished="2026-08-29T15:00:00Z",
            discriminator="2026-08-29-01JG0000000000000000000002",
        )
        assert self._flip(tmp_path, store) == 0
        assert current_release(store) == SHA

    def test_among_one_releases_smokes_the_latest_is_the_evidence(self, tmp_path) -> None:
        """A re-run smoke that FAILED after an earlier one passed must refuse
        the flip: the latest run of this release is what the deploy just ran."""
        store = self._published(tmp_path)
        _write_smoke(store, discriminator="2026-08-29-01JG0000000000000000000001")
        _write_smoke(
            store,
            status="failed",
            run_id="01JG0000000000000000000002",
            finished="2026-08-29T15:00:00Z",
            discriminator="2026-08-29-01JG0000000000000000000002",
        )
        with pytest.raises(SystemExit, match="untouched"):
            self._flip(tmp_path, store)
        assert current_release(store) is None

    def test_only_another_releases_smoke_refuses_rather_than_promoting(self, tmp_path) -> None:
        store = self._published(tmp_path)
        _write_smoke(store, sha=OTHER, discriminator="2026-08-29-01JG0000000000000000000002")
        with pytest.raises(SystemExit, match="no smoke manifest for release"):
            self._flip(tmp_path, store)
        assert current_release(store) is None

    def test_an_unreadable_smoke_beside_a_good_one_refuses_the_flip(self, tmp_path) -> None:
        """It could be the very smoke this deploy is looking for; "we could
        not read the evidence" never reads as "there is evidence"."""
        from crucible.calendar import resolve_trading_day

        store = self._published(tmp_path)
        _write_smoke(store, discriminator="2026-08-29-01JG0000000000000000000001")
        day = resolve_trading_day().isoformat()
        store.put_bytes(
            manifest_key("smoke", day, discriminator="2026-08-29-01JG0000000000000000000002"),
            b"not json",
        )
        with pytest.raises(SystemExit, match="could not be read"):
            self._flip(tmp_path, store)
        assert current_release(store) is None

    def test_a_smoke_manifest_missing_a_required_field_refuses_the_flip(self, tmp_path) -> None:
        """alpha-engine-config-I10682: before this, `_flip` read the smoke
        manifest via `load_store_document` (parses JSON, nothing more) and
        then dict-indexed `smoke.get("status")`/`.get("reason")` — a smoke
        manifest missing `status` entirely read as `None` several lines
        below, refusing the flip with a message that never named the real
        defect (the document, not the deploy). It now validates the smoke
        manifest whole, through `crucible.manifest.validate`/`RunManifestV2`,
        before any field is read off it."""
        store = self._published(tmp_path)
        _write_smoke(store)
        from crucible.calendar import resolve_trading_day

        day = resolve_trading_day().isoformat()
        manifest = only_manifest(store, "smoke", day)[1]
        del manifest["status"]
        store.put_bytes(manifest_key("smoke", day), json.dumps(manifest).encode())
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match="does not conform"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) is None

    def test_an_operator_rollback_during_the_smoke_fails_the_deploy(self, tmp_path) -> None:
        """The interval the compare-and-swap must cover is THE WHOLE SMOKE.

        `crucible release.pin` swaps against whatever is there right now,
        which is correct for an operator who has just looked — so an operator
        rolling back mid-deploy leaves a pointer this deploy never read. A
        flip that read its token immediately before the swap could not see
        that and silently undid the rollback; here the deploy FAILS and the
        rollback stands.
        """
        store = self._published(tmp_path)
        self._published(tmp_path, OTHER)
        self._published(tmp_path, PRIOR)
        pin(store, OTHER)  # the pointer as this deploy found it
        token = _token(tmp_path, store)  # captured BEFORE the smoke

        _write_smoke(store)  # the smoke for SHA runs and passes
        pin(store, PRIOR)  # ...and the operator rolls back mid-smoke, expect=None

        with pytest.raises(SystemExit, match="moved while the smoke"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) == PRIOR, "the operator's rollback must stand"

    def test_a_flip_without_a_captured_token_is_refused(self, tmp_path) -> None:
        """No fallback to reading the pointer here: that IS the microsecond
        window. A workflow that lost its capture step must fail the deploy,
        not degrade to the unprotected swap with nothing saying so."""
        store = self._published(tmp_path)
        _write_smoke(store)
        with pytest.raises(SystemExit, match="no pointer token"):
            deploy_main(
                [
                    "flip",
                    "--sha",
                    SHA,
                    "--store",
                    str(tmp_path),
                    "--expect-pointer-file",
                    str(tmp_path / "never-written.token"),
                ]
            )
        assert current_release(store) is None


class TestCapture:
    def test_it_writes_the_token_the_flip_will_swap_against(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        out = tmp_path / "t" / "pointer.token"
        assert (
            deploy_main(["capture", "--sha", SHA, "--store", str(tmp_path), "--out", str(out)]) == 0
        )
        assert out.read_bytes().decode("utf-8") == read_pointer(store, POINTER_KEY)[1]

    def test_the_unset_pointer_token_survives_the_round_trip(self, tmp_path) -> None:
        """ETAG_ABSENT contains a NUL byte. A token that had to survive shell
        quoting would one day arrive mangled and compare unequal to
        everything, failing a deploy that should have passed."""
        from crucible.store import ETAG_ABSENT

        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        out = tmp_path / "pointer.token"
        deploy_main(["capture", "--sha", SHA, "--store", str(tmp_path), "--out", str(out)])
        assert out.read_bytes().decode("utf-8") == ETAG_ABSENT
        _write_smoke(store)
        deploy_main(
            ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", str(out)]
        )
        assert current_release(store) == SHA


class TestRecord:
    def test_the_deploy_manifest_validates_against_the_run_schema(self, tmp_path) -> None:
        """§4.11: the deploy writes its own manifest in the run-manifest
        schema, so §4.5's page shows deploys beside runs."""
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        _write_smoke(store)
        token = tmp_path / "pointer.token"
        deploy_main(["capture", "--sha", SHA, "--store", str(tmp_path), "--out", str(token)])
        deploy_main(
            ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", str(token)]
        )
        deploy_main(
            [
                "record",
                "--sha",
                SHA,
                "--store",
                str(tmp_path),
                "--outcome",
                "success",
                "--run-url",
                "https://x",
            ]
        )
        from crucible.calendar import resolve_trading_day

        _key, manifest = only_manifest(store, "deploy", resolve_trading_day().isoformat())
        validate(manifest)
        assert manifest["status"] == "ok"

    def test_two_deploys_on_one_trading_day_file_two_manifests(self, tmp_path) -> None:
        """`alpha-engine-config-I11033`: `deploy` is on-demand (every push to
        main), so a second deploy on the same trading day must not overwrite
        the first. The bare `runs/deploy/{day}/run.json` kept only the last;
        the 2026-10-30 `alerts.sweep` named five such days. Re-recording the
        SAME deploy (same run_id) still lands on its own one key."""
        from crucible.release import write_deploy_manifest

        store = LocalStore(tmp_path)
        deploy_main(
            [
                "record",
                "--sha",
                SHA,
                "--store",
                str(tmp_path),
                "--outcome",
                "success",
                "--run-url",
                "https://x",
            ]
        )
        from crucible.calendar import resolve_trading_day

        day = resolve_trading_day().isoformat()
        first_key, first = only_manifest(store, "deploy", day)
        assert first_key == manifest_key("deploy", day, discriminator=first["discriminator"])
        assert first["discriminator"] == f"{first['calendar_date']}-{first['run_id']}"
        assert write_deploy_manifest(store, dict(first)) == first_key
        last = "A" if first["run_id"][-1] != "A" else "B"
        second = dict(first, run_id=first["run_id"][:-1] + last)
        second_key = write_deploy_manifest(store, second)
        assert second_key != first_key
        assert manifests_filed(store, "deploy", day) == sorted([first_key, second_key])

    def test_a_successful_job_whose_pointer_did_not_move_records_failed(self, tmp_path) -> None:
        """Derived, never declared. A deploy reporting ok while the pointer
        had not moved is the degraded-SUCCEEDED this system refuses."""
        store = LocalStore(tmp_path)
        deploy_main(
            [
                "record",
                "--sha",
                SHA,
                "--store",
                str(tmp_path),
                "--outcome",
                "success",
                "--run-url",
                "https://x",
            ]
        )
        from crucible.calendar import resolve_trading_day

        _key, manifest = only_manifest(store, "deploy", resolve_trading_day().isoformat())
        validate(manifest)
        assert manifest["status"] == "failed"
        assert "expected" in manifest["reason"]

    def test_recording_a_failed_deploy_still_exits_zero(self, tmp_path) -> None:
        """A recorder that failed the job a second time would mask which step
        actually broke."""
        assert (
            deploy_main(
                [
                    "record",
                    "--sha",
                    SHA,
                    "--store",
                    str(tmp_path),
                    "--outcome",
                    "failure",
                    "--run-url",
                    "https://x",
                ]
            )
            == 0
        )

    def test_a_corrupt_pointer_still_writes_a_failed_deploy_manifest(self, tmp_path) -> None:
        """alpha-engine-config-I9945: `_record` runs under `if: always()` so a
        deploy manifest must exist on this path too. Before the fix,
        `current_release(store)` went through `load_store_document` (the
        STRICT face) and raised `UnreadableDocumentError` straight out of
        `_record`, so the ONE job designed to always record wrote nothing at
        all for the deploy that observed the corruption."""
        store = LocalStore(tmp_path)
        store.put_bytes(POINTER_KEY, b"not json at all")
        assert (
            deploy_main(
                [
                    "record",
                    "--sha",
                    SHA,
                    "--store",
                    str(tmp_path),
                    "--outcome",
                    "success",
                    "--run-url",
                    "https://x",
                ]
            )
            == 0
        )
        from crucible.calendar import resolve_trading_day

        _key, manifest = only_manifest(store, "deploy", resolve_trading_day().isoformat())
        validate(manifest)
        assert manifest["status"] == "failed"
        assert "releases/current" in manifest["reason"]
        assert "unreadable" in manifest["reason"]

    def test_a_corrupt_smoke_manifest_still_writes_a_failed_deploy_manifest(self, tmp_path) -> None:
        """alpha-engine-config-I9945: the same absence-instead-of-failure gap
        applies to the smoke manifest, not only the pointer — the issue's own
        deliverable names both. Before the fix, `_record` never read the
        smoke manifest at all, so a `--outcome success` invocation (the shape
        a corrupted-just-before-record race, or a future caller relying on
        `_record` alone to catch it, would produce) reported `ok` against a
        smoke manifest that cannot actually be trusted. Planting a corrupt
        smoke manifest here must produce the same shape as the corrupt
        pointer above: a `status: failed` manifest naming the unreadable key,
        never a raise that leaves this always()-run step with nothing
        written."""
        from crucible.calendar import resolve_trading_day

        store = LocalStore(tmp_path)
        day = resolve_trading_day().isoformat()
        store.put_bytes(manifest_key("smoke", day), b"not json at all")
        assert (
            deploy_main(
                [
                    "record",
                    "--sha",
                    SHA,
                    "--store",
                    str(tmp_path),
                    "--outcome",
                    "success",
                    "--run-url",
                    "https://x",
                ]
            )
            == 0
        )
        _key, manifest = only_manifest(store, "deploy", day)
        validate(manifest)
        assert manifest["status"] == "failed"
        assert manifest_key("smoke", day) in manifest["reason"]
        assert "unreadable" in manifest["reason"]

    def test_an_absent_smoke_manifest_is_not_a_fault(self, tmp_path) -> None:
        """An earlier step (build, publish) can fail before the smoke ever
        runs — that leaves no smoke manifest at all, which is ABSENT, not
        UNREADABLE, and must not be conflated with the corrupt-manifest case
        above. The existing pointer-derived failure reason still applies."""
        store = LocalStore(tmp_path)
        assert (
            deploy_main(
                [
                    "record",
                    "--sha",
                    SHA,
                    "--store",
                    str(tmp_path),
                    "--outcome",
                    "failure",
                    "--run-url",
                    "https://x",
                ]
            )
            == 0
        )
        from crucible.calendar import resolve_trading_day

        _key, manifest = only_manifest(store, "deploy", resolve_trading_day().isoformat())
        validate(manifest)
        assert manifest["status"] == "failed"
        assert "outcome='failure'" in manifest["reason"]


class TestAMalformedShaIsRefusedBeforeAnyStep:
    """`alpha-engine-config-I10506`: `deploy.yml`'s `workflow_dispatch` `sha`
    input is OPERATOR-TYPED (`inputs.sha || github.sha`), so a malformed
    value is a real, reachable path. `record` used to paper over it with
    `_UNKNOWN_SHA` (the all-zero placeholder) rather than refuse; `main` now
    refuses ANY malformed `--sha` before any of the four steps runs."""

    @pytest.mark.parametrize(
        "bad_sha",
        [
            "0" * 40,  # the placeholder itself
            "a" * 39,  # too short
            "a" * 41,  # too long
            "g" * 40,  # not hex
            "A" * 40,  # uppercase — the pattern is lowercase-only
            "not-a-sha-at-all",
        ],
    )
    def test_record_refuses_a_malformed_sha(self, tmp_path, bad_sha: str) -> None:
        with pytest.raises(SystemExit, match="40-character"):
            deploy_main(
                [
                    "record",
                    "--sha",
                    bad_sha,
                    "--store",
                    str(tmp_path),
                    "--outcome",
                    "success",
                    "--run-url",
                    "https://x",
                ]
            )
        assert not (tmp_path / "runs").exists(), (
            "a refused --sha must not reach any step, and no manifest — placeholder "
            "or otherwise — is written for it"
        )

    def test_publish_refuses_a_malformed_sha_before_touching_the_store(self, tmp_path) -> None:
        with pytest.raises(SystemExit, match="40-character"):
            deploy_main(
                [
                    "publish",
                    "--sha",
                    "0" * 40,
                    "--store",
                    str(tmp_path),
                    "--wheel",
                    str(tmp_path / "does-not-exist.whl"),
                    "--release-json",
                    str(tmp_path / "does-not-exist.json"),
                    "--wheelhouse",
                    str(tmp_path / "no-wheelhouse"),
                    "--provenance-json",
                    str(tmp_path / "does-not-exist.json"),
                ]
            )


class TestTheWorkflowItself:
    @pytest.fixture
    def workflow(self) -> dict:
        return yaml.safe_load(DEPLOY_YML.read_text(encoding="utf-8"))

    def _release_steps(self, workflow: dict) -> list[dict]:
        return workflow["jobs"]["release"]["steps"]

    def test_the_identity_check_reads_it_back_from_aws(self, workflow: dict) -> None:
        """A guard must be falsifiable by something other than editing itself.

        The predicate this replaced compared ${DEPLOY_ROLE_ARN} against the
        literal `env` sets it eleven lines above, in the same file, with no
        input, override or dispatch path that could make them differ — so it
        could only be false if someone edited one of two adjacent lines, and
        the "silent fallback" it claimed to prevent was not something this
        workflow could do (`role-to-assume` is that same variable). What the
        assumed identity actually is IS falsifiable, and only AWS can say.
        """
        steps = self._release_steps(workflow)
        check = [s for s in steps if "get-caller-identity" in json.dumps(s)]
        assert check, (
            "the role guard must read the identity back from AWS; a comparison of an "
            "env var against the literal that sets it checks nothing"
        )
        body = json.dumps(check[0])
        # The deploy role's own name is no longer a literal anywhere in this
        # public tree (`alpha-engine-config-I10156`) — it is built from
        # `vars.CRUCIBLE_ROLE_PREFIX` in `DEPLOY_ROLE_ARN` and the message
        # below names it only via `${expected}`.
        assert "deploy identity" in body
        assert "github-actions-lambda-deploy" in body, (
            "the check must name the role it is refusing to be, or the message does "
            "not tell an operator what nearly happened"
        )
        assert "crucible-v2.yaml" in body, (
            "and it must name the stack that creates the role, because 'the v2 stack "
            "is not applied yet' is the failure an operator will actually hit"
        )

    def test_no_step_asserts_an_env_var_against_the_literal_that_sets_it(
        self, workflow: dict
    ) -> None:
        """The tautology, refused by name so it cannot come back.

        `DEPLOY_ROLE_ARN` is declared in exactly one place. Any `run:` block
        comparing `${DEPLOY_ROLE_ARN}` to that same literal is restating it,
        and burns a runner to do so.
        """
        arn = workflow["env"]["DEPLOY_ROLE_ARN"]
        for name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                script = step.get("run") or ""
                if "DEPLOY_ROLE_ARN" in script and arn in script:
                    raise AssertionError(
                        f"{name}/{step.get('name')} compares ${{DEPLOY_ROLE_ARN}} against "
                        f"{arn}, the literal that sets it eleven lines above. That "
                        "predicate can only be false if someone edits one of two "
                        "adjacent lines."
                    )

    def test_the_identity_is_confirmed_before_anything_is_written(self, workflow: dict) -> None:
        """A wrong identity must fail the deploy having touched no bucket."""
        names = [json.dumps(s) for s in self._release_steps(workflow)]
        confirm = next(i for i, s in enumerate(names) if "get-caller-identity" in s)
        credentials = next(i for i, s in enumerate(names) if "configure-aws-credentials" in s)
        publish = next(i for i, s in enumerate(names) if "crucible.deploy publish" in s)
        assert credentials < confirm < publish

    def test_the_pointer_token_is_captured_before_the_smoke(self, workflow: dict) -> None:
        """C6: the compare-and-swap is only worth the name over the interval
        it covers, and that interval is the whole smoke — the minutes-long
        window in which an operator rollback can land."""
        names = [json.dumps(s) for s in self._release_steps(workflow)]
        capture = next(i for i, s in enumerate(names) if "crucible.deploy capture" in s)
        smoke = next(i for i, s in enumerate(names) if "crucible smoke" in s)
        flip = next(i for i, s in enumerate(names) if "crucible.deploy flip" in s)
        assert capture < smoke < flip, (
            "capturing the token after the smoke leaves a race window microseconds "
            "wide, which is the one race the concurrency group already serialises away"
        )
        assert "--expect-pointer-file" in names[flip], (
            "the flip must swap against the captured token, not one it reads itself"
        )

    def test_every_action_is_pinned_to_a_sha(self, workflow: dict) -> None:
        """A floating tag is a supply-chain hole: the tag moves, the workflow
        does not, and nothing announces the change."""
        uses = re.findall(r"uses:\s*(\S+)", DEPLOY_YML.read_text(encoding="utf-8"))
        for ref in uses:
            if ref.startswith("./"):
                continue
            _, _, version = ref.partition("@")
            assert re.fullmatch(r"[0-9a-f]{40}", version), f"{ref} is not SHA-pinned"

    def test_permissions_are_default_deny_at_the_workflow_level(self, workflow: dict) -> None:
        assert workflow["permissions"] == {}

    def test_only_the_release_job_may_mint_an_oidc_token(self, workflow: dict) -> None:
        minting = {
            name
            for name, job in workflow["jobs"].items()
            if (job.get("permissions") or {}).get("id-token") == "write"
        }
        assert minting == {"release", "release-staging"}

    def test_a_deploy_asks_the_dispatcher_to_resume_only_a_failed_week(
        self, workflow: dict
    ) -> None:
        """alpha-engine-config-I13712: after the flip and the deploy manifest,
        the release asks the dispatcher to resume the weekly arc, and only a
        week whose arc READS failed may launch anything (`only_if_failed`)."""
        steps = workflow["jobs"]["release"]["steps"]
        names = [step.get("name", "") for step in steps]
        resume = steps[-1]
        assert resume["name"] == "Ask the dispatcher to resume the week if its arc reads failed"
        assert names.index("Record the deploy manifest") == len(steps) - 2
        assert "vars.CRUCIBLE_DISPATCHER_FUNCTION != ''" in resume["if"]
        assert "success()" in resume["if"]
        assert resume.get("continue-on-error") is True, (
            "the release is live before this step; a failed request must not mark it failed"
        )
        assert "only_if_failed: true" in resume["run"]
        assert 'args: "--skip-if-ok"' in resume["run"]
        assert "--date" not in resume["run"], (
            "the dispatcher binds the week; a deploy never names one"
        )

    def test_the_staging_release_is_the_prod_release_against_the_staging_store(
        self, workflow: dict
    ) -> None:
        """alpha-engine-config-I12518: `release-staging` runs the SAME steps as
        `release` (publish, offline-install proof, capture, smoke, flip, record)
        and differs only in which account, role and store it targets, all from
        STAGING_* repository variables, and in `fit`, whose lists staging does
        not publish. It never gates prod: it needs only
        `build`, and the failure notifier does not wait on it."""
        jobs = workflow["jobs"]
        prod, stg = jobs["release"], jobs["release-staging"]

        def dump(steps: list[dict]) -> list[str]:
            return [
                json.dumps(x, sort_keys=True).replace("STAGING_AWS_ACCOUNT_ID", "AWS_ACCOUNT_ID")
                for x in steps
            ]

        steps = list(prod["steps"])
        [fit] = [i for i, x in enumerate(steps) if "crucible.deploy fit" in x.get("run", "")]
        [flip] = [i for i, x in enumerate(steps) if "crucible.deploy flip" in x.get("run", "")]
        assert fit < flip, "a release that does not fit must not go live first"
        del steps[fit]
        assert dump(stg["steps"]) == dump(steps)
        assert stg["needs"] == ["build"]
        assert set(stg["env"]) == {"AWS_ACCOUNT_ID", "DEPLOY_ROLE_ARN", "STORE_URI"}
        assert all("vars.STAGING_" in v for v in stg["env"].values())
        assert "vars.STAGING_CRUCIBLE_STORE_URI" in stg["if"]
        assert "vars.STAGING_AWS_ACCOUNT_ID" in stg["if"]
        assert "release-staging" not in jobs["notify-main-failure"]["needs"]

    def test_a_superseded_deploy_is_not_cancelled_mid_smoke(self, workflow: dict) -> None:
        """Cancelling mid-smoke leaves a release published with no verdict,
        indistinguishable from one never attempted."""
        assert workflow["concurrency"]["cancel-in-progress"] is False

    def test_the_deploy_carries_no_run_this_after_merging_instruction(self) -> None:
        """A PR must be deployable by the merge button alone. Hitting merge is
        Brian's LAST action."""
        text = DEPLOY_YML.read_text(encoding="utf-8").lower()
        assert "after merging" not in text.replace("after merging is", "")
        assert "form 1" in DEPLOY_YML.read_text(encoding="utf-8")

    def test_every_job_declares_a_timeout(self, workflow: dict) -> None:
        for name, job in workflow["jobs"].items():
            if "uses" in job:  # a reusable workflow carries its own
                continue
            assert job.get("timeout-minutes"), f"{name} has no timeout"

    def test_the_pointer_flip_reads_a_manifest_rather_than_an_exit_code(self) -> None:
        """A caller-supplied "it passed" promotes a build whose smoke quietly
        did nothing."""
        text = DEPLOY_YML.read_text(encoding="utf-8")
        assert "crucible.deploy flip" in text
        assert "Flip releases/current on an ok smoke" in text

    def test_the_flip_is_gated_on_a_real_pip_install_not_only_the_upload(
        self, workflow: dict
    ) -> None:
        """alpha-engine-config-I9908: `pointer_flipped_on_smoke` went MET on
        every release this pipeline ever published, and none of them could
        be installed anywhere — the smoke's S3 reads prove the bytes landed,
        never that pip accepts the filename. A step that downloads the
        JUST-PUBLISHED object and `pip install`s it into a throwaway venv
        must run, and must run BEFORE the flip: a step failure stops the
        job, so an unpip-installable wheel can never reach
        `releases/current`."""
        names = [json.dumps(s) for s in self._release_steps(workflow)]
        publish = next(i for i, s in enumerate(names) if "crucible.deploy publish" in s)
        install_proof = next(i for i, s in enumerate(names) if "pip install" in s)
        flip = next(i for i, s in enumerate(names) if "crucible.deploy flip" in s)
        assert publish < install_proof < flip, (
            "the install proof must run against a wheel already PUBLISHED, and must "
            "gate the flip — installed anywhere else in the sequence, it proves "
            "nothing about what the pointer is about to promote"
        )
        proof_step = self._release_steps(workflow)[install_proof]
        script = proof_step["run"]
        assert "aws s3 cp" in script, (
            "must download the object this deploy just PUBLISHED, not the local build artifact"
        )
        assert "crucible --version" in script, (
            "must actually run the installed console script, not just call pip install"
        )

    def test_the_install_proof_installs_the_wheel_under_its_published_filename(
        self, workflow
    ) -> None:
        """Measured 2026-09-03 (run 33778251060, the first deploy after
        crucible-PR59 merged): the proof downloaded the wheel as
        `/tmp/crucible-install-proof.whl` and pip refused it — `is not a
        valid wheel filename` — which is the I9908 defect re-created inside
        the step that proves its fix. pip validates the FILENAME (PEP 427),
        so a renamed wheel is a different artifact. Since
        alpha-engine-config-I10812 pip reaches the wheel through a hashed
        requirement built from the PUBLISHED record's own `wheel_filename`,
        and the download destination keeps the build's filename."""
        names = [json.dumps(s) for s in self._release_steps(workflow)]
        install_proof = next(i for i, s in enumerate(names) if "pip install" in s)
        step = self._release_steps(workflow)[install_proof]
        script = step["run"]
        assert step["env"]["WHEEL_FILENAME"] == "${{ needs.build.outputs.wheel_filename }}"
        assert '"${proof}/${WHEEL_FILENAME}"' in script, (
            "the download destination must keep the published wheel filename"
        )
        assert 'r["wheel_filename"]' in script and "--hash=sha256:" in script, (
            "pip must install the wheel by the record's own filename, hash-checked"
        )
        assert "crucible-install-proof.whl" not in script, (
            "a renamed wheel is what pip refused on 2026-09-03"
        )

    def test_the_install_proof_smokes_the_extras_pyproject_declares(self, workflow) -> None:
        """alpha-engine-config-I10069: the smoke greened a wheel whose data
        layer could not import — `No module named 'arcticdb'`. The extra
        NAMES are derived from `pyproject.toml` at build time (never restated,
        crucible/AGENTS.md: no suppression collections), recorded on the
        release, installed from that record, and the import is exercised
        before the flip can trust it."""
        build = next(
            s
            for s in workflow["jobs"]["build"]["steps"]
            if "crucible.wheelhouse" in s.get("run", "")
        )
        assert "tomllib" in build["run"] and "optional-dependencies" in build["run"]
        names = [json.dumps(s) for s in self._release_steps(workflow)]
        install_proof = next(i for i, s in enumerate(names) if "pip install" in s)
        smoke = next(i for i, s in enumerate(names) if "crucible smoke" in s)
        script = self._release_steps(workflow)[install_proof]["run"]
        assert "[arcticdb]" not in script and "[arcticdb]" not in build["run"], (
            "the extra name must never be restated as a literal in the workflow — "
            "it belongs in exactly one place, pyproject.toml"
        )
        assert "nousergon_lib.arcticdb, arcticdb" in script, (
            "the proof must actually import the module the data layer needs, not "
            "just install the extra's dependency"
        )
        assert install_proof < smoke, (
            "the extras must be proven before the smoke that gates the flip runs"
        )
        assert "CRUCIBLE_SMOKED_EXTRAS" in script and "GITHUB_ENV" in script, (
            "the verified extras must be handed to the Smoke step so its manifest "
            "can record what was actually proven"
        )


class TestTheSmokeGate:
    """The smoke is what the pointer flip is gated on, so it is tested here
    beside the flip rather than beside the other jobs.

    §4.11's own stated failure mode: "a gate that only proves the process
    started would promote a build that cannot reach its own data". Every test
    in this class is a state in which the smoke used to report `ok` with
    `smoke_ok` value 1.0 and an empty `inputs[]`.
    """

    @pytest.fixture(autouse=True)
    def _installed_from_the_synthetic_wheelhouse(self, monkeypatch):
        """`deploy.yml` runs the smoke from the offline install of the
        published wheelhouse and exports its digest (alpha-engine-config-
        I10812); every smoke here models that, unless a test unsets it."""
        monkeypatch.setenv("CRUCIBLE_WHEELHOUSE_DIGEST", SYNTHETIC_DIGEST)

    def _args(self, tmp_path, sha=SHA):
        import argparse
        import datetime as dt

        return argparse.Namespace(
            store=str(tmp_path), release=sha, trading_day=dt.date(2026, 8, 28)
        )

    def _run(self, tmp_path, sha=SHA):
        from crucible.track_c import smoke_handler

        return smoke_handler(self._args(tmp_path, sha))

    def _manifest(self, tmp_path):
        return only_manifest(LocalStore(tmp_path), "smoke", "2026-08-28")[1]

    def _metric(self, manifest, name="smoke_ok"):
        return next(m for m in manifest["metrics"] if m["name"] == name)

    def test_an_empty_store_fails_the_smoke(self, tmp_path) -> None:
        """The reproduction: an empty store, no wheel for the sha, no
        releases/current — and the smoke exited 0, wrote `status: ok`, an
        empty `inputs[]` and `smoke_ok` value 1.0. deploy.yml then flipped
        the pointer on that manifest."""
        with pytest.raises(FileNotFoundError, match="not published"):
            self._run(tmp_path)
        assert self._manifest(tmp_path)["status"] == "failed"

    def test_a_sha_with_no_wheel_fails_even_when_other_releases_exist(self, tmp_path) -> None:
        """The gate is about the build being promoted, not about the store
        being non-empty."""
        store = LocalStore(tmp_path)
        publish_release(
            store, sha=OTHER, wheel=b"w", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        with pytest.raises(FileNotFoundError, match=SHA):
            self._run(tmp_path)

    def test_a_wheel_whose_bytes_do_not_match_the_record_fails(self, tmp_path) -> None:
        """A truncated or clobbered upload. Nothing downstream re-hashes, so
        the first symptom would be an install failure on a box at 06:30."""
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        store.put_bytes(wheel_key(SHA), b"something else entirely")
        with pytest.raises(ValueError, match="hashes to"):
            self._run(tmp_path)

    def test_a_release_json_describing_another_build_fails(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        publish_release(
            store, sha=OTHER, wheel=b"w2", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        store.put_bytes(release_json_key(SHA), store.get_bytes(release_json_key(OTHER)))
        with pytest.raises(ValueError, match="describes"):
            self._run(tmp_path)

    def test_a_corrupt_pointer_fails_the_smoke_rather_than_reading_as_a_broken_build(
        self, tmp_path
    ) -> None:
        """Review of alpha-engine-config-I9932 (crucible-PR83 round 1): with
        the sha check only inside `resolve_published_wheel`, a
        `releases/current` naming `NOT-A-VALID-SHA` fell into the pointed-
        release branch's swallow beside the three record conditions, and the
        smoke exited 0 / `ok` — the flip would have proceeded over a corrupt
        pointer. On `main` before PR83 the same store raised. The pointer's
        shape is now validated BEFORE the swallow: a raise, a `failed`
        manifest, no flip.

        `alpha-engine-config-I9847` (wave 2): the refusal now comes from
        `ReleasePointerDocument` (via `release.parse_release_pointer`)
        rather than from `release.assert_sha` — a `sha` this malformed never
        reaches `assert_sha` any more, it is refused one step earlier, at the
        document boundary, with the SAME "does not conform" message shape
        every other boundary in this migration raises."""
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        store.put_bytes(
            POINTER_KEY,
            json.dumps(
                {
                    "sha": "NOT-A-VALID-SHA",
                    "target": "current",
                    "pinned_at": "2026-06-01T00:00:00Z",
                }
            ).encode("utf-8"),
        )
        with pytest.raises(ValueError, match="does not conform to a release pointer"):
            self._run(tmp_path)
        assert self._manifest(tmp_path)["status"] == "failed"

    def test_a_passing_smoke_records_the_artifacts_it_actually_read(self, tmp_path) -> None:
        """`inputs: []` on a gate is the signature of a gate that read
        nothing."""
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        assert self._run(tmp_path) == 0
        manifest = self._manifest(tmp_path)
        assert manifest["status"] == "ok"
        keys = {i["key"] for i in manifest["inputs"]}
        assert wheel_key(SHA) in keys and release_json_key(SHA) in keys

    def test_smoke_ok_is_counted_not_asserted(self, tmp_path) -> None:
        """It was the literal string "OK" and the literal 1.0 on every run it
        survived, which is indistinguishable from a metric that did nothing.

        Here the same passing smoke reports BREACH because a live read found
        a real defect — `releases/current` naming a sha whose wheel is gone —
        which is a fact about the system a constant cannot express.
        """
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        publish_release(
            store, sha=OTHER, wheel=b"w2", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        pin(store, OTHER, target=None)
        (tmp_path / wheel_key(OTHER)).unlink()

        assert self._run(tmp_path) == 0  # the flip is the REMEDY; it must still deploy
        metric = self._metric(self._manifest(tmp_path))
        assert metric["status"] == "BREACH"
        assert OTHER in metric["status_reason"]

    def test_smoke_ok_value_moves_with_what_was_read(self, tmp_path) -> None:
        """A value that is the same number on a bootstrap store and on a
        populated one is not a measurement."""
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        self._run(tmp_path)
        bootstrap = self._metric(self._manifest(tmp_path))["value"]

        pin(store, SHA)  # now the pointer is set and runs/ is non-empty
        self._run(tmp_path)
        # Two invocations, two manifests (`alpha-engine-config-I11033`): the
        # first is no longer overwritten, and within one calendar day the
        # per-invocation keys sort in run order.
        first_key, second_key = manifests_filed(store, "smoke", "2026-08-28")
        assert self._metric(json.loads(store.get_bytes(first_key)))["value"] == bootstrap
        populated = self._metric(json.loads(store.get_bytes(second_key)))["value"]
        assert populated > bootstrap, (bootstrap, populated)

    def test_smoke_ok_records_the_extras_the_environment_says_were_smoked(
        self, tmp_path, monkeypatch
    ) -> None:
        """alpha-engine-config-I10069: `deploy.yml`'s install-proof step
        installs the published wheel with the required extra(s), imports
        each one's module, and hands the verified set forward as
        `$CRUCIBLE_SMOKED_EXTRAS` via `$GITHUB_ENV` — this is that handoff's
        other end, recorded on the manifest `crucible.deploy._flip` reads."""
        monkeypatch.setenv("CRUCIBLE_SMOKED_EXTRAS", "arcticdb")
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        assert self._run(tmp_path) == 0
        metric = self._metric(self._manifest(tmp_path))
        assert metric["smoked_extras"] == ["arcticdb"]

    def test_smoke_ok_records_no_extras_when_the_environment_says_nothing(
        self, tmp_path, monkeypatch
    ) -> None:
        """Absence must not read as coverage: an unset (or blank)
        `$CRUCIBLE_SMOKED_EXTRAS` records an EMPTY list, never a guess, so a
        smoke run outside `deploy.yml`'s install-proof step cannot silently
        pass the flip's extras check."""
        monkeypatch.delenv("CRUCIBLE_SMOKED_EXTRAS", raising=False)
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        assert self._run(tmp_path) == 0
        metric = self._metric(self._manifest(tmp_path))
        assert metric["smoked_extras"] == []

    def test_no_read_path_is_declared_required_and_then_never_enforced(self) -> None:
        """`SMOKE_READS` carried a `required` column that was False on every
        row: a column with one value, reading as if some read somewhere could
        fail the smoke while none could."""
        from crucible.track_c import SMOKE_READS

        for entry in SMOKE_READS:
            assert len(entry) == 2, (
                f"{entry} still carries a required flag. What gates the flip is the "
                "release verification, which raises; these rows are observations."
            )


class TestOpenStoreRejectsAnUnknownScheme:
    """alpha-engine-config-I9817's "found running it": a relative `file://`
    store URI is a mistyped store URI, and AGENTS.md rule 5 says the default
    is raise. Before this fix, `crucible.store.open_store` (what every CLI
    `--store` flag resolves through, `deploy.py` included) fell through any
    unrecognized scheme straight to `LocalStore(target)`, which treats the
    whole URI string — including the `file://` prefix — as a directory name.
    Demonstrated live: `--store file://./store` wrote to
    `./file:/store/releases/<sha>/release.json`, one directory named `file:`
    away from what the caller meant, and reported success.
    """

    def test_a_relative_file_scheme_uri_raises(self, tmp_path, monkeypatch) -> None:
        from crucible.store import open_store

        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="unsupported store scheme"):
            open_store("file://./store")
        # The defect's own symptom: no `file:` directory materializes.
        assert not (tmp_path / "file:").exists()

    def test_publish_with_a_relative_file_scheme_uri_raises_before_any_write(
        self, tmp_path, monkeypatch
    ) -> None:
        """The exact repro from the issue: `crucible.deploy publish --store
        file://./store` must refuse rather than silently publish under a
        `file:` directory."""
        monkeypatch.chdir(tmp_path)
        wheel_path = tmp_path / wheel_filename_for(SHA)
        wheel_path.write_bytes(WHEEL_BYTES)
        meta = tmp_path / "release.json"
        meta.write_text(_release_json(SHA, wheel=WHEEL_BYTES))
        prov = tmp_path / "provenance.json"
        prov.write_text(_provenance_json(SHA))
        with pytest.raises(ValueError, match="unsupported store scheme"):
            deploy_main(
                [
                    "publish",
                    "--sha",
                    SHA,
                    "--store",
                    "file://./store",
                    "--wheel",
                    str(wheel_path),
                    "--release-json",
                    str(meta),
                    "--provenance-json",
                    str(prov),
                    "--wheelhouse",
                    str(tmp_path / "no-wheelhouse"),
                ]
            )
        assert not (tmp_path / "file:").exists()
