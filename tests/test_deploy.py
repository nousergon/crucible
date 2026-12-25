"""The deploy steps, and the workflow that drives them.

Workflow rules are tested here instead of in a separate guard workflow.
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
    """Just enough of boto3's S3 client to show that `deploy._publish` locks what it writes.

    See `test_release._FakeS3Client` for why this is not the shared `FakeS3`.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.retentions: dict[str, dict] = {}

    def put_object(self, **kw) -> dict:
        self.objects[kw["Key"]] = kw["Body"]
        # The lock goes on the PUT. There is no `put_object_retention` here, so a separate call
        # would fail.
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
    """The deterministic identity record, release.v4, with its wheelhouse.

    `wheel_sha256` is computed from the bytes, because a fixed placeholder would make the
    integrity check impossible to fail. Pass `wheel_sha256=` only to break the match on purpose.
    """
    return release_json_v4(sha, wheel=wheel, wheel_sha256=wheel_sha256, wheelhouse=wheelhouse)


def _provenance_json(sha=SHA, *, run_id: str = "1", run_attempt: str = "1") -> str:
    """This attempt's provenance: the three fields that change on every rebuild of the same
    commit.
    """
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
    """The pointer token as `capture` writes it before the smoke.

    Every flip test uses this, so a flip that stopped requiring the token fails.
    """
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
    """A complete `run_manifest.v2` smoke manifest.

    `_flip` validates the whole document first, so a missing field would fail every flip test for
    the wrong reason.
    """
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
    # The digest of the wheelhouse the smoke installed from. None models a smoke run from anything
    # else.
    if wheelhouse_digest is not None:
        manifest["wheelhouse_digest"] = wheelhouse_digest
    # Covers the required extras by default, so a flip test only refuses on them when it asks to.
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
        # Must match the record's `wheel_filename`, or `_publish` refuses it.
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
        """Later checks trust `wheel_sha256`, so it must match the bytes when published."""
        store_dir = tmp_path / "store"
        with pytest.raises(SystemExit, match="hashes to"):
            self._publish(
                tmp_path,
                store_dir,
                release_json=_release_json(SHA, wheel_sha256="0" * 64),
            )
        assert not LocalStore(store_dir).exists(wheel_key(SHA))

    def test_republishing_different_bytes_for_a_published_sha_is_refused(self, tmp_path) -> None:
        """Rollback needs the wheel under a sha to stay the one that was tested, even if a re-run
        rebuilds it.
        """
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
        """Re-running an unchanged commit is a no-op, and each attempt keeps its own provenance
        record.
        """
        store_dir = tmp_path / "store"
        assert self._publish(tmp_path, store_dir, run_id="33572214728") == 0
        assert self._publish(tmp_path, store_dir, run_id="33572299999") == 0
        store = LocalStore(store_dir)
        assert store.exists(provenance_key(SHA, "33572214728", "1"))
        assert store.exists(provenance_key(SHA, "33572299999", "1"))

    def test_two_publishes_naming_the_same_attempt_with_differing_bytes_raise(
        self, tmp_path
    ) -> None:
        """The provenance record is the only lasting trace of an attempt, so a different one for the
        same attempt must raise and not replace it.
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
        """The Object Lock must be requested on the PUT here too, because CI publishes through this
        path.
        """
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
        """A record and a provenance that break their schemas, published through the CLI
        `deploy.yml` runs, must fail, name the violations and leave the store empty.
        """
        store_dir = tmp_path / "store"
        bad_release_json = json.dumps(
            {
                "schema_version": "release.v99",
                "sha": SHA,
                "lockfile_sha256": "z" * 64,
                "wheel_sha256": sha256_hex(WHEEL_BYTES),
                # Present but invalid, so the schema reports every bad field at once.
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
        # Building `ReleaseRecord` raises before any key is written.
        store = LocalStore(store_dir)
        assert not store.exists(wheel_key(SHA))
        assert not store.exists(release_json_key(SHA))
        assert not store.exists(provenance_key(SHA, "1", "1"))

    def test_a_schema_refused_provenance_also_fails_loud_before_any_write(self, tmp_path) -> None:
        """Provenance is written after the identity keys, so a bad one must be refused before they
        land.
        """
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
        """A smoke that never imported a required extra passed a wheel the box cannot run."""
        store = self._published(tmp_path)
        _write_smoke(store, smoked_extras=())
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match=r"arcticdb"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) is None

    def test_a_smoke_manifest_with_no_smoked_extras_field_refuses_the_flip(self, tmp_path) -> None:
        """A manifest with no `smoked_extras` field must be refused like an incomplete list."""
        store = self._published(tmp_path)
        _write_smoke(store, smoked_extras=None)
        token = _token(tmp_path, store)
        with pytest.raises(SystemExit, match=r"arcticdb"):
            deploy_main(
                ["flip", "--sha", SHA, "--store", str(tmp_path), "--expect-pointer-file", token]
            )
        assert current_release(store) is None

    def test_a_smoke_that_smoked_more_than_required_is_not_refused(self, tmp_path) -> None:
        """Only a missing required extra refuses the flip; additional ones are fine."""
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
        """Two deploys in one day leave two smokes. The other release's failed smoke finished later
        here, and the flip must still pick its own.
        """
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
        """The refusal must name the broken document, not read a missing `status` as a failed
        smoke.
        """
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
        """The compare-and-swap must cover the whole smoke. A flip that read its token just before
        the swap would silently undo an operator's rollback.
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
        """Reading the pointer here instead would leave the smoke unprotected without saying so."""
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
        """ETAG_ABSENT contains a NUL byte, which shell quoting could mangle into a value that never
        matches.
        """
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
        """A second deploy on the same day must not overwrite the first. Recording the same run
        again uses the same key.
        """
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
        """`_record` runs under `if: always()`, so it must file a manifest even when the pointer
        cannot be read.
        """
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
        """Even with `--outcome success`, an unreadable smoke manifest must give a `failed` deploy
        manifest naming the key, not a raise and not `ok`.
        """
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
        """An earlier step can fail before the smoke runs, so a missing manifest is not an
        unreadable one.
        """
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
    """An operator types the `sha` input, so `main` refuses a malformed one before any step runs."""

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
        """The check must ask AWS which identity was assumed. Comparing two values set in the same
        file could never fail.
        """
        steps = self._release_steps(workflow)
        check = [s for s in steps if "get-caller-identity" in json.dumps(s)]
        assert check, (
            "the role guard must read the identity back from AWS; a comparison of an "
            "env var against the literal that sets it checks nothing"
        )
        body = json.dumps(check[0])
        # The role name is built from a repository variable, so the message shows it only as
        # `${expected}`.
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
        """Comparing `${DEPLOY_ROLE_ARN}` with the literal that sets it is always true."""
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
        """An operator can roll back during the smoke, so the token must be read before it."""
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
        """After the flip and the manifest, the release asks for the weekly arc to resume, and only
        a week that failed may launch (`only_if_failed`).
        """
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
        """`release-staging` runs the same steps as `release` and differs only in its STAGING_*
        targets.

        It never holds up production: it needs only `build`, and the failure notifier does not
        wait for it.
        """
        jobs = workflow["jobs"]
        prod, stg = jobs["release"], jobs["release-staging"]

        def dump(steps: list[dict]) -> list[str]:
            return [
                json.dumps(x, sort_keys=True).replace("STAGING_AWS_ACCOUNT_ID", "AWS_ACCOUNT_ID")
                for x in steps
            ]

        assert dump(stg["steps"]) == dump(prod["steps"])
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
        """Merging must be the last manual step of a deploy."""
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
        """The smoke proves the bytes landed, not that pip accepts them. The published wheel must be
        installed before the flip.
        """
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
        """pip checks the filename, so the wheel must be downloaded under the published name."""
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
        """Extras are read from `pyproject.toml`, recorded on the release, installed and imported
        before the flip.
        """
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
    """The smoke gates the pointer flip, so each of these broken states must fail it."""

    @pytest.fixture(autouse=True)
    def _installed_from_the_synthetic_wheelhouse(self, monkeypatch):
        """Export the wheelhouse digest as `deploy.yml` does; a test may unset it."""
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
        """An empty store that passed would let the deploy flip the pointer to nothing."""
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
        """The pointer's shape is checked before the branch that tolerates a broken pointed-to
        release, or a corrupt pointer would pass.
        """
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
        """The smoke passes but reports BREACH, because `releases/current` names a sha whose wheel
        is gone. A constant 1.0 could not show that.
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
        # Two runs file two manifests, and keys within one day sort in run order.
        first_key, second_key = manifests_filed(store, "smoke", "2026-08-28")
        assert self._metric(json.loads(store.get_bytes(first_key)))["value"] == bootstrap
        populated = self._metric(json.loads(store.get_bytes(second_key)))["value"]
        assert populated > bootstrap, (bootstrap, populated)

    def test_smoke_ok_records_the_extras_the_environment_says_were_smoked(
        self, tmp_path, monkeypatch
    ) -> None:
        """The install proof passes the extras it verified in `$CRUCIBLE_SMOKED_EXTRAS`; the smoke
        records them for `_flip`.
        """
        monkeypatch.setenv("CRUCIBLE_SMOKED_EXTRAS", "arcticdb")
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        assert self._run(tmp_path) == 0
        metric = self._metric(self._manifest(tmp_path))
        assert metric["smoked_extras"] == ["arcticdb"]

    def test_smoke_ok_records_no_extras_when_the_environment_says_nothing(
        self, tmp_path, monkeypatch
    ) -> None:
        """An unset variable records an empty list, so a smoke outside the install proof cannot pass
        the flip.
        """
        monkeypatch.delenv("CRUCIBLE_SMOKED_EXTRAS", raising=False)
        store = LocalStore(tmp_path)
        publish_v4(store, sha=SHA)
        assert self._run(tmp_path) == 0
        metric = self._metric(self._manifest(tmp_path))
        assert metric["smoked_extras"] == []

    def test_no_read_path_is_declared_required_and_then_never_enforced(self) -> None:
        """A `required` column that is false on every row suggests a check that does not exist."""
        from crucible.track_c import SMOKE_READS

        for entry in SMOKE_READS:
            assert len(entry) == 2, (
                f"{entry} still carries a required flag. What gates the flip is the "
                "release verification, which raises; these rows are observations."
            )


class TestOpenStoreRejectsAnUnknownScheme:
    """An unknown scheme such as a relative `file://` must raise. As a plain path it would create a
    directory named `file:` and report success.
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
        """`crucible.deploy publish --store file://./store` must refuse before it writes."""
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
