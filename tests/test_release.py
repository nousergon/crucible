"""One artifact, one pointer, one verified flip."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.release import (
    POINTER_KEY,
    RELEASE_PROVENANCE_SCHEMA_VERSION,
    RELEASE_SCHEMA_VERSION,
    TRADER_PIN_KEY,
    ReleaseImmutabilityError,
    ReleaseProvenance,
    ReleaseRecord,
    ReleaseRecordMismatchError,
    StaleReleasePointerError,
    assert_immutable_write,
    current_release,
    flip_on_smoke,
    parse_release_record,
    pin,
    provenance_key,
    publish_release,
    published_wheel_key,
    read_pointer,
    release_json_key,
    resolve_published_wheel,
    resolve_release,
    wheel_filename_for,
    wheel_key,
    wheel_key_for,
)
from crucible.store import ETAG_ABSENT, LocalStore, PointerConflictError, S3Store
from tests.support.releases import publish_v4

SHA_A = "a" * 40
SHA_B = "b" * 40


class _FakeS3Client:
    """Just enough of boto3's S3 client to show that the Object Lock is requested on the PUT itself.

    Separate from the shared `FakeS3`, which has no lock arguments. There is no
    `put_object_retention`, so a separate lock call would fail.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.retentions: dict[str, dict] = {}

    def put_object(self, **kw) -> dict:
        self.objects[kw["Key"]] = kw["Body"]
        # The lock goes on the PUT; see the class docstring.
        if "ObjectLockMode" in kw or "ObjectLockRetainUntilDate" in kw:
            self.retentions[kw["Key"]] = {
                "Mode": kw.get("ObjectLockMode"),
                "RetainUntilDate": kw.get("ObjectLockRetainUntilDate"),
            }
        return {"ETag": '"fake"'}

    def get_object(self, **kw) -> dict:
        class _Body:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

        return {"Body": _Body(self.objects[kw["Key"]])}

    def head_object(self, **kw) -> dict:
        if kw["Key"] not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "404"}}, "head_object")
        return {"ETag": '"fake"'}


def _published(store, sha=SHA_A):
    return publish_release(
        store,
        sha=sha,
        wheel=b"PK\x03\x04 wheel bytes",
        lockfile=b"# uv.lock",
        test_summary="42 passed",
        workflow_run_url="https://github.com/nousergon/crucible/actions/runs/1",
        now=dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC),
    )


def _trader_evidence(sha=SHA_A, status="ok"):
    from crucible.release import TraderSmokeEvidence

    return TraderSmokeEvidence(
        manifest_key=f"runs/trader.smoke/2026-08-28/{sha[:12]}/run.json",
        run_id="01JG0000000000000000000000",
        release_sha=sha,
        status=status,
        trading_day="2026-08-28",
        finished="2026-08-28T23:00:00Z",
    )


def _smoke_manifest(sha=SHA_A, status="ok"):
    return {
        "job": "smoke",
        "release_sha": sha,
        "status": status,
        "reason": "" if status == "ok" else "RuntimeError: boom",
    }


class TestLayout:
    def test_the_release_is_addressed_by_sha_not_by_version(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _published(store)
        assert store.exists(wheel_key(SHA_A))
        assert store.exists(release_json_key(SHA_A))

    def test_release_json_records_the_lockfile_hash(self, tmp_path) -> None:
        """Two wheels built from one commit against two resolved dependency
        trees are two different artifacts, and only this says which."""
        store = LocalStore(tmp_path)
        record = _published(store)
        assert record.lockfile_sha256
        payload = json.loads(store.get_bytes(release_json_key(SHA_A)))
        assert payload["lockfile_sha256"] == record.lockfile_sha256

    def test_publishing_does_not_touch_the_pointer(self, tmp_path) -> None:
        """Uploading is safe and repeatable; moving the pointer is the act
        with consequences, and the smoke gate sits between them."""
        store = LocalStore(tmp_path)
        _published(store)
        assert current_release(store) is None

    @pytest.mark.parametrize("bad", ["abc", SHA_A.upper(), "a" * 39, ""])
    def test_an_abbreviated_or_uppercase_sha_is_refused(self, tmp_path, bad: str) -> None:
        with pytest.raises(ValueError, match="40-character lowercase"):
            wheel_key(bad)

    def test_an_empty_wheel_is_refused(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="empty wheel"):
            publish_release(
                LocalStore(tmp_path),
                sha=SHA_A,
                wheel=b"",
                lockfile=b"x",
                test_summary="",
                workflow_run_url="",
            )


class TestPipInstallableWheelName:
    """pip refuses a wheel whose version is not PEP 440, and a bare git sha is not one."""

    def test_wheel_filename_is_a_pep440_legal_wheel_name(self) -> None:
        """Parsed with `packaging`, the library pip itself uses."""
        from packaging.utils import parse_wheel_filename

        name, version, build, tags = parse_wheel_filename(wheel_filename_for(SHA_A))
        assert name == "crucible"
        assert str(version).startswith("0.1.0")

    def test_wheel_filename_is_deterministic_from_the_sha(self) -> None:
        assert wheel_filename_for(SHA_A) == wheel_filename_for(SHA_A)
        assert wheel_filename_for(SHA_A) != wheel_filename_for(SHA_B)

    def test_wheel_filename_embeds_a_recoverable_sha_prefix(self) -> None:
        """An operator looking at the S3 console can see which commit a wheel came from."""
        assert SHA_A[:12] in wheel_filename_for(SHA_A)

    def test_wheel_key_uses_the_pep440_filename(self) -> None:
        assert wheel_key(SHA_A) == wheel_key_for(SHA_A, wheel_filename_for(SHA_A))

    def test_a_sha_rejected_by_wheel_key_is_also_rejected_by_wheel_filename_for(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="40-character lowercase"):
            wheel_filename_for("not-a-sha")

    def test_base_version_matches_pyproject(self) -> None:
        """`deploy.yml` builds the version from `pyproject.toml` and this module from
        `_BASE_VERSION`. If they differ, the next deploy's install proof fails.
        """
        import tomllib
        from pathlib import Path

        import crucible.release as release_module

        pyproject = tomllib.loads(
            (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        )
        assert release_module._BASE_VERSION == pyproject["project"]["version"]

    def test_the_release_lock_sweep_pattern_matches_the_new_wheel_name(self) -> None:
        """The lock sweep silently skips names it does not recognize, so an unmatched wheel would
        make it look healthier.
        """
        from crucible.release_lock_sweep import _RELEASE_OBJECT_RE

        assert _RELEASE_OBJECT_RE.match(wheel_key(SHA_A))
        # Older releases still use this name, and the sweep must keep covering them.
        assert _RELEASE_OBJECT_RE.match(f"releases/{SHA_A}/crucible-{SHA_A}-py3-none-any.whl")


class TestReleaseRecordVersioning:
    """The reader accepts the older release schemas from v2 on and refuses release.v1 by name."""

    def _v2_payload(self, sha: str = SHA_A) -> dict:
        return {
            "schema_version": "release.v2",
            "sha": sha,
            "lockfile_sha256": "0" * 64,
            "wheel_sha256": "1" * 64,
            "python_requires": ">=3.12,<3.13",
            "extra": {},
        }

    def test_v3_round_trips(self) -> None:
        """A record from before wheelhouses still reads back unchanged, because rollback needs
        it.
        """
        record = ReleaseRecord(
            schema_version="release.v3",
            sha=SHA_A,
            lockfile_sha256="0" * 64,
            wheel_sha256="1" * 64,
            wheel_filename=wheel_filename_for(SHA_A),
            python_requires=">=3.12,<3.13",
        )
        parsed = parse_release_record(json.loads(record.to_json()))
        assert parsed == record
        assert parsed.wheelhouse is None
        assert "wheelhouse" not in json.loads(record.to_json()), (
            "a v3 record must serialise to the bytes it was published as"
        )

    def test_v4_round_trips_with_its_wheelhouse(self) -> None:
        from tests.support.releases import synthetic_manifest

        record = ReleaseRecord(
            schema_version=RELEASE_SCHEMA_VERSION,
            sha=SHA_A,
            lockfile_sha256="0" * 64,
            wheel_sha256="1" * 64,
            wheel_filename=wheel_filename_for(SHA_A),
            wheelhouse=synthetic_manifest(),
        )
        assert RELEASE_SCHEMA_VERSION == "release.v4"
        assert parse_release_record(json.loads(record.to_json())) == record

    def test_a_v4_record_without_a_wheelhouse_is_refused(self) -> None:
        with pytest.raises(ValueError, match="wheelhouse"):
            ReleaseRecord(
                schema_version=RELEASE_SCHEMA_VERSION,
                sha=SHA_A,
                lockfile_sha256="0" * 64,
                wheel_sha256="1" * 64,
                wheel_filename=wheel_filename_for(SHA_A),
            )

    def test_v2_is_accepted_and_gets_the_legacy_wheel_filename_synthesized(self) -> None:
        """A v2 wheel was published only under `crucible-{sha}-py3-none-any.whl`, so that name is
        filled in.
        """
        record = parse_release_record(self._v2_payload())
        assert record.wheel_filename == f"crucible-{SHA_A}-py3-none-any.whl"
        # Read as v3, never v4, which would claim a wheelhouse no v2 release had.
        assert record.schema_version == "release.v3"
        assert record.wheelhouse is None

    def test_v1_is_refused_by_name(self) -> None:
        payload = self._v2_payload()
        payload["schema_version"] = "release.v1"
        with pytest.raises(ValueError, match="release.v1"):
            parse_release_record(payload)

    def test_an_unrecognized_schema_version_is_refused(self) -> None:
        payload = self._v2_payload()
        payload["schema_version"] = "release.v99"
        with pytest.raises(ValueError, match="not recognized"):
            parse_release_record(payload)


class TestObjectLock:
    """Object Lock protects a release from writers that bypass this module; `TestImmutability`
    covers this module's own check.
    """

    def test_publish_locks_the_wheel_and_release_json_in_governance_mode(self) -> None:
        client = _FakeS3Client()
        store = S3Store("bucket", "crucible", client=client)
        _published(store)
        for key in (wheel_key(SHA_A), release_json_key(SHA_A)):
            s3_key = f"crucible/{key}"
            assert s3_key in client.retentions, f"no Object Lock requested on the PUT for {key}"
            retention = client.retentions[s3_key]
            assert retention["Mode"] == "GOVERNANCE"
            assert retention["RetainUntilDate"] > dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC)

    def test_the_pointer_is_never_locked(self) -> None:
        """`releases/current` must be able to move, so it is never locked."""
        client = _FakeS3Client()
        store = S3Store("bucket", "crucible", client=client)
        _published(store)
        pin(store, SHA_A, target=None, expect=ETAG_ABSENT)
        assert f"crucible/{POINTER_KEY}" not in client.retentions
        # The pointer must stay unlocked, or it could not move.
        assert all(key != f"crucible/{POINTER_KEY}" for key in client.retentions)

    def test_object_lock_is_never_requested_off_s3(self, tmp_path) -> None:
        """`LocalStore` has no Object Lock, so the helper does nothing there."""
        store = LocalStore(tmp_path)
        _published(store)  # would raise on any attempt to reach a client


class TestPointer:
    def test_pinning_to_an_unpublished_sha_is_refused(self, tmp_path) -> None:
        """The message names the missing `release.json`. A guessed wheel path would send an operator
        after an object that never existed.
        """
        with pytest.raises(StaleReleasePointerError, match="was never published"):
            pin(LocalStore(tmp_path), SHA_A)

    def test_pin_then_read_round_trips(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _published(store)
        pin(store, SHA_A, target=None)
        assert current_release(store) == SHA_A

    def test_a_pointer_missing_sha_raises_named_at_the_boundary(self, tmp_path) -> None:
        """The refusal names the field and the document, not a bare `KeyError`."""
        store = LocalStore(tmp_path)
        store.put_bytes(
            POINTER_KEY,
            json.dumps(
                {"not_sha": SHA_A, "target": "current", "pinned_at": "2026-06-01T00:00:00Z"}
            ).encode(),
        )
        with pytest.raises(ValueError, match="does not conform to a release pointer"):
            read_pointer(store)

    def test_a_pointer_with_an_extra_key_raises_named_at_the_boundary(self, tmp_path) -> None:
        """`extra="forbid"`: a second key on this document is an edit nothing
        downstream was told to look for."""
        store = LocalStore(tmp_path)
        store.put_bytes(
            POINTER_KEY,
            json.dumps(
                {
                    "sha": SHA_A,
                    "target": "current",
                    "pinned_at": "2026-06-01T00:00:00Z",
                    "note": "oops",
                }
            ).encode(),
        )
        with pytest.raises(ValueError, match="does not conform to a release pointer"):
            read_pointer(store)

    def test_the_trader_pin_is_a_separate_pointer(self, tmp_path) -> None:
        """A trader that followed `current` would be promoted by every merge."""
        store = LocalStore(tmp_path)
        _published(store)
        _published(store, SHA_B)
        pin(store, SHA_A, target="trader", trader_smoke=_trader_evidence(SHA_A))
        pin(store, SHA_B, target=None)
        assert json.loads(store.get_bytes(TRADER_PIN_KEY))["sha"] == SHA_A
        assert json.loads(store.get_bytes(POINTER_KEY))["sha"] == SHA_B

    def test_an_unknown_pin_target_is_refused(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _published(store)
        with pytest.raises(ValueError, match="pin target"):
            pin(store, SHA_A, target="staging")

    def test_a_swap_against_a_stale_version_loses(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _published(store)
        _published(store, SHA_B)
        pin(store, SHA_A, target=None, expect=ETAG_ABSENT)
        with pytest.raises(PointerConflictError):
            pin(store, SHA_B, target=None, expect=ETAG_ABSENT)


class TestStalePointer:
    def test_an_unset_pointer_refuses_rather_than_choosing(self, tmp_path) -> None:
        with pytest.raises(StaleReleasePointerError, match="unset"):
            resolve_release(LocalStore(tmp_path))

    def test_a_pointer_to_a_deleted_release_is_a_named_failure(self, tmp_path) -> None:
        """A job that installed nothing and carried on would run whatever was already on the box."""
        store = LocalStore(tmp_path)
        _published(store)
        pin(store, SHA_A, target=None)
        (tmp_path / wheel_key(SHA_A)).unlink()
        with pytest.raises(StaleReleasePointerError, match="whose wheel is not at"):
            resolve_release(store)


class TestAPriorReleaseIsStillAddressable:
    """A release published under the legacy wheel name must still resolve and pin.

    The name comes from the release's own `release.json`. Deriving it from the sha would refuse a
    rollback to any older release.
    """

    def _publish_a_v2_release(self, store, tmp_path, sha: str = SHA_B) -> str:
        """Write a `release.v2` record and its wheel at the legacy key by hand, since
        `publish_release` only writes newer schemas.
        """
        legacy_name = f"crucible-{sha}-py3-none-any.whl"
        legacy_key = f"releases/{sha}/{legacy_name}"
        wheel = b"PK\x03\x04 legacy wheel bytes"
        store.put_bytes(legacy_key, wheel)
        store.put_bytes(
            release_json_key(sha),
            json.dumps(
                {
                    "schema_version": "release.v2",
                    "sha": sha,
                    "lockfile_sha256": "0" * 64,
                    "wheel_sha256": "1" * 64,
                    "python_requires": ">=3.12,<3.13",
                    "extra": {},
                }
            ).encode("utf-8"),
        )
        return legacy_key

    def test_pinning_to_a_pre_fix_release_is_accepted(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        legacy_key = self._publish_a_v2_release(store, tmp_path)
        # The bug: this key does not exist and never did for a v2 release.
        assert not store.exists(wheel_key(SHA_B))
        assert store.exists(legacy_key)
        pin(store, SHA_B, target=None)
        assert current_release(store) == SHA_B

    def test_resolving_a_pre_fix_release_is_accepted(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        self._publish_a_v2_release(store, tmp_path)
        pin(store, SHA_B, target=None)
        assert resolve_release(store) == SHA_B

    def test_a_sha_that_was_never_published_is_refused_by_that_name(self, tmp_path) -> None:
        """The honest message for the genuinely-absent case, and the one the
        derived-name version could never distinguish from a deleted wheel."""
        store = LocalStore(tmp_path)
        with pytest.raises(StaleReleasePointerError, match="was never published"):
            published_wheel_key(store, SHA_A)

    def test_a_published_release_whose_wheel_was_deleted_names_the_real_key(self, tmp_path) -> None:
        """The refusal quotes the legacy key the wheel had, so the operator looks in the right
        place.
        """
        store = LocalStore(tmp_path)
        legacy_key = self._publish_a_v2_release(store, tmp_path)
        (tmp_path / legacy_key).unlink()
        with pytest.raises(StaleReleasePointerError) as excinfo:
            pin(store, SHA_B, target=None)
        assert legacy_key in str(excinfo.value)
        assert wheel_key(SHA_B) not in str(excinfo.value)

    def test_a_current_release_still_resolves_through_its_own_record(self, tmp_path) -> None:
        """New releases use the same lookup, so there is only one rule."""
        store = LocalStore(tmp_path)
        record = _published(store)
        assert published_wheel_key(store, SHA_A) == wheel_key_for(SHA_A, record.wheel_filename)
        assert published_wheel_key(store, SHA_A) == wheel_key(SHA_A)
        assert record.wheel_key == wheel_key_for(SHA_A, record.wheel_filename)


class TestARecordUnderTheWrongPrefixIsRefusedByName:
    """A `release.json` copied under another sha's prefix must be refused by name, not reported as a
    missing wheel.
    """

    def _cross_wire(self, store) -> None:
        publish_release(
            store, sha=SHA_A, wheel=b"w-a", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        publish_release(
            store, sha=SHA_B, wheel=b"w-b", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        # SHA_A's prefix now carries SHA_B's record.
        store.put_bytes(release_json_key(SHA_A), store.get_bytes(release_json_key(SHA_B)))

    def test_the_resolver_names_both_shas(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        self._cross_wire(store)
        with pytest.raises(ReleaseRecordMismatchError, match=f"describes {SHA_B}, not {SHA_A}"):
            resolve_published_wheel(store, SHA_A)

    def test_pin_refuses_rather_than_naming_the_wrong_wheel(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        self._cross_wire(store)
        with pytest.raises(ReleaseRecordMismatchError, match="describes"):
            pin(store, SHA_A)
        assert current_release(store) is None

    def test_resolve_release_refuses_a_pointer_at_a_cross_wired_prefix(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_release(
            store, sha=SHA_A, wheel=b"w-a", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        pin(store, SHA_A, target=None)
        publish_release(
            store, sha=SHA_B, wheel=b"w-b", lockfile=b"l", test_summary="", workflow_run_url=""
        )
        store.put_bytes(release_json_key(SHA_A), store.get_bytes(release_json_key(SHA_B)))
        with pytest.raises(ReleaseRecordMismatchError, match="describes"):
            resolve_release(store)

    def test_the_mismatch_is_a_value_error_for_callers_that_already_catch_one(self) -> None:
        assert issubclass(ReleaseRecordMismatchError, ValueError)

    def test_the_resolver_hands_back_the_record_and_the_bytes_it_read(self, tmp_path) -> None:
        """The smoke records these bytes as lineage. A second read could record bytes it never
        parsed.
        """
        store = LocalStore(tmp_path)
        record = _published(store)
        published = resolve_published_wheel(store, SHA_A)
        assert published.record == record
        assert published.record_key == release_json_key(SHA_A)
        assert published.record_bytes == store.get_bytes(release_json_key(SHA_A))
        assert published.wheel_key == record.wheel_key


class TestSmokeGate:
    def test_an_ok_smoke_flips_the_pointer(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_v4(store, SHA_A)
        _, version = read_pointer(store)
        assert flip_on_smoke(store, sha=SHA_A, smoke_manifest=_smoke_manifest(), expect=version)
        assert current_release(store) == SHA_A

    def test_a_failed_smoke_leaves_the_pointer_exactly_where_it_was(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_v4(store, SHA_A)
        publish_v4(store, SHA_B)
        pin(store, SHA_A)
        _, version = read_pointer(store)
        flipped = flip_on_smoke(
            store, sha=SHA_B, smoke_manifest=_smoke_manifest(SHA_B, "failed"), expect=version
        )
        assert flipped is False
        assert current_release(store) == SHA_A

    def test_another_builds_smoke_cannot_promote_this_one(self, tmp_path) -> None:
        """The gate failing open: promoting on a smoke that verified a
        different artifact."""
        store = LocalStore(tmp_path)
        publish_v4(store, SHA_A)
        publish_v4(store, SHA_B)
        with pytest.raises(ValueError, match="not"):
            flip_on_smoke(
                store, sha=SHA_B, smoke_manifest=_smoke_manifest(SHA_A), expect=ETAG_ABSENT
            )

    def test_a_non_smoke_manifest_cannot_be_the_gate(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_v4(store, SHA_A)
        manifest = _smoke_manifest()
        manifest["job"] = "data.daily"
        with pytest.raises(ValueError, match="gate is the smoke run"):
            flip_on_smoke(store, sha=SHA_A, smoke_manifest=manifest, expect=ETAG_ABSENT)

    def test_a_deploy_that_raced_another_deploy_fails_rather_than_overwriting(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        publish_v4(store, SHA_A)
        publish_v4(store, SHA_B)
        _, version = read_pointer(store)  # both deploys read ETAG_ABSENT
        pin(store, SHA_B, expect=version)  # the other deploy wins
        with pytest.raises(PointerConflictError):
            flip_on_smoke(store, sha=SHA_A, smoke_manifest=_smoke_manifest(), expect=version)


class TestImmutability:
    """Rolling back to a sha is safe only if its wheel is still the one that was tested."""

    def test_republishing_a_sha_with_different_bytes_is_refused(self, tmp_path) -> None:
        """A re-run for the same sha rebuilds the wheel, and overwriting would change what is
        installed.
        """
        store = LocalStore(tmp_path)
        _published(store)
        original = store.get_bytes(wheel_key(SHA_A))
        with pytest.raises(ReleaseImmutabilityError, match="already exists with different bytes"):
            publish_release(
                store,
                sha=SHA_A,
                wheel=b"a REBUILT wheel",
                lockfile=b"# uv.lock",
                test_summary="42 passed",
                workflow_run_url="",
                now=dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC),
            )
        assert store.get_bytes(wheel_key(SHA_A)) == original

    def test_the_refusal_names_the_operation_that_is_correct_instead(self, tmp_path) -> None:
        """Promoting an existing build needs `release.pin`, and different bytes need a new commit.
        Retrying the deploy fixes neither, so the message says which.
        """
        store = LocalStore(tmp_path)
        _published(store)
        with pytest.raises(ReleaseImmutabilityError, match="release.pin"):
            publish_release(
                store,
                sha=SHA_A,
                wheel=b"different",
                lockfile=b"x",
                test_summary="",
                workflow_run_url="",
            )

    def test_nothing_is_written_when_the_wheel_is_refused(self, tmp_path) -> None:
        """A wheel from one build beside a release.json from another is worse
        than either, so both keys are checked before either is written."""
        store = LocalStore(tmp_path)
        _published(store)
        before = store.get_bytes(release_json_key(SHA_A))
        with pytest.raises(ReleaseImmutabilityError):
            publish_release(
                store,
                sha=SHA_A,
                wheel=b"different",
                lockfile=b"x",
                test_summary="",
                workflow_run_url="",
            )
        assert store.get_bytes(release_json_key(SHA_A)) == before

    def test_an_identical_republish_is_a_no_op_not_a_failure(self, tmp_path) -> None:
        """A retried deploy against the same artifact must stay idempotent, or
        it becomes indistinguishable from a corrupted one."""
        store = LocalStore(tmp_path)
        _published(store)
        _published(store)  # same bytes, same `now` — must not raise
        assert store.exists(wheel_key(SHA_A))

    def test_a_republish_with_different_provenance_is_still_a_no_op(self, tmp_path) -> None:
        """A re-run of the same commit changes only the time, run URL and test summary, and must not
        fail as an immutability error.
        """
        store = LocalStore(tmp_path)
        publish_release(
            store,
            sha=SHA_A,
            wheel=b"PK\x03\x04 wheel bytes",
            lockfile=b"# uv.lock",
            test_summary="42 passed",
            workflow_run_url="https://github.com/nousergon/crucible/actions/runs/33572214728",
            run_id="33572214728",
            run_attempt="1",
            now=dt.datetime(2026, 9, 1, 23, 4, 28, tzinfo=dt.UTC),
        )
        original_release_json = store.get_bytes(release_json_key(SHA_A))
        original_wheel = store.get_bytes(wheel_key(SHA_A))
        # Same commit and wheel, with a different run id, time and test line.
        publish_release(
            store,
            sha=SHA_A,
            wheel=b"PK\x03\x04 wheel bytes",
            lockfile=b"# uv.lock",
            test_summary="42 passed   [100%]",
            workflow_run_url="https://github.com/nousergon/crucible/actions/runs/33572299999",
            run_id="33572299999",
            run_attempt="1",
            now=dt.datetime(2026, 9, 1, 23, 6, 0, tzinfo=dt.UTC),
        )
        assert store.get_bytes(release_json_key(SHA_A)) == original_release_json
        assert store.get_bytes(wheel_key(SHA_A)) == original_wheel
        # Each attempt keeps its own provenance record.
        first = json.loads(store.get_bytes(provenance_key(SHA_A, "33572214728", "1")))
        second = json.loads(store.get_bytes(provenance_key(SHA_A, "33572299999", "1")))
        assert first["workflow_run_url"].endswith("33572214728")
        assert second["workflow_run_url"].endswith("33572299999")
        assert first["test_summary"] != second["test_summary"]

    def test_a_republish_with_genuinely_different_bytes_still_raises(self, tmp_path) -> None:
        """A new run id must not excuse a rebuilt wheel."""
        store = LocalStore(tmp_path)
        publish_release(
            store,
            sha=SHA_A,
            wheel=b"wheel one",
            lockfile=b"lock",
            test_summary="ok",
            workflow_run_url="https://…/runs/1",
            run_id="1",
        )
        with pytest.raises(ReleaseImmutabilityError):
            publish_release(
                store,
                sha=SHA_A,
                wheel=b"wheel TWO, genuinely different",
                lockfile=b"lock",
                test_summary="ok",
                workflow_run_url="https://…/runs/2",
                run_id="2",
            )

    def test_two_provenance_writes_naming_the_same_attempt_with_differing_bytes_raise(
        self, tmp_path
    ) -> None:
        """The provenance record is the only lasting trace of an attempt, so a different one for the
        same attempt must raise and not overwrite it.
        """
        store = LocalStore(tmp_path)
        publish_release(
            store,
            sha=SHA_A,
            wheel=b"PK\x03\x04 wheel bytes",
            lockfile=b"# uv.lock",
            test_summary="42 passed",
            workflow_run_url="https://github.com/nousergon/crucible/actions/runs/1",
            run_id="1",
            run_attempt="1",
            now=dt.datetime(2026, 9, 1, 23, 4, 28, tzinfo=dt.UTC),
        )
        original = store.get_bytes(provenance_key(SHA_A, "1", "1"))
        with pytest.raises(ReleaseImmutabilityError, match="already exists with different bytes"):
            publish_release(
                store,
                sha=SHA_A,
                wheel=b"PK\x03\x04 wheel bytes",
                lockfile=b"# uv.lock",
                # The same attempt with a different test_summary contradicts the first record.
                test_summary="a different test run entirely",
                workflow_run_url="https://github.com/nousergon/crucible/actions/runs/1",
                run_id="1",
                run_attempt="1",
                now=dt.datetime(2026, 9, 1, 23, 4, 28, tzinfo=dt.UTC),
            )
        assert store.get_bytes(provenance_key(SHA_A, "1", "1")) == original

    def test_the_comparison_is_on_the_bytes_not_on_a_recorded_digest(self, tmp_path) -> None:
        """A digest the writer supplies may not match the object, so it cannot be what is
        compared.
        """
        store = LocalStore(tmp_path)
        store.put_bytes("releases/x", b"one")
        assert assert_immutable_write(store, "releases/x", b"one") is False
        assert assert_immutable_write(store, "releases/absent", b"one") is True
        with pytest.raises(ReleaseImmutabilityError):
            assert_immutable_write(store, "releases/x", b"two")


class TestIdentityProvenanceSplit:
    """`release.json` holds only what the commit determines. Fields that change on every run live in
    a provenance record per attempt.
    """

    def test_release_json_carries_no_provenance_field(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _published(store)
        payload = json.loads(store.get_bytes(release_json_key(SHA_A)))
        # These live in the provenance record.
        for field_name in ("built_at", "workflow_run_url", "test_summary"):
            assert field_name not in payload, (
                f"{field_name!r} must not reappear in the immutable identity record "
                "— its presence is exactly what made two builds of the same commit "
                "byte-unequal."
            )
        # `publish_release` writes the schema without a wheelhouse; the production publisher writes
        # RELEASE_SCHEMA_VERSION.
        assert payload["schema_version"] == "release.v3"
        assert RELEASE_SCHEMA_VERSION == "release.v4"

    def test_provenance_carries_the_three_fields_that_moved(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        publish_release(
            store,
            sha=SHA_A,
            wheel=b"w",
            lockfile=b"l",
            test_summary="42 passed",
            workflow_run_url="https://…/runs/9",
            run_id="9",
        )
        payload = json.loads(store.get_bytes(provenance_key(SHA_A, "9", "1")))
        assert payload["built_at"]
        assert payload["workflow_run_url"] == "https://…/runs/9"
        assert payload["test_summary"] == "42 passed"
        assert payload["schema_version"] == RELEASE_PROVENANCE_SCHEMA_VERSION

    def test_a_provenance_key_requires_a_non_empty_run_id_and_attempt(self) -> None:
        with pytest.raises(ValueError, match="run_id"):
            provenance_key(SHA_A, "", "1")
        with pytest.raises(ValueError, match="run_attempt"):
            provenance_key(SHA_A, "9", "")

    def test_publish_validates_the_identity_record_against_its_own_schema(self, tmp_path) -> None:
        """A writer that could emit an invalid document would defeat the schema."""
        from crucible.release import _validate_release_artifact

        store = LocalStore(tmp_path)
        _published(store)
        payload = json.loads(store.get_bytes(release_json_key(SHA_A)))
        _validate_release_artifact("release.v3.json", payload)  # must not raise
        bad = dict(payload)
        bad["sha"] = "not-a-sha"
        with pytest.raises(ValueError, match="does not conform"):
            _validate_release_artifact("release.v3.json", bad)

    def test_publish_validates_the_provenance_record_against_its_own_schema(self, tmp_path) -> None:
        from crucible.release import _validate_release_artifact

        store = LocalStore(tmp_path)
        publish_release(
            store,
            sha=SHA_A,
            wheel=b"w",
            lockfile=b"l",
            test_summary="",
            workflow_run_url="",
            run_id="1",
        )
        payload = json.loads(store.get_bytes(provenance_key(SHA_A, "1", "1")))
        _validate_release_artifact("release_provenance.v1.json", payload)  # must not raise
        bad = dict(payload)
        del bad["run_id"]
        with pytest.raises(ValueError, match="does not conform"):
            _validate_release_artifact("release_provenance.v1.json", bad)


class TestValidationIsStructuralNotPerCaller:
    """Building either record validates it, whoever the caller is.

    The tests construct the dataclasses directly, so they fail if validation moves into one
    writer that another could skip.
    """

    def test_constructing_a_release_record_directly_validates(self) -> None:
        with pytest.raises(ValueError, match="does not conform"):
            ReleaseRecord(
                schema_version="release.v99",
                sha=SHA_A,
                lockfile_sha256="z" * 64,
                wheel_sha256="a" * 64,
                wheel_filename=wheel_filename_for(SHA_A),
                python_requires="",
            )

    def test_constructing_a_release_provenance_directly_validates(self) -> None:
        with pytest.raises(ValueError, match="does not conform"):
            ReleaseProvenance(
                schema_version="nonsense.v0",
                sha=SHA_A,
                run_id="1",
                run_attempt="1",
                built_at="not-a-timestamp",
                workflow_run_url="",
                test_summary="",
            )

    def test_a_conformant_construction_of_both_still_succeeds(self) -> None:
        """Validation must not refuse a correct document."""
        record = ReleaseRecord(
            schema_version="release.v3",
            sha=SHA_A,
            lockfile_sha256="0" * 64,
            wheel_sha256="1" * 64,
            wheel_filename=wheel_filename_for(SHA_A),
            python_requires=">=3.12,<3.13",
        )
        assert record.sha == SHA_A
        provenance = ReleaseProvenance(
            schema_version=RELEASE_PROVENANCE_SCHEMA_VERSION,
            sha=SHA_A,
            run_id="1",
            run_attempt="1",
            built_at="2026-08-28T21:00:00Z",
            workflow_run_url="https://…/runs/1",
            test_summary="42 passed",
        )
        assert provenance.sha == SHA_A
