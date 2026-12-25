"""The sweep that finds published release objects with no Object Lock retention, on a fake S3
client.
"""

from __future__ import annotations

import datetime as dt

import pytest
from botocore.exceptions import ClientError

from crucible.release import RELEASE_OBJECT_LOCK_RETENTION, release_json_key, wheel_key
from crucible.release_lock_sweep import (
    _PROMOTION_OBJECT_RE,
    _RELEASE_OBJECT_RE,
    ReleaseLockReading,
    release_lock_findings,
    release_lock_metric,
)
from crucible.store import LocalStore, S3Store

SHA_LOCKED = "a" * 40
SHA_UNLOCKED = "b" * 40
SHA_DENIED = "c" * 40
SHA_HEAD_ONLY_DENIED = "d" * 40
SHA_MALFORMED = "e" * 40
SHA_RACE = "f" * 40

_PUBLISHED_AT = dt.datetime(2026, 8, 1, 12, 0, tzinfo=dt.UTC)


class _FakeS3Client:
    """Answers `head_object` and `get_object_retention` as the two separate S3 calls they are.

    Real `HeadObject` returns 200 with the lock fields missing when the caller lacks
    `s3:GetObjectRetention`, so here only `get_object_retention` carries lock information. It
    fails as `AccessDenied`, `NoSuchObjectLockConfiguration` (unlocked) or `NoSuchKey` (deleted
    mid-sweep).
    """

    def __init__(self) -> None:
        # key -> None (absent entirely) | dict with "LastModified" (existence)
        self.objects: dict[str, dict | None] = {}
        # key -> "AccessDenied" | "NoSuchObjectLockConfiguration" | "NoSuchKey"
        #        | dict with "Mode"/"RetainUntilDate" | {} (malformed 200)
        self.retentions: dict[str, str | dict] = {}

    def put(self, key: str, *, locked: bool = True, retain_until=None, last_modified=None) -> None:
        self.objects[key] = {"LastModified": last_modified or _PUBLISHED_AT}
        if locked:
            self.retentions[key] = {
                "Mode": "GOVERNANCE",
                "RetainUntilDate": retain_until or (_PUBLISHED_AT + RELEASE_OBJECT_LOCK_RETENTION),
            }
        else:
            self.retentions[key] = "NoSuchObjectLockConfiguration"

    def deny_head(self, key: str) -> None:
        self.objects[key] = None

    def deny_retention(self, key: str, *, last_modified=None) -> None:
        self.objects[key] = {"LastModified": last_modified or _PUBLISHED_AT}
        self.retentions[key] = "AccessDenied"

    def malform_retention(self, key: str, *, last_modified=None) -> None:
        """A 200 with neither `Mode` nor `RetainUntilDate`; never seen on real S3, but not to be
        read as UNMET.
        """
        self.objects[key] = {"LastModified": last_modified or _PUBLISHED_AT}
        self.retentions[key] = {}

    def race(self, key: str, *, last_modified=None) -> None:
        """`head_object` sees the key, but it is gone when `get_object_retention` runs."""
        self.objects[key] = {"LastModified": last_modified or _PUBLISHED_AT}
        self.retentions[key] = "NoSuchKey"

    def throttle(self, key: str, *, last_modified=None) -> None:
        """A transient `get_object_retention` failure that is neither
        denial, absence, nor the key having vanished."""
        self.objects[key] = {"LastModified": last_modified or _PUBLISHED_AT}
        self.retentions[key] = "Throttling"

    def head_object(self, **kw) -> dict:
        key = kw["Key"]
        if key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "head_object")
        response = self.objects[key]
        if response is None:
            raise ClientError({"Error": {"Code": "AccessDenied"}}, "head_object")
        return response

    def get_object_retention(self, **kw) -> dict:
        key = kw["Key"]
        outcome = self.retentions.get(key)
        if isinstance(outcome, str):
            raise ClientError({"Error": {"Code": outcome}}, "get_object_retention")
        return {"Retention": outcome or {}}

    def get_paginator(self, name: str) -> _Paginator:
        assert name == "list_objects_v2"
        return _Paginator(self)


class _Paginator:
    """Enough of boto3's list_objects_v2 paginator for `S3Store.list_keys`.

    A key that will be denied or deleted still lists; only its own read fails.
    """

    def __init__(self, fake: _FakeS3Client) -> None:
        self.fake = fake

    def paginate(self, **kw) -> list:
        prefix = kw.get("Prefix") or ""
        keys = sorted(k for k in self.fake.objects if k.startswith(prefix))
        return [{"Contents": [{"Key": k} for k in keys]}]


def _store(client: _FakeS3Client) -> S3Store:
    return S3Store("bucket", "crucible", client=client)


class TestFindings:
    def test_a_locked_object_reads_met(self) -> None:
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_LOCKED)
        client.put(f"crucible/{key}", locked=True)

        findings = release_lock_findings(store)

        assert findings == [ReleaseLockReading(key, "MET", findings[0].detail)]
        assert "GOVERNANCE" in findings[0].detail

    def test_an_unlocked_object_reads_unmet(self) -> None:
        """`NoSuchObjectLockConfiguration` means the object really is unlocked."""
        client = _FakeS3Client()
        store = _store(client)
        key = wheel_key(SHA_UNLOCKED)
        client.put(f"crucible/{key}", locked=False)

        findings = release_lock_findings(store)

        assert len(findings) == 1
        assert findings[0].key == key
        assert findings[0].state == "UNMET"
        assert "no Object Lock retention" in findings[0].detail

    def test_head_object_omitting_lock_fields_on_200_is_never_read(self) -> None:
        """The reading comes from `get_object_retention` alone: a locked object reads MET though
        `head_object` shows no lock fields.
        """
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_LOCKED)
        client.put(f"crucible/{key}", locked=True)
        assert "ObjectLockMode" not in client.objects[f"crucible/{key}"]

        findings = release_lock_findings(store)

        assert findings[0].state == "MET"

    def test_get_object_retention_denied_is_unmeasurable_never_unmet(self) -> None:
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_DENIED)
        client.deny_retention(f"crucible/{key}")

        findings = release_lock_findings(store)

        assert len(findings) == 1
        assert findings[0].state == "UNMEASURABLE"
        assert "AccessDenied" in findings[0].detail

    def test_head_object_denied_is_unmeasurable_never_unmet(self) -> None:
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_HEAD_ONLY_DENIED)
        client.deny_head(f"crucible/{key}")

        findings = release_lock_findings(store)

        assert len(findings) == 1
        assert findings[0].state == "UNMEASURABLE"
        assert "head_object" in findings[0].detail

    def test_a_malformed_200_is_unmeasurable_never_unmet(self) -> None:
        """A response the sweep cannot interpret is not proof that retention is absent."""
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_MALFORMED)
        client.malform_retention(f"crucible/{key}")

        findings = release_lock_findings(store)

        assert findings[0].state == "UNMEASURABLE"
        assert "malformed" in findings[0].detail

    def test_a_release_deleted_between_head_and_retention_is_named_as_a_race(self) -> None:
        """Reported as an access failure, a deleted key would send the operator to check IAM."""
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_RACE)
        client.race(f"crucible/{key}")

        findings = release_lock_findings(store)

        assert findings[0].state == "UNMEASURABLE"
        assert "deleted" in findings[0].detail
        assert "AccessDenied" not in findings[0].detail

    def test_a_transient_failure_is_unmeasurable_and_named_never_a_false_deletion(self) -> None:
        """`Throttling` is neither denial nor deletion; the detail names the real code."""
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_RACE)
        client.throttle(f"crucible/{key}")

        findings = release_lock_findings(store)

        assert findings[0].state == "UNMEASURABLE"
        assert "Throttling" in findings[0].detail
        assert "deleted" not in findings[0].detail

    def test_locked_unlocked_and_denied_together_all_three_readings(self) -> None:
        client = _FakeS3Client()
        store = _store(client)
        locked_key = release_json_key(SHA_LOCKED)
        unlocked_key = wheel_key(SHA_UNLOCKED)
        denied_key = release_json_key(SHA_DENIED)
        client.put(f"crucible/{locked_key}", locked=True)
        client.put(f"crucible/{unlocked_key}", locked=False)
        client.deny_retention(f"crucible/{denied_key}")

        findings = {f.key: f.state for f in release_lock_findings(store)}

        assert findings == {
            locked_key: "MET",
            unlocked_key: "UNMET",
            denied_key: "UNMEASURABLE",
        }

    def test_retention_shorter_than_the_declared_policy_is_unmet(self) -> None:
        client = _FakeS3Client()
        store = _store(client)
        key = release_json_key(SHA_LOCKED)
        client.put(
            f"crucible/{key}",
            locked=True,
            retain_until=_PUBLISHED_AT + dt.timedelta(days=30),
        )

        findings = release_lock_findings(store)

        assert findings[0].state == "UNMET"
        assert "short of the declared" in findings[0].detail

    def test_the_pointer_is_never_checked(self) -> None:
        """`releases/current` is not a release object, so the sweep skips it."""
        client = _FakeS3Client()
        store = _store(client)
        client.put(f"crucible/{release_json_key(SHA_LOCKED)}", locked=True)
        client.put("crucible/releases/current", locked=False)

        findings = release_lock_findings(store)

        assert [f.key for f in findings] == [release_json_key(SHA_LOCKED)]

    def test_a_provenance_record_is_never_checked(self) -> None:
        client = _FakeS3Client()
        store = _store(client)
        provenance_key = f"releases/{SHA_LOCKED}/provenance/1-1.json"
        client.put(f"crucible/{provenance_key}", locked=False)  # would be UNMET if checked
        client.put(f"crucible/{release_json_key(SHA_LOCKED)}", locked=True)

        findings = release_lock_findings(store)

        assert [f.key for f in findings] == [release_json_key(SHA_LOCKED)]

    def test_a_wheel_below_the_sha_prefix_is_never_checked(self) -> None:
        """Release objects sit directly under the sha prefix; a pattern whose `.` matches `/`
        accepts deeper keys. The first segment must start with `crucible-`, or the case would not
        reach that pattern.
        """
        client = _FakeS3Client()
        store = _store(client)
        nested = f"releases/{SHA_LOCKED}/crucible-staging/inner/build.whl"
        client.put(f"crucible/{nested}", locked=False)  # would be UNMET if checked
        client.put(f"crucible/{release_json_key(SHA_LOCKED)}", locked=True)

        findings = release_lock_findings(store)

        assert [f.key for f in findings] == [release_json_key(SHA_LOCKED)]

    def test_a_wheel_directly_under_the_sha_prefix_is_still_checked(self) -> None:
        """Both the PEP 440 name and the legacy name match, so the pattern cannot pass by matching
        nothing.
        """
        for filename in (
            "crucible-0.1.0+gaaaaaaaaaaaa-py3-none-any.whl",
            f"crucible-{SHA_UNLOCKED}-py3-none-any.whl",
        ):
            client = _FakeS3Client()
            store = _store(client)
            key = f"releases/{SHA_UNLOCKED}/{filename}"
            client.put(f"crucible/{key}", locked=False)

            findings = release_lock_findings(store)

            assert [f.key for f in findings] == [key], filename

    def test_the_promotion_pipelines_locked_keys_are_checked(self) -> None:
        """The release writer locks its manifest and every Lambda zip, so an unlocked one is
        UNMET.
        """
        manifest = f"releases/manifests/{'1' * 64}.json"
        zip_key = f"releases/artifacts/lambda/crucible-v2-dispatch/{'2' * 64}.zip"
        client = _FakeS3Client()
        store = _store(client)
        client.put(f"crucible/{manifest}", locked=False)
        client.put(f"crucible/{zip_key}", locked=True)

        findings = {f.key: f.state for f in release_lock_findings(store)}

        assert findings == {manifest: "UNMET", zip_key: "MET"}

    def test_the_promotion_pipelines_unlocked_keys_are_never_checked(self) -> None:
        """Provenance, env pointers, history and promotion records are unlocked by design, and a key
        that only resembles a manifest or zip is not one.
        """
        digest = "3" * 64
        unlocked_by_design = [
            f"releases/manifests/provenance/{digest}/123-1.json",
            "releases/env/staging/current",
            f"releases/env/prod/history/00000001-20261115T230000Z-{digest}.json",
            f"releases/env/prod/promotions/20261115T230000Z-{digest}.json",
            "releases/manifests/not-a-digest.json",
            f"releases/manifests/{digest}.json.tmp",
            f"releases/artifacts/lambda/{digest}.zip",
            f"releases/artifacts/lambda/fn/nested/{digest}.zip",
            f"releases/artifacts/lambda/fn/{'4' * 63}.zip",
        ]
        client = _FakeS3Client()
        store = _store(client)
        for key in unlocked_by_design:
            client.put(f"crucible/{key}", locked=False)  # would be UNMET if checked
        client.put(f"crucible/{release_json_key(SHA_LOCKED)}", locked=True)

        findings = release_lock_findings(store)

        assert [f.key for f in findings] == [release_json_key(SHA_LOCKED)]

    def test_the_retention_repair_selector_does_not_widen(self) -> None:
        """The promotion keys widen only the read-only sweep, never what `release_retention` would
        rewrite.
        """
        assert not _RELEASE_OBJECT_RE.match(f"releases/manifests/{'1' * 64}.json")
        assert not _RELEASE_OBJECT_RE.match(f"releases/artifacts/lambda/fn/{'2' * 64}.zip")
        assert _PROMOTION_OBJECT_RE.match(f"releases/manifests/{'1' * 64}.json")
        assert not _PROMOTION_OBJECT_RE.match(release_json_key(SHA_LOCKED))

    def test_a_non_s3_backend_reads_unmeasurable_never_a_silent_zero_findings(
        self, tmp_path
    ) -> None:
        """`LocalStore` has no Object Lock; skipping its objects would read as "0 findings, all
        good".
        """
        store = LocalStore(tmp_path)
        key = release_json_key(SHA_LOCKED)
        store.put_bytes(key, b"{}")

        findings = release_lock_findings(store)

        assert len(findings) == 1
        assert findings[0].state == "UNMEASURABLE"
        assert "LocalStore" in findings[0].detail


class TestMetric:
    def test_all_met_is_ok(self) -> None:
        findings = [ReleaseLockReading("k", "MET", "locked")]
        metric = release_lock_metric(findings, now=_PUBLISHED_AT)
        assert metric["status"] == "OK"
        assert metric["value"] == 0.0

    def test_any_unmet_breaches_even_alongside_met_and_unmeasurable(self) -> None:
        findings = [
            ReleaseLockReading("locked", "MET", "locked"),
            ReleaseLockReading("unlocked", "UNMET", "no retention"),
            ReleaseLockReading(
                "denied",
                "UNMEASURABLE",
                "AccessDenied",
                cause="get_object_retention:AccessDenied",
            ),
        ]
        metric = release_lock_metric(findings, now=_PUBLISHED_AT)
        assert metric["status"] == "BREACH"
        assert metric["value"] == 1.0
        assert "unlocked" in metric["status_reason"]

    def test_unmeasurable_without_any_unmet_is_unmeasurable_not_ok(self) -> None:
        findings = [
            ReleaseLockReading("locked", "MET", "locked"),
            ReleaseLockReading(
                "denied",
                "UNMEASURABLE",
                "AccessDenied",
                cause="get_object_retention:AccessDenied",
            ),
        ]
        metric = release_lock_metric(findings, now=_PUBLISHED_AT)
        assert metric["status"] == "unmeasurable"

    def test_metric_shape_matches_the_run_manifest_metricrecord_contract(self) -> None:
        findings = [ReleaseLockReading("k", "MET", "locked")]
        metric = release_lock_metric(findings, now=_PUBLISHED_AT)
        for field in (
            "name",
            "module",
            "metric_type",
            "n_floor",
            "status",
            "status_reason",
            "source_path",
            "last_updated_utc",
        ):
            assert field in metric


# --- The unmeasurable summary names its cause ---
#
# Denied, deleted mid-sweep, transient and malformed each need a different fix.


class TestUnmeasurableSummaryNamesTheCause:
    def test_an_unmeasurable_reading_without_a_cause_is_refused(self) -> None:
        """Refused at construction, so a summary can never lack its cause."""
        with pytest.raises(ValueError, match="cause"):
            ReleaseLockReading("k", "UNMEASURABLE", "something went wrong")

    def test_met_and_unmet_need_no_cause(self) -> None:
        """Nothing is unexplained about them, so requiring a token there
        would be ceremony."""
        assert ReleaseLockReading("k", "MET", "locked").cause == ""
        assert ReleaseLockReading("k", "UNMET", "no retention").cause == ""

    def test_the_reason_counts_by_cause_commonest_first(self) -> None:
        findings = [
            ReleaseLockReading(
                f"denied-{i}",
                "UNMEASURABLE",
                "denied",
                cause="get_object_retention:AccessDenied",
            )
            for i in range(3)
        ] + [
            ReleaseLockReading(
                "gone",
                "UNMEASURABLE",
                "deleted",
                cause="get_object_retention:NoSuchKey (deleted mid-sweep)",
            ),
        ]
        reason = release_lock_metric(findings, now=_PUBLISHED_AT)["status_reason"]
        assert "3 x get_object_retention:AccessDenied" in reason
        assert "1 x get_object_retention:NoSuchKey (deleted mid-sweep)" in reason
        # Commonest first: the majority cause is the one to act on.
        assert reason.index("3 x ") < reason.index("1 x ")

    def test_the_real_incident_reads_as_one_grant_to_add(self) -> None:
        """120 keys, all AccessDenied: the summary names the call and code, hence the missing IAM
        action.
        """
        findings = [
            ReleaseLockReading(
                f"releases/{i:040x}/release.json",
                "UNMEASURABLE",
                "denied",
                cause="get_object_retention:AccessDenied",
            )
            for i in range(120)
        ]
        metric = release_lock_metric(findings, now=_PUBLISHED_AT)
        assert metric["status"] == "unmeasurable"
        assert "120 x get_object_retention:AccessDenied" in metric["status_reason"]

    def test_the_reason_truncates_the_key_list_and_says_that_it_did(self) -> None:
        """A silent cut would make 120 affected keys look like five."""
        findings = [
            ReleaseLockReading(
                f"k{i}",
                "UNMEASURABLE",
                "denied",
                cause="get_object_retention:AccessDenied",
            )
            for i in range(120)
        ]
        reason = release_lock_metric(findings, now=_PUBLISHED_AT)["status_reason"]
        assert "and 115 more" in reason
        assert len(reason) < 500
        # Every key still has its own reading, which `track_c.sweep_handler` writes out.
        assert "k0" in reason

    def test_a_short_list_is_not_truncated(self) -> None:
        findings = [
            ReleaseLockReading(
                f"k{i}",
                "UNMEASURABLE",
                "denied",
                cause="get_object_retention:AccessDenied",
            )
            for i in range(2)
        ]
        reason = release_lock_metric(findings, now=_PUBLISHED_AT)["status_reason"]
        assert "more" not in reason
        assert "k0" in reason
        assert "k1" in reason

    def test_the_breach_reason_is_capped_too(self) -> None:
        """A BREACH over every object has the same 12 KB problem, and BREACH
        is the case somebody actually reads."""
        findings = [ReleaseLockReading(f"k{i}", "UNMET", "no retention") for i in range(120)]
        metric = release_lock_metric(findings, now=_PUBLISHED_AT)
        assert metric["status"] == "BREACH"
        assert "and 115 more" in metric["status_reason"]
