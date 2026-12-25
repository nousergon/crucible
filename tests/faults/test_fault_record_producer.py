"""The producer of `faults/{trading_day}/{fault}.json` and its refusals.

`induced` needs a failed manifest and a bus row. `absorbed` needs an `ok` manifest with a
transient retry and forbids a bus row. `unreachable` needs a probe run per closed path. No kind
is reachable by dropping a requirement from another.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.faults import FaultRecordRefusedError, record_fault
from crucible.keys import fault_injection_key
from crucible.manifest import manifest_key
from crucible.release import release_json_key, wheel_key
from crucible.runner import SpotInterruptionError, run_job
from crucible.store import LocalStore, S3Store

FRIDAY = dt.date(2026, 8, 28)
BUS_KEY = "alerts/2026-08-28/failure.data.weekly.json"

#: A well-shaped ULID that names no run on any store.
NO_SUCH_RUN_ID = "0" * 26


def _seed_bus_row(
    store: LocalStore,
    *,
    alert_id: str,
    member_run_id: str | None = None,
    member_job: str = "data.weekly",
) -> None:
    members = [] if member_run_id is None else [{"job": member_job, "run_id": member_run_id}]
    store.put_bytes(BUS_KEY, json.dumps({"alert_id": alert_id, "members": members}).encode())


def _seed_manifest(store: LocalStore, *, job: str, trading_day: dt.date, ok: bool) -> str:
    """A manifest written by the real runner, so its `run_id` and shape are a producer's own."""

    def body(ctx) -> None:
        if not ok:
            raise RuntimeError("MissingSourceError: seeded failure for the producer test")

    if ok:
        run_job(job, body, store=store, trading_day=trading_day, transient_retry=False)
    else:
        with pytest.raises(RuntimeError):
            run_job(job, body, store=store, trading_day=trading_day, transient_retry=False)
    key = manifest_key(job, trading_day.isoformat())
    document = json.loads(store.get_bytes(key))
    return document["run_id"]


def _seed_absorbed_manifest(store: LocalStore, *, job: str, trading_day: dt.date) -> str:
    """An `ok` manifest with a `spot_interruption` retry, from the real runner absorbing the
    error.
    """
    attempts: list[int] = []

    def body(ctx) -> None:
        attempts.append(1)
        if len(attempts) == 1:
            raise SpotInterruptionError(
                "spot_interruption: received signal 15; the instance is being reclaimed"
            )

    run_job(job, body, store=store, trading_day=trading_day, transient_retry=True)
    key = manifest_key(job, trading_day.isoformat())
    document = json.loads(store.get_bytes(key))
    assert document["status"] == "ok"
    assert [row["reason"] for row in document["attempts"]] == ["initial", "spot_interruption"]
    return document["run_id"]


def _record(store, **kwargs):
    """Run `fault.record` through `run_job`, as the CLI does."""
    defaults = {
        "target_job": None,
        "trading_day": FRIDAY.isoformat(),
        "run_id": None,
        "bus_key": None,
    }
    defaults.update(kwargs)

    def job(ctx) -> None:
        record_fault(ctx, store, **defaults)

    return run_job("fault.record", job, store=store, trading_day=FRIDAY, transient_retry=False)


class TestRefusalsCommonToEveryOutcome:
    def test_refuses_an_unrecognized_fault_id(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id=run_id)
        with pytest.raises(FaultRecordRefusedError, match="not one of"):
            _record(
                store,
                fault_id="not_a_scripted_fault",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )
        assert not store.exists(fault_injection_key("not_a_scripted_fault", FRIDAY.isoformat()))

    def test_refuses_an_unrecognized_outcome(self, tmp_path) -> None:
        """The three kinds are a closed set."""
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        with pytest.raises(FaultRecordRefusedError, match="is not one of"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="mostly_fine",
                target_job="data.weekly",
                run_id=run_id,
            )

    def test_refuses_before_writing_anything(self, tmp_path) -> None:
        """Partial evidence left before a refusal could be mistaken for a filed record."""
        store = LocalStore(tmp_path)
        before = sorted(store.list_keys())
        with pytest.raises(FaultRecordRefusedError):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=NO_SUCH_RUN_ID,
                bus_key=BUS_KEY,
            )
        # Only the failed fault.record run's own manifest is new.
        after = sorted(store.list_keys())
        assert sorted(set(after) - set(before)) == [
            manifest_key("fault.record", FRIDAY.isoformat())
        ]


class TestInduced:
    """The shape that shipped: a FAILED manifest plus the page it produced."""

    def test_refuses_when_no_manifest_carries_the_named_run_id(self, tmp_path) -> None:
        """A record cannot excuse a run that is not in the store."""
        store = LocalStore(tmp_path)
        _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id=NO_SUCH_RUN_ID)
        with pytest.raises(FaultRecordRefusedError, match="no manifest under"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=NO_SUCH_RUN_ID,
                bus_key=BUS_KEY,
            )
        assert not store.exists(fault_injection_key("data_source_withheld", FRIDAY.isoformat()))

    def test_refuses_a_run_id_that_succeeded(self, tmp_path) -> None:
        """A successful run is not an induced fault; the refusal points the operator to
        `absorbed`.
        """
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=True)
        _seed_bus_row(store, alert_id=run_id)
        with pytest.raises(FaultRecordRefusedError, match="not 'failed'"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )
        assert not store.exists(fault_injection_key("data_source_withheld", FRIDAY.isoformat()))

    def test_refuses_a_missing_bus_key(self, tmp_path) -> None:
        """An induced fault that paged nobody proves only half of the exercise."""
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        with pytest.raises(FaultRecordRefusedError, match="requires --bus-key"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
            )
        assert not store.exists(fault_injection_key("data_source_withheld", FRIDAY.isoformat()))

    def test_refuses_a_bus_key_the_store_does_not_hold(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        with pytest.raises(FaultRecordRefusedError, match="store does not hold"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )
        assert not store.exists(fault_injection_key("data_source_withheld", FRIDAY.isoformat()))

    def test_refuses_a_bus_key_of_the_wrong_shape(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        with pytest.raises(FaultRecordRefusedError, match="not shaped like"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key="not/a/bus/key/at/all.json",
            )

    def test_accepts_a_bus_row_whose_alert_id_is_the_run_id(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id=run_id)
        _record(
            store,
            fault_id="data_source_withheld",
            outcome="induced",
            target_job="data.weekly",
            run_id=run_id,
            bus_key=BUS_KEY,
        )

    def test_accepts_a_bus_row_with_a_member_for_the_run(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id="incident-id", member_run_id=run_id)
        _record(
            store,
            fault_id="data_source_withheld",
            outcome="induced",
            target_job="data.weekly",
            run_id=run_id,
            bus_key=BUS_KEY,
        )

    @pytest.mark.parametrize("member_job", ["data.weekly", "unrelated.job"])
    def test_refuses_a_bus_row_for_a_different_run(self, tmp_path, member_job: str) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        other_run_id = "1" * 26
        _seed_bus_row(
            store,
            alert_id="incident-id",
            member_run_id=other_run_id,
            member_job=member_job,
        )
        with pytest.raises(FaultRecordRefusedError, match=f"{run_id!r}.*{other_run_id!r}"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )

    @pytest.mark.parametrize("body", [b"not json", b"[]", b'{"alert_id": 3, "members": {}}'])
    def test_refuses_an_unparseable_or_malformed_bus_row(self, tmp_path, body: bytes) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        store.put_bytes(BUS_KEY, body)
        with pytest.raises(FaultRecordRefusedError, match="readable|incorrectly shaped"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )

    def test_refuses_an_unreadable_bus_row(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id=run_id)
        original_get_bytes = store.get_bytes

        def refuse_bus_read(key: str) -> bytes:
            if key == BUS_KEY:
                raise PermissionError("seeded unreadable bus row")
            return original_get_bytes(key)

        monkeypatch.setattr(store, "get_bytes", refuse_bus_read)
        with pytest.raises(FaultRecordRefusedError, match="PermissionError"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )

    def test_refuses_without_a_target_job(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        with pytest.raises(FaultRecordRefusedError, match="both --target-job and --run-id"):
            _record(
                store,
                fault_id="data_source_withheld",
                outcome="induced",
                run_id=run_id,
                bus_key=BUS_KEY,
            )

    def test_writes_the_record_naming_the_excused_run_and_the_page(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id=run_id)
        ctx = _record(
            store,
            fault_id="data_source_withheld",
            outcome="induced",
            target_job="data.weekly",
            run_id=run_id,
            bus_key=BUS_KEY,
        )
        assert ctx.outputs  # this job's own manifest carries the write as lineage

        key = fault_injection_key("data_source_withheld", FRIDAY.isoformat())
        document = json.loads(store.get_bytes(key))
        assert document["fault_id"] == "data_source_withheld"
        assert document["outcome"] == "induced"
        assert document["trading_day"] == FRIDAY.isoformat()
        assert document["run_id"] == run_id
        assert document["manifest_key"] == manifest_key("data.weekly", FRIDAY.isoformat())
        assert document["bus_key"] == BUS_KEY
        assert document["attempt"] is None
        assert document["closed_paths"] is None
        assert document["schema_version"] == "fault_record.v1"

        this_run_manifest = json.loads(
            store.get_bytes(manifest_key("fault.record", FRIDAY.isoformat()))
        )
        assert this_run_manifest["status"] == "ok"
        assert [o["key"] for o in this_run_manifest["outputs"]] == [key]

    def test_re_inducing_overwrites_the_record_in_place(self, tmp_path) -> None:
        """The record describes the day's state, so filing the same fault again replaces it."""
        store = LocalStore(tmp_path)
        first_run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        _seed_bus_row(store, alert_id=first_run_id)
        _record(
            store,
            fault_id="data_source_withheld",
            outcome="induced",
            target_job="data.weekly",
            run_id=first_run_id,
            bus_key=BUS_KEY,
        )
        # Stand down, then re-induce: a fresh failed manifest, a fresh run_id.
        second_run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        assert second_run_id != first_run_id
        _seed_bus_row(store, alert_id=second_run_id)
        _record(
            store,
            fault_id="data_source_withheld",
            outcome="induced",
            target_job="data.weekly",
            run_id=second_run_id,
            bus_key=BUS_KEY,
        )
        key = fault_injection_key("data_source_withheld", FRIDAY.isoformat())
        assert json.loads(store.get_bytes(key))["run_id"] == second_run_id


class TestAbsorbed:
    """The fault fired and a transient retry handled it: `ok` manifest, a retry in `attempts[]`, no
    page.
    """

    def test_refuses_an_ok_manifest_with_no_retry(self, tmp_path) -> None:
        """Without a retry, any successful run of any job would count as an absorbed fault."""
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=True)
        with pytest.raises(FaultRecordRefusedError, match="not one retry in the declared"):
            _record(
                store,
                fault_id="spot_terminated_mid_job",
                outcome="absorbed",
                target_job="data.weekly",
                run_id=run_id,
            )
        assert not store.exists(fault_injection_key("spot_terminated_mid_job", FRIDAY.isoformat()))

    def test_refuses_a_failed_manifest(self, tmp_path) -> None:
        """A failed run was not absorbed; the refusal points to `induced`."""
        store = LocalStore(tmp_path)
        run_id = _seed_manifest(store, job="data.weekly", trading_day=FRIDAY, ok=False)
        with pytest.raises(FaultRecordRefusedError, match="not 'ok'"):
            _record(
                store,
                fault_id="spot_terminated_mid_job",
                outcome="absorbed",
                target_job="data.weekly",
                run_id=run_id,
            )

    def test_refuses_a_bus_key_even_when_the_store_holds_it(self, tmp_path) -> None:
        """A page means the retry failed, so even a real bus key is refused; checking only that the
        key exists would let a row from another incident through.
        """
        store = LocalStore(tmp_path)
        run_id = _seed_absorbed_manifest(store, job="data.weekly", trading_day=FRIDAY)
        store.put_bytes(BUS_KEY, b'{"condition": "failure"}')
        with pytest.raises(FaultRecordRefusedError, match="forbids --bus-key"):
            _record(
                store,
                fault_id="spot_terminated_mid_job",
                outcome="absorbed",
                target_job="data.weekly",
                run_id=run_id,
                bus_key=BUS_KEY,
            )
        assert not store.exists(fault_injection_key("spot_terminated_mid_job", FRIDAY.isoformat()))

    def test_writes_the_record_naming_the_retry_that_absorbed_the_fault(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_id = _seed_absorbed_manifest(store, job="data.weekly", trading_day=FRIDAY)
        _record(
            store,
            fault_id="spot_terminated_mid_job",
            outcome="absorbed",
            target_job="data.weekly",
            run_id=run_id,
        )
        key = fault_injection_key("spot_terminated_mid_job", FRIDAY.isoformat())
        document = json.loads(store.get_bytes(key))
        assert document["outcome"] == "absorbed"
        assert document["run_id"] == run_id
        assert document["manifest_key"] == manifest_key("data.weekly", FRIDAY.isoformat())
        assert document["bus_key"] is None
        assert document["attempt"] == {"n": 2, "reason": "spot_interruption"}
        assert document["closed_paths"] is None

    def test_a_spot_interruption_is_genuinely_in_the_declared_transient_class(
        self, tmp_path
    ) -> None:
        """If the runner did not retry a spot interruption, the `absorbed` kind would have no
        producer.
        """
        store = LocalStore(tmp_path)
        _seed_absorbed_manifest(store, job="data.weekly", trading_day=FRIDAY)
        document = json.loads(store.get_bytes(manifest_key("data.weekly", FRIDAY.isoformat())))
        assert document["status"] == "ok"
        assert document["attempts"][-1]["reason"] == "spot_interruption"


class _Paginator:
    def __init__(self, fake: _FakeS3) -> None:
        self.fake = fake

    def paginate(self, **kw) -> list:
        prefix = kw.get("Prefix") or ""
        keys = sorted(k for k in self.fake.objects if k.startswith(prefix))
        return [{"Contents": [{"Key": k} for k in keys]}]


class _FakeS3:
    """The boto3 S3 calls the `unreachable` probes make: listing, `head_object`,
    `get_object_retention`.

    Used under a real `S3Store`, because `LocalStore` has no Object Lock.
    """

    def __init__(self) -> None:
        self.objects: dict[str, dict] = {}
        self.retentions: dict[str, dict | str] = {}
        self.blobs: dict[str, bytes] = {}

    def publish(self, sha: str, *, locked: bool = True, retain_years: int = 10) -> None:
        published_at = dt.datetime(2026, 8, 1, 12, 0, tzinfo=dt.UTC)
        for key in (f"crucible/{release_json_key(sha)}", f"crucible/{wheel_key(sha)}"):
            self.objects[key] = {"LastModified": published_at}
            self.retentions[key] = (
                {
                    "Mode": "GOVERNANCE",
                    "RetainUntilDate": published_at + dt.timedelta(days=365 * retain_years),
                }
                if locked
                else "NoSuchObjectLockConfiguration"
            )

    def head_object(self, **kw) -> dict:
        from botocore.exceptions import ClientError

        key = kw["Key"]
        if key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "head_object")
        return self.objects[key]

    def get_object_retention(self, **kw) -> dict:
        from botocore.exceptions import ClientError

        outcome = self.retentions.get(kw["Key"])
        if isinstance(outcome, str):
            raise ClientError({"Error": {"Code": outcome}}, "get_object_retention")
        return {"Retention": outcome or {}}

    def put_object(self, **kw) -> dict:
        key = kw["Key"]
        self.blobs[key] = kw["Body"]
        self.objects.setdefault(key, {"LastModified": dt.datetime(2026, 8, 1, tzinfo=dt.UTC)})
        return {"ETag": '"fake"'}

    def get_object(self, **kw) -> dict:
        from botocore.exceptions import ClientError

        key = kw["Key"]
        if key not in self.blobs:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "get_object")

        class _Body:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

        return {"Body": _Body(self.blobs[key])}

    def get_paginator(self, name: str) -> _Paginator:
        assert name == "list_objects_v2"
        return _Paginator(self)


def _s3_store_with_a_published_release(**kw) -> tuple[S3Store, _FakeS3]:
    client = _FakeS3()
    client.publish("a" * 40, **kw)
    return S3Store("a-test-store", "crucible", client=client), client


class TestUnreachable:
    """This state has no run to name, so the evidence is one executed probe per closed path."""

    def test_refuses_a_fault_with_no_declared_probe(self, tmp_path) -> None:
        """Without a registered probe the record would be a typed claim with no evidence."""
        store = LocalStore(tmp_path)
        with pytest.raises(FaultRecordRefusedError, match="no machine-checkable evidence"):
            _record(store, fault_id="data_source_withheld", outcome="unreachable")

    def test_refuses_a_run_id(self, tmp_path) -> None:
        """A record that a state cannot be entered must not also excuse a manifest."""
        store = LocalStore(tmp_path)
        with pytest.raises(FaultRecordRefusedError, match="names no run"):
            _record(
                store,
                fault_id="stale_release_pointer",
                outcome="unreachable",
                target_job="data.weekly",
                run_id=NO_SUCH_RUN_ID,
            )

    def test_refuses_a_bus_key(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        with pytest.raises(FaultRecordRefusedError, match="nothing for a page to be about"):
            _record(
                store,
                fault_id="stale_release_pointer",
                outcome="unreachable",
                bus_key=BUS_KEY,
            )

    def test_refuses_against_a_local_store_because_the_probe_cannot_read_retention(
        self, tmp_path
    ) -> None:
        """`LocalStore` has no Object Lock, so this record cannot be filed from a laptop."""
        store = LocalStore(tmp_path)
        store.put_bytes(release_json_key("a" * 40), b"{}")
        with pytest.raises(FaultRecordRefusedError, match="could not be read"):
            _record(store, fault_id="stale_release_pointer", outcome="unreachable")

    def test_refuses_when_no_release_has_been_published(self) -> None:
        """With nothing published, "every object is locked" would be true but prove nothing."""
        store = S3Store("a-test-store", "crucible", client=_FakeS3())
        with pytest.raises(FaultRecordRefusedError, match="not one published release object"):
            _record(store, fault_id="stale_release_pointer", outcome="unreachable")

    def test_refuses_when_a_published_object_is_not_retained(self) -> None:
        """An unlocked release object can be deleted under a valid pointer, so the state is
        reachable.
        """
        store, _client = _s3_store_with_a_published_release(locked=False)
        with pytest.raises(FaultRecordRefusedError, match="are NOT retained to policy"):
            _record(store, fault_id="stale_release_pointer", outcome="unreachable")

    def test_writes_the_record_carrying_every_executed_probe(self) -> None:
        store, _client = _s3_store_with_a_published_release()
        _record(store, fault_id="stale_release_pointer", outcome="unreachable")
        key = fault_injection_key("stale_release_pointer", FRIDAY.isoformat())
        document = json.loads(store.get_bytes(key))
        assert document["outcome"] == "unreachable"
        assert document["run_id"] is None
        assert document["manifest_key"] is None
        assert document["bus_key"] is None
        assert document["attempt"] is None
        probes = {row["probe"] for row in document["closed_paths"]}
        assert probes == {
            "pin_refuses_an_unpublished_sha",
            "published_release_objects_are_retained",
        }
        for row in document["closed_paths"]:
            assert row["observed"] and row["expected"] and row["mechanism"]
            assert row["checked_at_utc"].endswith("Z")

    def test_the_pin_probe_observed_a_real_refusal_not_a_sentence(self) -> None:
        """The record cites the exception `release.pin` raised, not a description of it."""
        store, _client = _s3_store_with_a_published_release()
        _record(store, fault_id="stale_release_pointer", outcome="unreachable")
        document = json.loads(
            store.get_bytes(fault_injection_key("stale_release_pointer", FRIDAY.isoformat()))
        )
        row = next(
            r for r in document["closed_paths"] if r["probe"] == "pin_refuses_an_unpublished_sha"
        )
        assert row["observed"].startswith("StaleReleasePointerError:")
        assert "was never published" in row["observed"]

    def test_the_probe_cannot_move_the_pointer(self) -> None:
        """The probe calls the real `pin` on a read-only store, so a `pin` that stopped refusing
        still cannot move the production pointer.
        """
        store, client = _s3_store_with_a_published_release()
        _record(store, fault_id="stale_release_pointer", outcome="unreachable")
        assert not any("releases/current" in key for key in client.blobs)
