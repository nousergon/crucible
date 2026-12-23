"""The autonomy count reads the CloudTrail ARCHIVE, never `lookup-events`.

Normative source: plan §2 row 1 and §11 risk 8. The correct implementation and
the wrong one produce the same SHAPE of output — a small integer — and only
the wrong one is easy, so the first test here is about the API that is not
called.
"""

from __future__ import annotations

import ast
import datetime as dt
import gzip
import inspect
import json
import threading
import time

import pytest

from crucible import autonomy
from crucible.autonomy import (
    ArchiveMissingError,
    count_operator_actions,
)

START = dt.date(2026, 8, 3)
END = dt.date(2026, 8, 4)

#: Synthetic names: `tests/test_no_infra_literals.py` forbids the real ones
#: anywhere in this public tree, fixtures included.
MACHINES = frozenset({"test-runtime", "test-dispatcher"})


class _FakeS3:
    """An S3 client over an in-memory `{key: records}` archive."""

    def __init__(self, objects: dict[str, list[dict]]) -> None:
        self._objects = objects

    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        objects = self._objects

        class _Paginator:
            def paginate(  # noqa: N803 - boto3's shape
                self, *, Bucket: str, Prefix: str, Delimiter: str | None = None
            ):
                keys = [k for k in sorted(objects) if k.startswith(Prefix)]
                if Delimiter is None:
                    yield {"Contents": [{"Key": k} for k in keys]}
                    return
                # S3's own semantics: a key with the delimiter after the
                # prefix is rolled up into CommonPrefixes and does NOT appear
                # in Contents. Modelled rather than approximated — the region
                # discovery this fixture now exercises reads only the rolled-up
                # half, so a fake that returned everything in Contents would
                # pass a reader that asked for the wrong thing.
                common: dict[str, None] = {}
                contents: list[dict[str, str]] = []
                for key in keys:
                    rest = key[len(Prefix) :]
                    head, sep, _ = rest.partition(Delimiter)
                    if sep:
                        common[f"{Prefix}{head}{Delimiter}"] = None
                    else:
                        contents.append({"Key": key})
                yield {
                    "Contents": contents,
                    "CommonPrefixes": [{"Prefix": p} for p in common],
                }

        return _Paginator()

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803 - boto3's shape
        payload = gzip.compress(json.dumps({"Records": self._objects[Key]}).encode("utf-8"))

        class _Body:
            def read(self) -> bytes:
                return payload

        return {"Body": _Body()}


class _ConcurrencyTrackingS3(_FakeS3):
    """A fake that records how many `get_object` calls overlapped.

    The property under test is not speed — a timing assertion would be a test
    of the machine — but whether more than one round-trip is ever in flight.
    Each call holds briefly so overlap is observable without making the suite
    slow.
    """

    def __init__(self, objects: dict[str, list[dict]]) -> None:
        super().__init__(objects)
        self._lock = threading.Lock()
        self._in_flight = 0
        self.peak_in_flight = 0

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803 - boto3's shape
        with self._lock:
            self._in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self._in_flight)
        try:
            time.sleep(0.02)
            return super().get_object(Bucket=Bucket, Key=Key)
        finally:
            with self._lock:
                self._in_flight -= 1


def _record(**over) -> dict:
    document = {
        "eventTime": "2026-08-03T18:00:00Z",
        "eventName": "UpdateFunctionCode",
        "eventSource": "lambda.amazonaws.com",
        "readOnly": False,
        "requestID": "req-1",
        # "crucible-v2" is the marker `count_operator_actions` matches on by
        # default; the suffix here
        # is a synthetic fixture function, never a real Lambda name.
        "requestParameters": {"functionName": "crucible-v2-fixture-function"},
        "userIdentity": {
            "type": "AssumedRole",
            "arn": "arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_admin/a-human",
            "sessionContext": {"sessionIssuer": {"userName": "AWSReservedSSO_admin"}},
        },
    }
    document.update(over)
    return document


#: The prefix `fleet-cloudtrail.yaml` exports — it stops ABOVE the region.
ARCHIVE_PREFIX = "AWSLogs/123456789012/CloudTrail"


#: Every calendar day the default fixture archive delivers an object for.
WINDOW = (START, END)


def _archive(
    records_by_day: dict[dt.date, list[dict]],
    *,
    regions: tuple[str, ...] = ("us-east-1",),
    cover: tuple[dt.date, ...] = WINDOW,
) -> _FakeS3:
    """A fixture archive that DELIVERS on every day in ``cover``.

    A real trail always delivers — even a silent account gets periodic
    objects — so a day with no interesting records still has an object with an
    empty `Records` list. Modelling that is not decoration: the reader raises
    on any day the archive delivered nothing for, and a fixture that skipped
    quiet days would make every ordinary assertion below exercise the
    uncovered-day path instead of the thing it names.

    ``cover=()`` is the archive that does not exist.
    """
    objects: dict[str, list[dict]] = {}
    for region in regions:
        for day in cover:
            objects[f"{ARCHIVE_PREFIX}/{region}/{day:%Y/%m/%d}/part.json.gz"] = []
        for day, records in records_by_day.items():
            objects[f"{ARCHIVE_PREFIX}/{region}/{day:%Y/%m/%d}/part.json.gz"] = records
    return _FakeS3(objects)


def _count(client, **over):
    kwargs = {
        "bucket": "trail",
        # The region-scoped spelling, deliberately: every existing assertion
        # below keeps reading through a prefix that already names a region, so
        # region DISCOVERY cannot quietly become the only shape that works.
        "prefix": f"{ARCHIVE_PREFIX}/us-east-1",
        "start": START,
        "end": END,
        "machines": MACHINES,
    }
    kwargs.update(over)
    return count_operator_actions(client, **kwargs)


class TestTheForbiddenApi:
    def test_the_module_never_reaches_for_lookup_events(self) -> None:
        """§11 risk 8: `lookup-events` truncates its username lookup to about
        two days and returns a plausible short answer rather than erroring, so
        a multi-week gate built on it reports zero because it looked at two
        days. The module is asserted to contain no path to it at all."""
        tree = ast.parse(inspect.getsource(autonomy))
        # The AST, not a grep over the text: the module's own docstring names
        # `lookup-events` in order to explain why it is not used, and a text
        # scan that had to exempt the explanation would be a scan nobody could
        # keep honest. Attribute access and call names are what matter.
        called = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} | {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
        assert not {name for name in called if "lookup" in name.lower()}
        clients = [
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "client"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ]
        assert "cloudtrail" not in clients

    def test_the_reader_takes_an_s3_client_and_nothing_else(self) -> None:
        signature = inspect.signature(count_operator_actions)
        assert list(signature.parameters)[0] == "client"
        assert "cloudtrail" not in str(signature).lower()


class TestUnmeasurableIsNeverZero:
    def test_no_configured_bucket_raises(self) -> None:
        with pytest.raises(ArchiveMissingError, match="no CloudTrail archive"):
            _count(_archive({}), bucket="")

    def test_an_empty_window_raises_rather_than_reporting_zero(self) -> None:
        """A trail that was never created and a perfectly autonomous month
        produce the same artifact set — no objects — and the two must not be
        the same answer (principle 7)."""
        with pytest.raises(ArchiveMissingError, match="UNMEASURABLE, not zero"):
            _count(_archive({}, cover=()))

    def test_a_day_the_trail_did_not_cover_raises_and_names_it(self) -> None:
        """`alpha-engine-config-I9928`, round 2. Coverage was asserted ONCE
        over the whole window, so a window the trail existed for only part of
        produced a count read from the covered fraction and presented as the
        whole — the §11 risk 8 failure with a different cause.

        MEASURED: the fleet trail was created 2026-09-01, and a phase-2 window
        of 2026-08-26..2026-09-02 had six of its eight days uncovered."""
        with pytest.raises(ArchiveMissingError) as caught:
            _count(_archive({START: [_record()]}, cover=(START,)))
        message = str(caught.value)
        assert END.isoformat() in message, "the uncovered day must be NAMED, not counted"
        assert "1 of the 2 calendar days" in message
        assert "UNMEASURABLE, not zero" in message

    def test_a_partially_covered_window_never_returns_a_count(self) -> None:
        """The dangerous shape is not the exception — it is the plausible
        integer. A partial window must never come back as a number, whatever
        that number is."""
        for supplied in ([_record()], []):
            with pytest.raises(ArchiveMissingError):
                _count(_archive({START: supplied}, cover=(START,)))


class TestCounting:
    def test_a_human_mutating_call_on_a_v2_resource_counts(self) -> None:
        result = _count(_archive({START: [_record()]}))
        assert result.count == 1
        assert result.actions[0].principal == "AWSReservedSSO_admin"
        assert result.actions[0].event_name == "UpdateFunctionCode"
        # Two: one object per covered day, and the window is two days. A trail
        # delivers on the quiet days too.
        assert result.objects_read == 2

    def test_a_declared_machine_principal_does_not_count(self) -> None:
        machine = _record(
            userIdentity={
                "type": "AssumedRole",
                "arn": "arn:aws:sts::123456789012:assumed-role/test-runtime/i-1",
                "sessionContext": {"sessionIssuer": {"userName": "test-runtime"}},
            }
        )
        assert _count(_archive({START: [machine]})).count == 0

    def test_an_unknown_principal_counts_as_human(self) -> None:
        """The fall-through is the whole control. A classifier defaulting to
        'probably automation' would make the gate read clean on the day a new
        role appears — exactly when it should not."""
        stranger = _record(
            userIdentity={
                "type": "AssumedRole",
                "arn": "arn:aws:sts::123456789012:assumed-role/some-new-role/x",
                "sessionContext": {"sessionIssuer": {"userName": "some-new-role"}},
            }
        )
        assert _count(_archive({START: [stranger]})).count == 1

    def test_a_read_only_call_does_not_count(self) -> None:
        assert _count(_archive({START: [_record(readOnly=True)]})).count == 0

    def test_a_record_with_no_readonly_field_counts(self) -> None:
        """CloudTrail omits the field for some services. Defaulting the
        unknown to read-only would drop precisely the events nobody has
        classified yet."""
        naked = _record()
        del naked["readOnly"]
        assert _count(_archive({START: [naked]})).count == 1

    def test_a_call_that_names_no_v2_resource_does_not_count(self) -> None:
        assert (
            _count(_archive({START: [_record(requestParameters={"functionName": "eod"})]})).count
            == 0
        )

    def test_the_marker_is_matched_anywhere_in_the_record(self) -> None:
        """CloudTrail populates `resources[]` for some services and not
        others, so an ARN-only filter silently misses the ones it does not
        populate. Over-counting is the safe direction for a gate asserting a
        count of ZERO."""
        buried = _record(
            requestParameters={},
            resources=[{"ARN": "arn:aws:s3:::x/crucible-v2/releases/current"}],
        )
        assert _count(_archive({START: [buried]})).count == 1

    def test_every_calendar_day_of_the_window_is_read(self) -> None:
        """Calendar days, not trading days — CloudTrail delivers on wall-clock
        time, and a gate skipping weekends would skip exactly the hours when a
        Saturday run is repaired by hand."""
        result = _count(
            _archive({START: [_record()], END: [_record(eventTime="2026-08-04T01:00:00Z")]})
        )
        assert result.objects_read == 2
        assert result.count == 2

    def test_the_actions_are_ordered_by_time(self) -> None:
        late = _record(eventTime="2026-08-03T23:00:00Z", requestID="req-late")
        early = _record(eventTime="2026-08-03T01:00:00Z", requestID="req-early")
        result = _count(_archive({START: [late, early]}))
        assert [a.request_id for a in result.actions] == ["req-early", "req-late"]

    def test_the_reading_serializes_with_its_window_and_evidence(self) -> None:
        document = _count(_archive({START: [_record()]})).to_dict()
        assert document["start"] == START.isoformat()
        assert document["end"] == END.isoformat()
        assert document["objects_read"] == 2
        assert document["count"] == 1
        assert document["actions"][0]["event_name"] == "UpdateFunctionCode"


class TestTheRegionPartitionIsDiscovered:
    """`alpha-engine-config-I9928`: the archive URI stops above `{region}/`.

    `fleet-cloudtrail.yaml` exports one URI —
    `s3://<bucket>/AWSLogs/<account>/CloudTrail` — and `crucible-v2.yaml`
    already exports THAT value into every job's shell as
    `CRUCIBLE_CLOUDTRAIL_ARCHIVE`. Read as a date prefix it names
    `.../CloudTrail/2026/09/03/`, which holds nothing, so the gate raised
    `ArchiveMissingError` on a trail that was delivering — UNMEASURABLE for a
    reason that was configuration, not evidence.
    """

    def test_the_exported_region_agnostic_prefix_reads_the_archive(self) -> None:
        result = _count(_archive({START: [_record()]}), prefix=ARCHIVE_PREFIX)
        assert result.objects_read == 2
        assert result.count == 1

    def test_every_delivered_region_is_counted(self) -> None:
        """A multi-region trail delivers one directory per region. Counting
        only one of them narrows a ZERO-assertion gate by configuration, in
        the direction that reads clean."""
        result = _count(
            _archive({START: [_record()]}, regions=("us-east-1", "us-west-2")),
            prefix=ARCHIVE_PREFIX,
        )
        # Two regions x two covered days.
        assert result.objects_read == 4
        assert result.count == 2

    def test_a_prefix_that_already_names_a_region_is_honoured(self) -> None:
        """Its immediate children are years, not regions. Descending a level
        there would build `.../us-east-1/2026/2026/08/03/` and read nothing."""
        partitions = autonomy.date_partitions(
            _archive({START: [_record()]}),
            bucket="trail",
            prefix=f"{ARCHIVE_PREFIX}/us-east-1",
        )
        assert partitions == (f"{ARCHIVE_PREFIX}/us-east-1",)

    def test_an_empty_archive_still_raises_rather_than_reporting_zero(self) -> None:
        """Region discovery must not become a second place "there is no trail"
        is decided — the coverage branch owns that judgement."""
        with pytest.raises(ArchiveMissingError, match="UNMEASURABLE, not zero"):
            _count(_archive({}, cover=()), prefix=ARCHIVE_PREFIX)


class TestTheReadIsStreamedNotAccumulated:
    """`alpha-engine-config-I9928`, round 2.

    MEASURED 2026-09-03 against the production archive: one calendar day is
    ~1,123 objects / ~36 MB / ~181k records, and ~150 s read sequentially. A
    phase-2 fortnight is therefore ~9,000 objects and ~1.4M records — about 20
    minutes and 6-7 GB resident if every record is held to be filtered at the
    end. The board job's timeout is ten minutes, so the gate would have died
    of its own reading rather than reported one.

    Both halves are asserted here because both are invisible in the output: a
    slow, memory-hungry reader and a fast, lean one return the identical
    `OperatorActionCount`, and only the first one is what you get by writing
    the obvious loop.
    """

    def test_only_the_candidate_records_are_ever_held(self) -> None:
        """The peak is the size of the ANSWER, not of the archive."""
        noise = [
            _record(readOnly=True, requestID=f"read-{i}", eventName="GetFunction")
            for i in range(200)
        ]
        offender = _record(requestID="the-one")
        read = autonomy.iter_archive_records(
            _archive({START: [*noise, offender]}),
            bucket="trail",
            prefix=ARCHIVE_PREFIX,
            start=START,
            end=END,
            keep=lambda r: r.get("readOnly") is not True,
        )
        assert len(read.records) == 1, "read-only records must not be accumulated"
        assert read.records[0]["requestID"] == "the-one"
        # …and the count of what was LOOKED AT survives the filtering, because
        # "0 over 3 records" and "0 over 181k records" are different readings.
        assert read.records_scanned == 201

    def test_the_scanned_count_is_reported_even_when_nothing_is_kept(self) -> None:
        read = autonomy.iter_archive_records(
            _archive({START: [_record(readOnly=True) for _ in range(5)]}),
            bucket="trail",
            prefix=ARCHIVE_PREFIX,
            start=START,
            end=END,
            keep=lambda r: r.get("readOnly") is not True,
        )
        assert read.records == []
        assert read.records_scanned == 5

    def test_a_days_objects_are_fetched_concurrently(self) -> None:
        """Sequential is the shape that times out. Asserted by observing that
        more than one `get_object` is in flight at once — the property that
        makes ~9,000 round-trips fit in a job timeout — rather than by timing,
        which would be a flaky test of the machine it runs on."""
        keys = {
            f"{ARCHIVE_PREFIX}/us-east-1/{START:%Y/%m/%d}/part-{i}.json.gz": [_record()]
            for i in range(16)
        }
        keys[f"{ARCHIVE_PREFIX}/us-east-1/{END:%Y/%m/%d}/part.json.gz"] = []
        client = _ConcurrencyTrackingS3(keys)
        autonomy.iter_archive_records(
            client,
            bucket="trail",
            prefix=ARCHIVE_PREFIX,
            start=START,
            end=END,
        )
        assert client.peak_in_flight > 1, (
            "objects within a day must be fetched concurrently; sequentially a "
            "phase-2 window takes ~20 minutes and the board job is killed at its timeout"
        )

    def test_every_record_still_reaches_the_caller_when_nothing_is_filtered(self) -> None:
        """`keep=None` is the unfiltered read the public signature promises.
        Concurrency must not lose an object on the way."""
        keys = {
            f"{ARCHIVE_PREFIX}/us-east-1/{START:%Y/%m/%d}/part-{i}.json.gz": [
                _record(requestID=f"req-{i}")
            ]
            for i in range(16)
        }
        keys[f"{ARCHIVE_PREFIX}/us-east-1/{END:%Y/%m/%d}/part.json.gz"] = []
        read = autonomy.iter_archive_records(
            _FakeS3(keys),
            bucket="trail",
            prefix=ARCHIVE_PREFIX,
            start=START,
            end=END,
        )
        assert read.records_scanned == 16
        assert {r["requestID"] for r in read.records} == {f"req-{i}" for i in range(16)}


class TestReservedActions:
    """`alpha-engine-config-I10416` §11 row 9: config-declared exceptions.

    Not hardcoded here or anywhere in this module — `reserved` is whatever
    set the caller hands in (`crucible.config.Settings.autonomy_reserved_
    events`, resolved from `CRUCIBLE_AUTONOMY_RESERVED_EVENTS`), and the
    default is empty, so a caller passing nothing gets the prior behaviour
    exactly (every other test in this file passes none and is unaffected).
    """

    def test_a_reserved_event_name_is_excluded_even_though_it_is_human_and_mutating(
        self,
    ) -> None:
        archive = _archive({START: [_record(eventName="AssumeRoleWithSAML")]})
        result = _count(archive, reserved=frozenset({"AssumeRoleWithSAML"}))
        assert result.count == 0

    def test_an_unreserved_event_still_counts(self) -> None:
        archive = _archive({START: [_record(eventName="UpdateFunctionCode")]})
        result = _count(archive, reserved=frozenset({"AssumeRoleWithSAML"}))
        assert result.count == 1

    def test_the_default_reserved_set_is_empty_so_nothing_is_excluded_by_default(
        self,
    ) -> None:
        archive = _archive({START: [_record()]})
        result = _count(archive)
        assert result.count == 1

    def test_a_reservation_does_not_double_exclude_an_already_machine_action(self) -> None:
        """A reserved name that is also a registered machine principal is
        excluded once, by the machine-principal test — reservation applies
        on top, not instead."""
        archive = _archive(
            {
                START: [
                    _record(
                        userIdentity={
                            "type": "AssumedRole",
                            "arn": "arn:aws:sts::123456789012:assumed-role/test-runtime/s",
                            "sessionContext": {"sessionIssuer": {"userName": "test-runtime"}},
                        }
                    )
                ]
            }
        )
        result = _count(archive, reserved=frozenset({"UpdateFunctionCode"}))
        assert result.count == 0


class TestTrailingCalendarMonth:
    def test_the_window_is_month_to_date(self) -> None:
        from crucible.autonomy import trailing_calendar_month

        start, end = trailing_calendar_month(dt.date(2026, 9, 10))
        assert start == dt.date(2026, 9, 1)
        assert end == dt.date(2026, 9, 10)

    def test_the_first_of_the_month_is_a_one_day_window(self) -> None:
        from crucible.autonomy import trailing_calendar_month

        start, end = trailing_calendar_month(dt.date(2026, 9, 1))
        assert start == end == dt.date(2026, 9, 1)


# ---------------------------------------------------------------------------
# alpha-engine-config-I10608 — attributing a release-pointer write
# ---------------------------------------------------------------------------

#: The pointer's full S3 key and the store bucket the writes name. Synthetic:
#: `tests/test_no_infra_literals.py` keeps real identifiers out of this tree.
STORE_BUCKET = "a-test-store"
POINTER_OBJECT_KEY = "crucible/releases/current"

A_MACHINE_ROLE = "test-runtime"


def _pointer_record(at: dt.datetime, principal: str, **over) -> dict:
    document = _record(
        eventTime=at.isoformat().replace("+00:00", "Z"),
        eventName="PutObject",
        eventSource="s3.amazonaws.com",
        requestParameters={"bucketName": STORE_BUCKET, "key": POINTER_OBJECT_KEY},
        userIdentity={
            "type": "AssumedRole",
            "arn": f"arn:aws:sts::123456789012:assumed-role/{principal}/a-session",
            "sessionContext": {"sessionIssuer": {"userName": principal}},
        },
    )
    document.update(over)
    return document


def _attribute(client, **over):
    from crucible.autonomy import attribute_pointer_writes

    kwargs = {
        "bucket": "trail",
        "prefix": f"{ARCHIVE_PREFIX}/us-east-1",
        "object_bucket": STORE_BUCKET,
        "object_key": POINTER_OBJECT_KEY,
        "since": dt.datetime(2026, 8, 3, 0, 0, tzinfo=dt.UTC),
        "until": dt.datetime(2026, 8, 4, 12, 0, tzinfo=dt.UTC),
        "machines": MACHINES,
    }
    kwargs.update(over)
    return attribute_pointer_writes(client, **kwargs)


class TestAttributingAPointerWrite:
    """Brian's ruling 2026-09-12 (option (a)): the autonomy window restarts on
    a HUMAN change only, so `crucible.gate` needs to know who moved
    `releases/current`. The pointer document cannot say — it is a
    deterministic `release.json` reference, byte-identical whoever put it
    there — so the writer comes from the archive this module already walks.
    """

    MACHINE_FLIP = dt.datetime(2026, 8, 4, 12, 0, tzinfo=dt.UTC)
    HUMAN_PIN = dt.datetime(2026, 8, 4, 12, 0, tzinfo=dt.UTC)

    def test_a_write_by_a_declared_role_is_machine(self) -> None:
        archive = _archive({END: [_pointer_record(self.MACHINE_FLIP, A_MACHINE_ROLE)]})
        result = _attribute(archive)
        assert result.unattributable is None
        assert result.latest_human is None
        assert [w.machine for w in result.writes] == [True]

    def test_a_write_by_anyone_else_is_human(self) -> None:
        archive = _archive({END: [_pointer_record(self.HUMAN_PIN, "a-laptop-operator")]})
        result = _attribute(archive)
        assert result.unattributable is None
        assert result.latest_human == self.HUMAN_PIN

    def test_a_write_at_or_before_the_floor_cannot_be_the_answer(self) -> None:
        """``since`` is the floor the answer has to beat."""
        early = dt.datetime(2026, 8, 3, 6, 0, tzinfo=dt.UTC)
        archive = _archive(
            {
                START: [_pointer_record(early, "a-laptop-operator")],
                END: [_pointer_record(self.MACHINE_FLIP, A_MACHINE_ROLE)],
            }
        )
        result = _attribute(archive, since=dt.datetime(2026, 8, 3, 9, 0, tzinfo=dt.UTC))
        assert result.latest_human is None
        assert result.unattributable is None

    def test_a_write_against_another_key_is_not_a_pointer_write(self) -> None:
        """Matched on `requestParameters`, not by substring: `_touches`'s
        deliberately broad scan would match any record merely mentioning the
        key, and this read asks about ONE named object."""
        other = _pointer_record(self.MACHINE_FLIP, "a-laptop-operator")
        other["requestParameters"] = {
            "bucketName": STORE_BUCKET,
            "key": "crucible/releases/2026-08-04/release.json",
        }
        result = _attribute(_archive({END: [other]}))
        assert result.writes == ()
        assert result.latest_human is None
        # Nothing explains the flip at `until`, which is the caller's cue to
        # treat it as human.
        assert result.unattributable is not None

    def test_a_flip_no_archived_write_explains_is_unattributable(self) -> None:
        result = _attribute(_archive({}))
        assert result.latest_human is None
        assert "matches no archived" in (result.unattributable or "")

    def test_an_uncovered_day_is_a_gap_not_silence(self) -> None:
        """A trail always delivers, so a day with no object means the trail
        does not cover it — never "nobody moved the pointer"."""
        result = _attribute(_archive({}, cover=(END,)))
        assert result.latest_human is None
        assert "delivered no objects" in (result.unattributable or "")

    def test_the_scan_stops_at_the_newest_day_carrying_a_human_write(self) -> None:
        """Walked BACKWARD with an early stop: the latest human write is on
        the newest day that has one, so nothing older can change the answer.
        On a system flipping the pointer daily that is one day of archive
        rather than the whole span."""
        archive = _archive(
            {
                START: [_pointer_record(dt.datetime(2026, 8, 3, 6, 0, tzinfo=dt.UTC), "older")],
                END: [_pointer_record(self.HUMAN_PIN, "a-laptop-operator")],
            }
        )
        result = _attribute(archive)
        assert result.latest_human == self.HUMAN_PIN
        assert [w.principal for w in result.writes] == ["a-laptop-operator"]

    def test_no_bucket_is_refused_rather_than_answered(self) -> None:
        from crucible.autonomy import ArchiveMissingError

        with pytest.raises(ArchiveMissingError):
            _attribute(_archive({}), bucket="")

    def test_an_unparseable_event_time_is_unattributable(self) -> None:
        """A write that cannot be placed relative to the floor settles
        nothing, and the caller's safe reading of "settles nothing" is
        HUMAN."""
        bad = _pointer_record(self.MACHINE_FLIP, A_MACHINE_ROLE, eventTime="not-a-timestamp")
        result = _attribute(_archive({END: [bad]}))
        assert result.latest_human is None
        assert "will not parse" in (result.unattributable or "")

    def test_the_backward_scan_reads_the_whole_archive_or_hides_where_it_stopped(self) -> None:
        """The floor is the system's creation, which recedes for ever: without
        a bound every read would walk the whole archive."""
        days = autonomy._POINTER_ATTRIBUTION_MAX_DAYS
        covered = tuple(END - dt.timedelta(days=n) for n in range(days + 5))
        archive = _archive(
            {END: [_pointer_record(self.MACHINE_FLIP, A_MACHINE_ROLE)]}, cover=covered
        )
        result = _attribute(archive, since=self.MACHINE_FLIP - dt.timedelta(days=days + 2))
        assert result.objects_read == days
        assert result.unattributable is None
        assert result.latest_human is None
        oldest = END - dt.timedelta(days=days - 1)
        assert result.since == dt.datetime.combine(oldest, dt.time(), dt.UTC)


# ---------------------------------------------------------------------------
# alpha-engine-config-I11448 — the byte-needle pre-filter before `json.loads`
# ---------------------------------------------------------------------------


class _RawBytesS3(_FakeS3):
    """A fake whose objects may be given as exact raw JSON text.

    `_FakeS3` serializes with Python's `json.dumps`, which never writes a
    ``\\/`` and only writes ``\\u`` for non-ASCII — so the escapes a
    necessary-condition filter has to survive could never reach it through
    that fake. These objects carry them literally.
    """

    def __init__(self, objects: dict[str, list[dict]], raw: dict[str, str]) -> None:
        super().__init__({**objects, **{key: [] for key in raw}})
        self._raw = raw

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803 - boto3's shape
        if Key not in self._raw:
            return super().get_object(Bucket=Bucket, Key=Key)
        payload = gzip.compress(self._raw[Key].encode("utf-8"))

        class _Body:
            def read(self) -> bytes:
                return payload

        return {"Body": _Body()}


def _day_key(day: dt.date, name: str) -> str:
    return f"{ARCHIVE_PREFIX}/us-east-1/{day:%Y/%m/%d}/{name}.json.gz"


def _noise(n: int) -> list[dict]:
    """Records that carry neither the pointer key nor the CloudFormation
    source — the ~99% of an archive day the needle exists to skip."""
    return [_record(requestID=f"noise-{i}") for i in range(n)]


class TestTheNeedleIsANecessaryCondition:
    """`_needle_rules_out` may only skip an object that CANNOT hold a match:
    the readers it serves assert a count of zero, so a false skip is a gate
    reading clean because it could not see."""

    def test_a_present_needle_is_never_ruled_out(self) -> None:
        assert not autonomy._needle_rules_out(b'{"key":"a/b/current"}', b"a/b/current")

    def test_an_absent_needle_with_no_escape_is_ruled_out(self) -> None:
        assert autonomy._needle_rules_out(b'{"key":"a/b/other"}', b"a/b/current")

    def test_a_unicode_escape_anywhere_falls_through(self) -> None:
        raw = b'{"key":"a/b/cu\\u0072rent"}'
        assert json.loads(raw)["key"] == "a/b/current"
        assert not autonomy._needle_rules_out(raw, b"a/b/current")

    def test_an_escaped_solidus_falls_through_for_a_needle_holding_one(self) -> None:
        raw = b'{"key":"a\\/b\\/current"}'
        assert json.loads(raw)["key"] == "a/b/current"
        assert not autonomy._needle_rules_out(raw, b"a/b/current")

    def test_an_escaped_solidus_does_not_disable_a_slash_free_needle(self) -> None:
        assert autonomy._needle_rules_out(b'{"k":"x\\/y"}', b"cloudformation.amazonaws.com")

    @pytest.mark.parametrize(
        "value", ["", 'say "hi"', "back\\slash", "tab\there", "caf\u00e9", "line\nbreak"]
    )
    def test_a_value_json_must_escape_gets_no_needle(self, value: str) -> None:
        assert autonomy.literal_needle(value) is None

    def test_a_plain_key_gets_its_own_bytes(self) -> None:
        assert autonomy.literal_needle(POINTER_OBJECT_KEY) == POINTER_OBJECT_KEY.encode()


class TestTheNeedleSkipsDecodeOnly:
    def test_a_ruled_out_object_is_counted_read_but_never_decoded(self) -> None:
        archive = _archive({END: _noise(3)}, cover=(END,))
        read = autonomy.iter_archive_records(
            archive,
            bucket="trail",
            prefix=f"{ARCHIVE_PREFIX}/us-east-1",
            start=END,
            end=END,
            needle=b"not-in-any-record",
        )
        assert read.objects_by_day == {END: 1}
        assert read.objects_prefiltered == 1
        assert read.records_scanned == 0
        assert read.uncovered_days == ()


def _pointer_archive(write: dict) -> _FakeS3:
    """One day holding the pointer write in one object and noise in two."""
    return _FakeS3(
        {
            _day_key(END, "a"): _noise(4),
            _day_key(END, "b"): [*_noise(2), write],
            _day_key(END, "c"): _noise(5),
        }
    )


class TestThePointerWalkIsNeedleFiltered:
    FLIP = dt.datetime(2026, 8, 4, 12, 0, tzinfo=dt.UTC)

    def test_only_objects_carrying_the_pointer_key_are_decoded(self) -> None:
        result = _attribute(_pointer_archive(_pointer_record(self.FLIP, "a-laptop-operator")))
        assert result.latest_human == self.FLIP
        # Only object "b" (two noise records plus the write) was decoded.
        assert result.records_scanned == 3
        assert result.objects_read == 3

    def test_the_answer_is_identical_with_and_without_the_needle(self, monkeypatch) -> None:
        for principal in ("a-laptop-operator", A_MACHINE_ROLE):
            archive = _pointer_archive(_pointer_record(self.FLIP, principal))
            filtered = _attribute(archive)
            monkeypatch.setattr(autonomy, "literal_needle", lambda _value: None)
            unfiltered = _attribute(archive)
            monkeypatch.undo()
            assert unfiltered.records_scanned == 12
            assert (filtered.writes, filtered.latest_human, filtered.unattributable) == (
                unfiltered.writes,
                unfiltered.latest_human,
                unfiltered.unattributable,
            )
            assert filtered.objects_read == unfiltered.objects_read

    @pytest.mark.parametrize(
        "spelled",
        [
            "crucible\\u002freleases\\u002fcurrent",
            "crucible\\/releases\\/current",
            "\\u0063rucible/releases/current",
        ],
    )
    def test_an_escaped_pointer_key_is_still_attributed(self, spelled: str) -> None:
        record = _pointer_record(self.FLIP, "a-laptop-operator")
        record["requestParameters"] = {"bucketName": STORE_BUCKET, "key": "PLACEHOLDER"}
        raw = json.dumps({"Records": [record]}).replace("PLACEHOLDER", spelled)
        assert POINTER_OBJECT_KEY.encode() not in raw.encode()
        archive = _RawBytesS3({_day_key(END, "a"): _noise(2)}, {_day_key(END, "b"): raw})
        result = _attribute(archive)
        assert result.latest_human == self.FLIP


# ---------------------------------------------------------------------------
# alpha-engine-config-I11792 — the per-calendar-day result cache
# ---------------------------------------------------------------------------

#: A month-to-date-shaped window of four calendar days ending TODAY: the first
#: two are closed (<= today - 2); the last two are yesterday and today.
CACHE_START = dt.date(2026, 9, 1)
CACHE_END = dt.date(2026, 9, 4)
CACHE_TODAY = CACHE_END
CACHE_DAYS = tuple(CACHE_START + dt.timedelta(days=i) for i in range(4))


class _MemoryCache:
    """A :class:`crucible.autonomy.DayCache` over a dict, counting traffic."""

    def __init__(self) -> None:
        self.documents: dict[tuple[str, dt.date], dict] = {}
        self.gets: list[dt.date] = []
        self.puts: list[dt.date] = []

    def get(self, scope: str, day: dt.date) -> dict | None:
        self.gets.append(day)
        document = self.documents.get((scope, day))
        # A copy, as a real store returns: the reader must not alias it.
        return json.loads(json.dumps(document)) if document is not None else None

    def put(self, scope: str, day: dt.date, document: dict) -> None:
        self.puts.append(day)
        self.documents[(scope, day)] = json.loads(json.dumps(document))


class _BrokenCache(_MemoryCache):
    def get(self, scope: str, day: dt.date) -> dict | None:
        raise RuntimeError("cache unreachable")

    def put(self, scope: str, day: dt.date, document: dict) -> None:
        raise RuntimeError("cache unwritable")


class _CountingS3(_FakeS3):
    """Records which archive objects were downloaded."""

    def __init__(self, objects: dict[str, list[dict]]) -> None:
        super().__init__(objects)
        self.fetched: list[str] = []
        self._lock = threading.Lock()

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803 - boto3's shape
        with self._lock:
            self.fetched.append(Key)
        return super().get_object(Bucket=Bucket, Key=Key)


def _cache_archive(
    records_by_day: dict[dt.date, list[dict]] | None = None,
    *,
    cover: tuple[dt.date, ...] = CACHE_DAYS,
) -> _CountingS3:
    objects: dict[str, list[dict]] = {}
    for day in cover:
        objects[f"{ARCHIVE_PREFIX}/us-east-1/{day:%Y/%m/%d}/part.json.gz"] = list(
            (records_by_day or {}).get(day, [])
        )
    return _CountingS3(objects)


def _fetched_days(client: _CountingS3) -> set[dt.date]:
    days = set()
    for key in client.fetched:
        yyyy, mm, dd = key.split("/")[-4:-1]
        days.add(dt.date(int(yyyy), int(mm), int(dd)))
    return days


def _cached_count(client, cache, **over):
    kwargs = {
        "start": CACHE_START,
        "end": CACHE_END,
        "cache": cache,
        "today": CACHE_TODAY,
    }
    kwargs.update(over)
    return _count(client, **kwargs)


def _human_on(day: dt.date, request_id: str, **over) -> dict:
    return _record(eventTime=f"{day.isoformat()}T12:00:00Z", requestID=request_id, **over)


class TestTheDayCache:
    """Closed days are scanned once, ever; the answer never changes."""

    def test_a_miss_scans_and_stores_only_closed_days(self) -> None:
        client = _cache_archive({day: [_human_on(day, f"r-{day}")] for day in CACHE_DAYS})
        cache = _MemoryCache()
        result = _cached_count(client, cache)
        assert result.count == 4
        assert _fetched_days(client) == set(CACHE_DAYS)
        # 09-01 and 09-02 are <= 09-04 - 2; 09-03 (yesterday) and 09-04 are not.
        assert sorted(cache.puts) == [CACHE_DAYS[0], CACHE_DAYS[1]]

    def test_a_hit_downloads_only_the_open_days_and_answers_identically(self) -> None:
        records = {day: [_human_on(day, f"r-{day}")] for day in CACHE_DAYS}
        cache = _MemoryCache()
        first = _cached_count(_cache_archive(records), cache)
        second_client = _cache_archive(records)
        second = _cached_count(second_client, cache)
        assert _fetched_days(second_client) == {CACHE_DAYS[2], CACHE_DAYS[3]}
        assert second.to_dict() == first.to_dict()
        assert second.to_dict() == _cached_count(_cache_archive(records), None).to_dict()

    def test_the_raw_read_reports_which_days_came_from_the_cache(self) -> None:
        cache = _MemoryCache()
        kwargs = {
            "bucket": "trail",
            "prefix": ARCHIVE_PREFIX,
            "start": CACHE_START,
            "end": CACHE_END,
            "keep": lambda r: True,
            "cache": cache,
            "cache_scope": "test/v1",
            "today": CACHE_TODAY,
        }
        records = {CACHE_DAYS[0]: [_record(), _record()]}
        first = autonomy.iter_archive_records(_cache_archive(records), **kwargs)
        second = autonomy.iter_archive_records(_cache_archive(records), **kwargs)
        assert first.days_from_cache == 0
        assert second.days_from_cache == 2
        assert second.records_scanned == first.records_scanned == 2
        assert second.objects_by_day == first.objects_by_day

    def test_a_hole_is_never_cached_and_stays_a_hole(self) -> None:
        """A closed day with no delivered objects is neither stored nor looked
        up, and a cached document for a day that is now EMPTY cannot cover
        it — coverage is taken from the live listing alone."""
        hole = CACHE_DAYS[1]
        cache = _MemoryCache()
        with pytest.raises(ArchiveMissingError, match=hole.isoformat()):
            _cached_count(_cache_archive(cover=tuple(d for d in CACHE_DAYS if d != hole)), cache)
        assert hole not in cache.puts
        assert hole not in cache.gets

        # Now plant a perfectly valid-looking document for that day, as if a
        # previous read had covered it, and read again over the hole.
        _cached_count(_cache_archive(), cache)
        assert hole in cache.puts
        with pytest.raises(ArchiveMissingError, match=hole.isoformat()):
            _cached_count(_cache_archive(cover=tuple(d for d in CACHE_DAYS if d != hole)), cache)

    def test_today_and_yesterday_are_never_cached(self) -> None:
        today = CACHE_END
        cache = _MemoryCache()
        _cached_count(_cache_archive(), cache, today=today)
        _cached_count(_cache_archive(), cache, today=today)
        assert today not in cache.puts and today not in cache.gets
        assert today - dt.timedelta(days=1) not in cache.puts
        assert today - dt.timedelta(days=1) not in cache.gets
        assert set(cache.puts) == {CACHE_DAYS[0], CACHE_DAYS[1]}

    def test_the_closed_day_margin_is_two_days(self) -> None:
        assert autonomy.CACHE_CLOSED_AFTER_DAYS == 2

    def test_filters_are_applied_after_the_cache(self) -> None:
        """The cache holds RAW candidates: a reservation or a machine role
        added after a day was cached must change the answer for that day."""
        closed = CACHE_DAYS[0]
        records = {closed: [_human_on(closed, "r-1", eventName="AssumeRoleWithSAML")]}
        cache = _MemoryCache()
        assert _cached_count(_cache_archive(records), cache).count == 1
        assert closed in cache.puts

        client = _cache_archive(records)
        reserved = _cached_count(client, cache, reserved=frozenset({"AssumeRoleWithSAML"}))
        assert closed not in _fetched_days(client), "the day must come from the cache"
        assert reserved.count == 0

        human_role = "AWSReservedSSO_admin"
        as_machine = _cached_count(
            _cache_archive(records),
            cache,
            machines=MACHINES | {human_role},
        )
        assert as_machine.count == 0
        assert _cached_count(_cache_archive(records), cache).count == 1

    def test_a_late_delivery_invalidates_the_cached_day(self) -> None:
        closed = CACHE_DAYS[0]
        cache = _MemoryCache()
        _cached_count(_cache_archive(), cache)
        late = _cache_archive()
        late._objects[f"{ARCHIVE_PREFIX}/us-east-1/{closed:%Y/%m/%d}/late.json.gz"] = [
            _human_on(closed, "late")
        ]
        result = _cached_count(late, cache)
        assert closed in _fetched_days(late)
        assert [a.request_id for a in result.actions] == ["late"]

    def test_a_document_for_another_scope_or_schema_is_a_miss(self) -> None:
        closed = CACHE_DAYS[0]
        cache = _MemoryCache()
        _cached_count(_cache_archive(), cache)
        for (_scope, day), document in cache.documents.items():
            if day == closed:
                document["schema"] = 999
        client = _cache_archive()
        _cached_count(client, cache)
        assert closed in _fetched_days(client)
        assert CACHE_DAYS[1] not in _fetched_days(client)

    def test_a_broken_cache_falls_back_to_the_scan_and_says_so(self) -> None:
        records = {day: [_human_on(day, f"r-{day}")] for day in CACHE_DAYS}
        read = autonomy.iter_archive_records(
            _cache_archive(records),
            bucket="trail",
            prefix=ARCHIVE_PREFIX,
            start=CACHE_START,
            end=CACHE_END,
            keep=lambda r: True,
            cache=_BrokenCache(),
            cache_scope="test/v1",
            today=CACHE_TODAY,
        )
        assert len(read.records) == 4
        assert len(read.cache_failures) == 4  # two reads and two writes
        assert _cached_count(_cache_archive(records), _BrokenCache()).count == 4

    def test_a_cache_without_a_scope_or_predicate_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cache_scope"):
            autonomy.iter_archive_records(
                _cache_archive(),
                bucket="trail",
                prefix=ARCHIVE_PREFIX,
                start=CACHE_START,
                end=CACHE_END,
                cache=_MemoryCache(),
                cache_scope="test/v1",
            )

    def test_the_pointer_read_is_cached_under_its_own_scope(self) -> None:
        closed = CACHE_DAYS[0]
        cache = _MemoryCache()
        until = dt.datetime(2026, 9, 1, 12, 0, tzinfo=dt.UTC)
        write = _pointer_record(until, A_MACHINE_ROLE)
        records = {closed: [write]}
        common = {
            "since": dt.datetime(2026, 8, 31, tzinfo=dt.UTC),
            "until": until,
            "cache": cache,
            "today": CACHE_TODAY,
        }
        first = _attribute(_cache_archive(records), **common)
        again_client = _cache_archive(records)
        again = _attribute(again_client, **common)
        assert again == first
        assert closed not in _fetched_days(again_client)
        scopes = {scope.split("/", 1)[0] for scope, _day in cache.documents}
        assert scopes == {"pointer-writes"}


class _FakeS3WithPut(_FakeS3):
    def __init__(self) -> None:
        super().__init__({})
        self.stored: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str):  # noqa: N803
        self.stored[Key] = Body

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803 - boto3's shape
        if Key not in self.stored:
            error = RuntimeError("NoSuchKey")
            error.response = {"Error": {"Code": "NoSuchKey"}}  # type: ignore[attr-defined]
            raise error
        payload = self.stored[Key]

        class _Body:
            def read(self) -> bytes:
                return payload

        return {"Body": _Body()}


class TestS3DayCache:
    def test_round_trip_and_a_missing_key_is_a_miss(self) -> None:
        client = _FakeS3WithPut()
        cache = autonomy.S3DayCache(client, "cache-bucket", "crucible/board/ct-cache")
        assert cache.get("scope/v1", CACHE_START) is None
        cache.put("scope/v1", CACHE_START, {"schema": 1, "records": []})
        assert cache.get("scope/v1", CACHE_START) == {"schema": 1, "records": []}
        (key,) = client.stored
        assert key.startswith("crucible/board/ct-cache/v1/")
        assert key.endswith("/2026/09/01.json")
        assert "scope" not in key, "the scope is hashed, never spelled, in the key"

    def test_a_document_is_stored_gzipped_and_reads_back_identical(self) -> None:
        """alpha-engine-config-I12793: every stored byte is read back from a
        GitHub-hosted runner on every render, so the body is gzipped — and it
        must read back as exactly the document that was put."""
        client = _FakeS3WithPut()
        cache = autonomy.S3DayCache(client, "cache-bucket", "crucible/board/ct-cache")
        document = {
            "schema": 1,
            "records": [{"eventName": "PutObject", "eventTime": "2026-09-01T00:00:00Z"}] * 50,
        }
        cache.put("scope/v1", CACHE_START, document)
        (body,) = client.stored.values()
        assert body[:2] == b"\x1f\x8b"
        plain = json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")
        assert gzip.decompress(body) == plain
        assert len(body) < len(plain)
        assert cache.get("scope/v1", CACHE_START) == document
        cache.put("scope/v1", CACHE_START, document)
        assert client.stored[next(iter(client.stored))] == body, "the body is deterministic"

    def test_a_plain_json_document_written_before_gzip_still_reads(self) -> None:
        client = _FakeS3WithPut()
        cache = autonomy.S3DayCache(client, "cache-bucket", "crucible/board/ct-cache")
        document = {"schema": 1, "records": [{"eventName": "PutObject"}]}
        client.stored[cache.key("scope/v1", CACHE_START)] = json.dumps(document).encode("utf-8")
        assert cache.get("scope/v1", CACHE_START) == document

    def test_a_denied_read_is_raised_not_read_as_a_miss(self) -> None:
        class _Denied(_FakeS3WithPut):
            def get_object(self, *, Bucket: str, Key: str):  # noqa: N803
                error = RuntimeError("AccessDenied")
                error.response = {"Error": {"Code": "AccessDenied"}}  # type: ignore[attr-defined]
                raise error

        with pytest.raises(RuntimeError, match="AccessDenied"):
            autonomy.S3DayCache(_Denied(), "b", "p").get("s", CACHE_START)

    def test_configured_day_cache_reads_the_setting(self, monkeypatch) -> None:
        monkeypatch.delenv("CRUCIBLE_CLOUDTRAIL_DAY_CACHE", raising=False)
        assert autonomy.configured_day_cache(object()) is None
        monkeypatch.setenv("CRUCIBLE_CLOUDTRAIL_DAY_CACHE", "s3://a-bucket/crucible/board/c")
        cache = autonomy.configured_day_cache(object())
        assert cache is not None
        assert (cache.bucket, cache.prefix) == ("a-bucket", "crucible/board/c")
        monkeypatch.setenv("CRUCIBLE_CLOUDTRAIL_DAY_CACHE", "/board/c")
        with pytest.raises(ValueError, match="s3://"):
            autonomy.configured_day_cache(object())
