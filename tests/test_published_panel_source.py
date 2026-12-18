"""`PublishedPanelSource`: the producer's published daily panel, consumed.

`nousergon-data` publishes ``data_collection/panel/{trading_day}/panel.parquet``
plus ``manifest.json``; `data.daily` reads exactly that and nothing else. These
tests pin the two contract versions the consumer accepts
(`tests/contracts/daily_panel.schema.json`, `daily_panel_manifest.schema.json`),
run the REAL reader through the REAL `run_daily` and CLI handler, and prove that
every corrupt or unavailable publication fails with `MissingSourceError` while
ArcticDB is never touched — the ArcticDB entry points are replaced here by
functions that fail the test if called.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import inspect
import io
import json
import textwrap
from pathlib import Path

import jsonschema
import pandas as pd
import pytest
from conftest import sessions_ending, synthetic_frames

from crucible import track_a
from crucible.cli import build_parser, main
from crucible.data import FramePriceSource, run_daily
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.data.sources import (
    PANEL_COLUMNS,
    PUBLISHED_MANIFEST_SCHEMA_VERSION,
    PUBLISHED_PANEL_COLUMNS,
    PUBLISHED_PANEL_SCHEMA_VERSION,
    MissingSourceError,
    PublishedPanelSource,
    normalize_panel,
    published_artifact_paths,
)
from crucible.manifest import manifest_key
from crucible.runner import run_job
from crucible.store import LocalStore

CONTRACTS = Path(__file__).parent / "contracts"
ROW_SCHEMA = json.loads((CONTRACTS / "daily_panel.schema.json").read_text())
MANIFEST_SCHEMA = json.loads((CONTRACTS / "daily_panel_manifest.schema.json").read_text())

DAY = dt.date(2026, 8, 28)
LOOKBACK = 486
BUCKET = "published-test-bucket"
REVISION = "producer-rev-0123456"
PANEL_KEY = "data/2026-08-28/panel.parquet"
COVERAGE_KEY = "data/2026-08-28/coverage.json"


@pytest.fixture(autouse=True)
def arcticdb_is_never_touched():
    """Every ArcticDB entry point fails the test that reaches it."""
    import nousergon_lib.arcticdb as arcticdb

    calls: list[str] = []
    originals = {}

    def _poison(name):
        def _fail(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"ArcticDB entry point {name} was reached")

        return _fail

    names = ("open_arctic", "open_universe_lib", "load_universe_ohlcv", "_load_arctic_frames")
    for name in names:
        originals[name] = getattr(arcticdb, name)
        setattr(arcticdb, name, _poison(name))
    try:
        yield calls
    finally:
        for name, original in originals.items():
            setattr(arcticdb, name, original)
    assert calls == []


def _retained_frame() -> pd.DataFrame:
    """A name that LEFT the live listing: history that stops well before DAY."""
    last = sessions_ending(DAY - dt.timedelta(days=60), 1)[0]
    return synthetic_frames(end=last, sessions=40, names=["OLDX"], seed=7)["OLDX"]


def build_publication(
    frames,
    *,
    retained=None,
    unlisted=(),
    day=DAY,
    mutate_frame=None,
    mutate_manifest=None,
):
    """The bytes and manifest a producer following the contracts would publish."""
    live = normalize_panel(frames, end=day, lookback_days=900)
    live["retained"] = False
    parts = [live]
    if retained:
        old = normalize_panel(retained, end=day, lookback_days=900)
        old["retained"] = True
        parts.append(old)
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.sort_values(["trading_day", "ticker"]).reset_index(drop=True)
    if mutate_frame is not None:
        panel = mutate_frame(panel)
    buffer = io.BytesIO()
    panel.to_parquet(buffer, index=False, compression="snappy")
    payload = buffer.getvalue()
    sessions = sorted(set(panel["trading_day"]))
    manifest = {
        "schema_version": PUBLISHED_MANIFEST_SCHEMA_VERSION,
        "trading_day": day.isoformat(),
        "panel_schema_version": PUBLISHED_PANEL_SCHEMA_VERSION,
        "panel_sha256": hashlib.sha256(payload).hexdigest(),
        "panel_bytes": len(payload),
        "rows": len(panel),
        "symbols": int(panel["ticker"].nunique()),
        "sessions": len(sessions),
        "first_trading_day": sessions[0].isoformat(),
        "last_trading_day": sessions[-1].isoformat(),
        "retained_symbols": sorted(set(panel.loc[panel["retained"], "ticker"])),
        "unlisted_symbols": sorted(unlisted),
        "producer_revision": REVISION,
        "generated_at": "2026-08-28T22:05:00Z",
    }
    if mutate_manifest is not None:
        manifest = mutate_manifest(manifest)
    return payload, manifest


def publish(store, frames, *, day=DAY, skip=(), **kwargs):
    payload, manifest = build_publication(frames, day=day, **kwargs)
    panel_path, manifest_path = published_artifact_paths(day)
    if "panel" not in skip:
        store.put_bytes(panel_path, payload)
    if "manifest" not in skip:
        store.put_bytes(manifest_path, json.dumps(manifest, sort_keys=True).encode())
    return manifest


def wrong_hash(manifest):
    return {**manifest, "panel_sha256": "0" * 64}


@pytest.fixture
def published_store(tmp_path, frames, benchmark_frames):
    store = LocalStore(tmp_path / "bucket")
    publish(store, {**frames, **benchmark_frames})
    return store


@pytest.fixture
def reader(published_store):
    return PublishedPanelSource(published_store, label=BUCKET)


def compile_day(root, reader, symbols):
    store = LocalStore(root)
    run_job(
        "data.daily",
        lambda c: run_daily(
            c,
            source=reader,
            point_in_time=UnavailablePointInTimeSource(reason="synthetic fixture market"),
            expected_symbols=symbols,
        ),
        store=store,
        trading_day=DAY,
    )
    return store


def frame_from(store, key):
    return pd.read_parquet(io.BytesIO(store.get_bytes(key)))


# ── the pinned contracts ──────────────────────────────────────────────────────


class TestPinnedContracts:
    def test_both_pinned_schemas_are_valid_json_schemas(self):
        jsonschema.Draft202012Validator.check_schema(ROW_SCHEMA)
        jsonschema.Draft202012Validator.check_schema(MANIFEST_SCHEMA)

    def test_the_schemas_pin_the_versions_and_columns_the_reader_accepts(self):
        properties = MANIFEST_SCHEMA["properties"]
        assert properties["schema_version"]["const"] == PUBLISHED_MANIFEST_SCHEMA_VERSION
        assert properties["panel_schema_version"]["const"] == PUBLISHED_PANEL_SCHEMA_VERSION
        assert set(ROW_SCHEMA["required"]) == set(PUBLISHED_PANEL_COLUMNS)
        assert set(ROW_SCHEMA["properties"]) == set(PUBLISHED_PANEL_COLUMNS)

    def test_a_published_row_and_manifest_conform_to_the_pinned_schemas(self, frames):
        payload, manifest = build_publication(frames)
        jsonschema.validate(manifest, MANIFEST_SCHEMA)
        panel = pd.read_parquet(io.BytesIO(payload))
        assert list(panel.columns) == list(PUBLISHED_PANEL_COLUMNS)
        for record in panel.head(5).to_dict("records"):
            record["trading_day"] = record["trading_day"].isoformat()
            record["retained"] = bool(record["retained"])
            jsonschema.validate(record, ROW_SCHEMA)

    @pytest.mark.parametrize(
        "change",
        [
            {"close_raw": 0.0},
            {"volume_raw": -1.0},
            {"ticker": ""},
            {"trading_day": "not-a-date"},
            {"unexpected": 1},
        ],
    )
    def test_a_rejected_row_fails_the_pinned_schema(self, change):
        row = {
            "trading_day": "2026-08-28",
            "ticker": "AAA",
            "open_raw": 1.0,
            "high_raw": 2.0,
            "low_raw": 0.5,
            "close_raw": 1.5,
            "volume_raw": 10.0,
            "retained": False,
        }
        checker = jsonschema.FormatChecker()
        jsonschema.validate(row, ROW_SCHEMA, format_checker=checker)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**row, **change}, ROW_SCHEMA, format_checker=checker)

    @pytest.mark.parametrize(
        "change",
        [
            {"schema_version": "data_daily_panel_manifest.v2"},
            {"panel_schema_version": "daily_panel.v2"},
            {"panel_sha256": "abc"},
            {"panel_bytes": 0},
            {"retained_symbols": ["B", "B"]},
            {"unexpected": 1},
        ],
    )
    def test_a_rejected_manifest_fails_the_pinned_schema(self, frames, change):
        _, manifest = build_publication(frames)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**manifest, **change}, MANIFEST_SCHEMA)


# ── the reader, accepted ──────────────────────────────────────────────────────


class TestAcceptedPublication:
    def test_it_serves_the_canonical_panel(self, reader, source):
        symbols = source.symbols()
        panel = reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=symbols)
        assert list(panel.columns) == list(PANEL_COLUMNS)
        assert panel.attrs["unlisted_in_window"] == []
        expected = source.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=symbols)
        pd.testing.assert_frame_equal(panel, expected, check_exact=True)

    def test_it_filters_to_the_requested_symbols(self, reader):
        panel = reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000", "T001"])
        assert set(panel["ticker"]) == {"T000", "T001"}

    def test_a_requested_symbol_the_publication_lacks_is_an_outage(self, reader):
        with pytest.raises(MissingSourceError, match="NOPE"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000", "NOPE"])

    def test_the_snapshot_id_names_the_bytes_that_were_read(self, reader, published_store):
        with pytest.raises(MissingSourceError, match="before any panel was read"):
            reader.snapshot_id()
        reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000"])
        manifest = json.loads(published_store.get_bytes(published_artifact_paths(DAY)[1]))
        expected = f"published-panel:{BUCKET}:{DAY}:{manifest['panel_sha256']}"
        assert reader.snapshot_id() == expected
        assert reader.provenance()["producer_revision"] == REVISION

    def test_a_symbol_the_producer_names_unlisted_is_reported(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        publish(store, frames, unlisted=("NEWCO",))
        reader = PublishedPanelSource(store, label=BUCKET)
        symbols = ["T000", "NEWCO"]
        panel = reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=symbols)
        assert panel.attrs["unlisted_in_window"] == ["NEWCO"]
        assert set(panel["ticker"]) == {"T000"}

    def test_a_symbol_whose_history_ends_before_the_window_is_unlisted(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        publish(store, frames, retained={"OLDX": _retained_frame()})
        reader = PublishedPanelSource(store, label=BUCKET)
        panel = reader.load_panel(end=DAY, lookback_days=30, symbols=["T000", "OLDX"])
        assert panel.attrs["unlisted_in_window"] == ["OLDX"]

    def test_departed_names_keep_their_history(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        publish(store, frames, retained={"OLDX": _retained_frame()}, unlisted=("GONE",))
        reader = PublishedPanelSource(store, label=BUCKET)

        assert reader.retained_symbols(end=DAY, lookback_days=LOOKBACK) == ["OLDX"]
        assert reader.retained_symbols(end=DAY, lookback_days=30) == []
        # The live panel never carries a retained name unless it was asked for.
        live = reader.load_panel(end=DAY, lookback_days=LOOKBACK)
        assert "OLDX" not in set(live["ticker"])

        names = ["OLDX", "NEVER", "GONE"]
        departed = reader.load_departed(end=DAY, lookback_days=LOOKBACK, symbols=names)
        assert set(departed.panel["ticker"]) == {"OLDX"}
        assert departed.without_history == ("NEVER",)
        assert departed.panel["trading_day"].max() < DAY  # nothing filled forward

        empty = reader.load_departed(end=DAY, lookback_days=LOOKBACK, symbols=[])
        assert empty.panel.empty
        assert empty.without_history == ()

    def test_departed_history_matches_the_frame_source(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        old = _retained_frame()
        publish(store, frames, retained={"OLDX": old})
        reader = PublishedPanelSource(store, label=BUCKET)
        reference = FramePriceSource(frames, retained={"OLDX": old})
        names = ["OLDX", "NEVER"]
        got = reader.load_departed(end=DAY, lookback_days=LOOKBACK, symbols=names)
        want = reference.load_departed(end=DAY, lookback_days=LOOKBACK, symbols=names)
        pd.testing.assert_frame_equal(got.panel, want.panel, check_exact=True)
        assert got.without_history == want.without_history
        got_retained = reader.retained_symbols(end=DAY, lookback_days=LOOKBACK)
        want_retained = reference.retained_symbols(end=DAY, lookback_days=LOOKBACK)
        assert got_retained == want_retained


# ── the reader, refused ───────────────────────────────────────────────────────

#: name -> (publish() options, text the refusal must carry)
REFUSALS = {
    "missing panel": ({"skip": ("panel",)}, "not readable"),
    "missing manifest": ({"skip": ("manifest",)}, "not readable"),
    "manifest for another day": (
        {"mutate_manifest": lambda m: {**m, "trading_day": "2026-08-27"}},
        "not 2026-08-28",
    ),
    "unsupported manifest version": (
        {"mutate_manifest": lambda m: {**m, "schema_version": "data_daily_panel_manifest.v2"}},
        "supports only",
    ),
    "unsupported panel version": (
        {"mutate_manifest": lambda m: {**m, "panel_schema_version": "daily_panel.v2"}},
        "supports only",
    ),
    "unexpected manifest field": (
        {"mutate_manifest": lambda m: {**m, "extra": 1}},
        "unexpected",
    ),
    "hash mismatch": ({"mutate_manifest": wrong_hash}, "SHA-256"),
    "byte count mismatch": (
        {"mutate_manifest": lambda m: {**m, "panel_bytes": m["panel_bytes"] + 1}},
        "bytes",
    ),
    "non-positive price": (
        {"mutate_frame": lambda f: f.assign(close_raw=[0.0, *f["close_raw"][1:]])},
        "non-positive",
    ),
    "negative volume": (
        {"mutate_frame": lambda f: f.assign(volume_raw=[-1.0, *f["volume_raw"][1:]])},
        "negative",
    ),
    "null cell": (
        {"mutate_frame": lambda f: f.assign(open_raw=[float("nan"), *f["open_raw"][1:]])},
        "null",
    ),
    "high below low": (
        {"mutate_frame": lambda f: f.assign(high_raw=f["low_raw"] * 0.5)},
        "below its low_raw",
    ),
    "duplicate row": (
        {"mutate_frame": lambda f: pd.concat([f, f.head(1)], ignore_index=True)},
        "duplicate",
    ),
    "unexpected column": (
        {"mutate_frame": lambda f: f.assign(adj_close=1.0)},
        "columns",
    ),
    "missing column": (
        {"mutate_frame": lambda f: f.drop(columns=["volume_raw"])},
        "columns",
    ),
    "blank ticker": (
        {"mutate_frame": lambda f: f.assign(ticker=["", *f["ticker"][1:]])},
        "ticker",
    ),
    "rows after the day": (
        {"mutate_frame": lambda f: f.assign(trading_day=[*f["trading_day"][:-1], LATER])},
        "after 2026-08-28",
    ),
    "inconsistent row count": (
        {"mutate_manifest": lambda m: {**m, "rows": m["rows"] + 1}},
        "rows is",
    ),
    "inconsistent symbol count": (
        {"mutate_manifest": lambda m: {**m, "symbols": m["symbols"] + 1}},
        "symbols is",
    ),
    "inconsistent session count": (
        {"mutate_manifest": lambda m: {**m, "sessions": m["sessions"] - 1}},
        "sessions is",
    ),
    "inconsistent first day": (
        {"mutate_manifest": lambda m: {**m, "first_trading_day": "2020-01-02"}},
        "first_trading_day",
    ),
    "inconsistent retained symbols": (
        {"mutate_manifest": lambda m: {**m, "retained_symbols": ["T000"]}},
        "retained_symbols",
    ),
    "unlisted symbol with rows": (
        {"mutate_manifest": lambda m: {**m, "unlisted_symbols": ["T000"]}},
        "unlisted_symbols",
    ),
}
LATER = DAY + dt.timedelta(days=3)


class TestRefusedPublication:
    @pytest.mark.parametrize("case", sorted(REFUSALS))
    def test_a_corrupt_or_unavailable_publication_raises(self, case, tmp_path, frames):
        options, message = REFUSALS[case]
        store = LocalStore(tmp_path / "b")
        publish(store, frames, **options)
        reader = PublishedPanelSource(store, label=BUCKET)
        with pytest.raises(MissingSourceError, match=message):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000"])
        # Every entry point refuses the same artifact, not only load_panel.
        with pytest.raises(MissingSourceError):
            reader.retained_symbols(end=DAY, lookback_days=LOOKBACK)
        with pytest.raises(MissingSourceError):
            reader.load_departed(end=DAY, lookback_days=LOOKBACK, symbols=["T000"])

    def test_a_stale_panel_published_under_todays_path_is_refused(self, tmp_path):
        previous = sessions_ending(DAY, 2)[0]
        store = LocalStore(tmp_path / "b")
        payload, manifest = build_publication(synthetic_frames(end=previous), day=previous)
        manifest["trading_day"] = DAY.isoformat()
        panel_path, manifest_path = published_artifact_paths(DAY)
        store.put_bytes(panel_path, payload)
        store.put_bytes(manifest_path, json.dumps(manifest).encode())
        reader = PublishedPanelSource(store, label=BUCKET)
        with pytest.raises(MissingSourceError, match="last session"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000"])

    def test_a_panel_published_for_another_day_is_not_found(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        publish(store, frames, day=sessions_ending(DAY, 2)[0])
        reader = PublishedPanelSource(store, label=BUCKET)
        with pytest.raises(MissingSourceError, match="not readable"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000"])

    def test_a_window_shallower_than_the_catalogue_needs_is_refused(self, tmp_path):
        store = LocalStore(tmp_path / "b")
        publish(store, synthetic_frames(end=DAY, sessions=100))
        reader = PublishedPanelSource(store, label=BUCKET)
        with pytest.raises(MissingSourceError, match="session"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK, symbols=["T000"])

    def test_a_non_json_manifest_is_refused(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        publish(store, frames)
        store.put_bytes(published_artifact_paths(DAY)[1], b"not json")
        reader = PublishedPanelSource(store, label=BUCKET)
        with pytest.raises(MissingSourceError, match="not JSON"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK)

    def test_a_non_parquet_panel_with_a_matching_hash_is_refused(self, tmp_path, frames):
        store = LocalStore(tmp_path / "b")
        manifest = publish(store, frames)
        garbage = b"garbage"
        manifest["panel_sha256"] = hashlib.sha256(garbage).hexdigest()
        manifest["panel_bytes"] = len(garbage)
        panel_path, manifest_path = published_artifact_paths(DAY)
        store.put_bytes(panel_path, garbage)
        store.put_bytes(manifest_path, json.dumps(manifest).encode())
        reader = PublishedPanelSource(store, label=BUCKET)
        with pytest.raises(MissingSourceError, match="not readable"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK)

    def test_a_store_that_raises_is_an_unavailable_source(self):
        class Broken:
            def get_bytes(self, key):
                raise OSError("connection reset")

        reader = PublishedPanelSource(Broken(), label=BUCKET)
        with pytest.raises(MissingSourceError, match="connection reset"):
            reader.load_panel(end=DAY, lookback_days=LOOKBACK)

    def test_a_label_is_required(self, published_store):
        with pytest.raises(ValueError, match="label"):
            PublishedPanelSource(published_store, label="")


# ── through data.daily ────────────────────────────────────────────────────────


class TestThroughDataDaily:
    def test_the_published_reader_compiles_the_same_day_as_the_frame_source(
        self, tmp_path, source, reader
    ):
        symbols = source.symbols()
        got = compile_day(tmp_path / "published", reader, symbols)
        want = compile_day(tmp_path / "frames", source, symbols)

        pd.testing.assert_frame_equal(
            frame_from(got, PANEL_KEY),
            frame_from(want, PANEL_KEY),
            check_exact=True,
        )
        feature_keys = [k for k in got.list_keys("features/") if k.endswith("2026-08-28.parquet")]
        assert feature_keys
        for key in feature_keys:
            pd.testing.assert_frame_equal(
                frame_from(got, key),
                frame_from(want, key),
                rtol=1e-9,
                atol=0,
            )

    def test_the_coverage_record_names_the_artifact_that_was_read(self, tmp_path, source, reader):
        store = compile_day(tmp_path, reader, source.symbols())
        coverage = json.loads(store.get_bytes(COVERAGE_KEY))
        assert coverage["source"] == "published-panel"
        assert coverage["data_snapshot_id"] == reader.snapshot_id()
        provenance = coverage["source_provenance"]
        panel_path, manifest_path = published_artifact_paths(DAY)
        assert provenance["panel_path"] == panel_path
        assert provenance["manifest_path"] == manifest_path
        assert provenance["panel_sha256"] in coverage["data_snapshot_id"]
        assert provenance["producer_revision"] == REVISION

    def test_coverage_and_the_departed_guarantee_survive(self, tmp_path, frames, benchmark_frames):
        bucket = LocalStore(tmp_path / "bucket")
        publish(bucket, {**frames, **benchmark_frames}, retained={"OLDX": _retained_frame()})
        reader = PublishedPanelSource(bucket, label=BUCKET)
        symbols = sorted(frames) + sorted(benchmark_frames)
        store = compile_day(tmp_path / "run", reader, symbols)
        coverage = json.loads(store.get_bytes(COVERAGE_KEY))
        assert coverage["departed_tickers"] == ["OLDX"]
        assert coverage["departed_without_history"] == []
        assert coverage["coverage_ratio"] == 1.0

    def test_a_thin_publication_fails_the_run(self, tmp_path, frames, benchmark_frames):
        """A declared name the publication dropped is an outage, never a thinner panel."""
        bucket = LocalStore(tmp_path / "bucket")
        kept = {name: frames[name] for name in sorted(frames)[:10]}
        publish(bucket, {**kept, **benchmark_frames})
        reader = PublishedPanelSource(bucket, label=BUCKET)
        symbols = sorted(frames) + sorted(benchmark_frames)
        with pytest.raises(MissingSourceError, match="dropped"):
            compile_day(tmp_path / "run", reader, symbols)

    def test_a_corrupt_publication_fails_the_run_and_writes_no_panel(
        self, tmp_path, frames, benchmark_frames
    ):
        bucket = LocalStore(tmp_path / "bucket")
        publish(bucket, {**frames, **benchmark_frames}, mutate_manifest=wrong_hash)
        reader = PublishedPanelSource(bucket, label=BUCKET)
        with pytest.raises(MissingSourceError, match="SHA-256"):
            compile_day(tmp_path / "run", reader, sorted(frames))
        assert not LocalStore(tmp_path / "run").exists(PANEL_KEY)


# ── through the CLI handler ───────────────────────────────────────────────────


class TestThroughTheCliHandler:
    def _argv(self, root, symbols):
        return [
            "data.daily",
            "--date",
            DAY.isoformat(),
            "--store",
            str(root),
            "--run-mode",
            "replay",
            "--symbols",
            ",".join(symbols),
        ]

    def _wire(self, monkeypatch, bucket):
        monkeypatch.delenv("CRUCIBLE_STORE", raising=False)
        monkeypatch.setenv("CRUCIBLE_ARCTIC_BUCKET", BUCKET)
        monkeypatch.setattr(track_a, "_published_panel_store", lambda config: bucket)
        monkeypatch.setattr(
            track_a,
            "_point_in_time_source",
            lambda config: UnavailablePointInTimeSource(reason="synthetic fixture market"),
        )

    def test_the_handler_reads_the_published_panel(
        self, tmp_path, monkeypatch, published_store, source
    ):
        self._wire(monkeypatch, published_store)
        root = tmp_path / "run"
        main(self._argv(root, source.symbols()))
        run_store = LocalStore(root)
        coverage = json.loads(run_store.get_bytes(COVERAGE_KEY))
        assert coverage["source"] == "published-panel"
        assert coverage["data_snapshot_id"].startswith(f"published-panel:{BUCKET}:2026-08-28:")
        assert coverage["source_provenance"]["panel_sha256"]
        manifest = json.loads(run_store.get_bytes(manifest_key("data.daily", DAY.isoformat())))
        assert manifest["status"] == "ok"

    def test_a_corrupt_publication_fails_the_handler_and_never_falls_back(
        self, tmp_path, monkeypatch, frames, benchmark_frames, source
    ):
        bucket = LocalStore(tmp_path / "bucket")
        publish(bucket, {**frames, **benchmark_frames}, mutate_manifest=wrong_hash)
        self._wire(monkeypatch, bucket)
        root = tmp_path / "run"
        with pytest.raises(MissingSourceError, match="SHA-256"):
            main(self._argv(root, source.symbols()))
        assert not LocalStore(root).exists(PANEL_KEY)

    def test_an_unavailable_publication_fails_the_handler(self, tmp_path, monkeypatch, source):
        self._wire(monkeypatch, LocalStore(tmp_path / "empty"))
        with pytest.raises(MissingSourceError, match="not readable"):
            main(self._argv(tmp_path / "run", source.symbols()))

    def test_an_unset_bucket_refuses_by_name(self, tmp_path, monkeypatch, source):
        monkeypatch.delenv("CRUCIBLE_STORE", raising=False)
        monkeypatch.delenv("CRUCIBLE_ARCTIC_BUCKET", raising=False)
        monkeypatch.setattr(
            track_a,
            "_point_in_time_source",
            lambda config: UnavailablePointInTimeSource(reason="synthetic fixture market"),
        )
        with pytest.raises(SystemExit, match="CRUCIBLE_ARCTIC_BUCKET"):
            main(self._argv(tmp_path / "run", source.symbols()))

    @pytest.mark.parametrize("flag", [["--source", "arctic"], ["--arctic-library", "x"]])
    def test_data_daily_has_no_flag_that_selects_another_source(self, flag):
        build_parser().parse_args(["data.daily"])  # the job itself still parses
        with pytest.raises(SystemExit):
            build_parser().parse_args(["data.daily", *flag])

    def test_the_handlers_reachable_path_names_no_direct_arctic_reader(self):
        banned = {"_source", "ArcticPriceSource", "load_universe_ohlcv", "open_universe_lib"}
        seen: set[str] = set()
        for function in (track_a.handle_data_daily, track_a._data_daily_body):
            tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    seen.add(node.id)
                elif isinstance(node, ast.Attribute):
                    seen.add(node.attr)
        assert banned.isdisjoint(seen)
        assert "PublishedPanelSource" in seen
