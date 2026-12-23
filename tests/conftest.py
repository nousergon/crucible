"""Shared fixtures: a synthetic market that is a real panel, not a mock.

Every fixture here produces the SAME shapes production produces — NYSE
sessions from `krepis.trading_calendar`, the canonical panel columns, the
real `LocalStore` — so a test against them exercises the contract rather
than a parallel one built to pass.

The prices are seeded and deterministic. That is load-bearing twice over:
the replay gate asserts that grading the same date twice reproduces the same
verdict, and the control arms assert that a planted edge is visible. Neither
claim means anything against a market that moves between runs.
"""

from __future__ import annotations

import datetime as dt
import math
import random

import pytest

from crucible.alerts import MUTED_TOPIC_VAR, PAGES_TOPIC_VAR
from crucible.calendar import is_trading_day
from crucible.config import CLOUDTRAIL_ARCHIVE_VAR
from crucible.features import min_panel_trading_days
from crucible.gate import TRACKER_APP_SSM_PREFIX_VAR, TRACKER_TOKEN_VAR
from crucible.runmode import RUN_MODE_ENV, RUN_MODE_LIVE
from crucible.store import LocalStore

#: Enough sessions for the DEEPEST feature the catalogue declares, plus a
#: 21-session horizon plus the dates a ladder needs.
#:
#: DERIVED, not a literal. It was 320 with a comment reading "the 252-session
#: feature window" — the same false belief that made
#: `crucible.data.daily.DEFAULT_LOOKBACK_DAYS` 400 calendar days: 252 is the
#: deepest DECLARED `window_trading_days`, while
#: `residual_momentum_252d_skip21d_ratio` composes that window over a residual
#: return stream 61 sessions deep and needs 313. A fixture shorter than the
#: catalogue needs makes the deepest columns null everywhere, which is exactly
#: the production condition the suite must be able to tell apart from a
#: healthy one — so the fixture tracks the producer's own declaration rather
#: than a number somebody has to remember to raise.
SESSIONS = min_panel_trading_days() + 50


def sessions_ending(end: dt.date, count: int) -> list[dt.date]:
    """``count`` NYSE sessions ending at ``end``, ascending."""
    out: list[dt.date] = []
    day = end
    while len(out) < count:
        if is_trading_day(day):
            out.append(day)
        day -= dt.timedelta(days=1)
    return sorted(out)


def synthetic_frames(
    *,
    end: dt.date,
    n_tickers: int = 40,
    sessions: int = SESSIONS,
    seed: int = 20260901,
    names: list[str] | None = None,
) -> dict[str, object]:
    """A ``{ticker: OHLCV frame}`` mapping with a real, persistent cross-section.

    Each ticker gets its own drift, drawn once. That is what makes momentum
    a signal rather than noise: without persistent per-name drift, a
    momentum ranker is a random selector and the whole grading path would be
    tested against a market in which nothing is measurable.

    ``names``, when given, replaces the generated ``T000``... labels
    one-for-one (and overrides ``n_tickers`` with its own length) — used to
    synthesize a named symbol such as a slot's benchmark (`SPY`) with the
    same shape and history length as the rest of the cross-section.
    """
    import pandas as pd

    days = sessions_ending(end, sessions)
    rng = random.Random(seed)
    frames: dict[str, object] = {}
    tickers = names if names is not None else [f"T{i:03d}" for i in range(n_tickers)]
    for ticker in tickers:
        drift = rng.gauss(0.0004, 0.0009)
        vol = rng.uniform(0.008, 0.02)
        price = rng.uniform(20.0, 300.0)
        rows = []
        for day in days:
            step = drift + rng.gauss(0.0, vol)
            price = max(1.0, price * math.exp(step))
            volume = rng.uniform(3e5, 4e6)
            rows.append(
                {
                    "trading_day": day,
                    "ticker": ticker,
                    "open_raw": price * 0.998,
                    "high_raw": price * 1.006,
                    "low_raw": price * 0.994,
                    "close_raw": price,
                    "volume_raw": volume,
                }
            )
        frames[ticker] = pd.DataFrame(rows).set_index("trading_day")
    return frames


#: Every store file the real `data.daily` job wrote, per distinct input. See
#: :func:`seed_data_daily`.
_DATA_DAILY_SEEDS: dict[tuple, dict[str, bytes]] = {}

#: Environment variables that cannot change what `data.daily` writes, so they
#: stay out of the seed key: pytest renames the current test in one, and
#: `crucible.runner.run_job` OVERWRITES the other with its own run id at the
#: start of every job (it is left set afterwards, so it differs per test).
_SEED_KEY_IGNORED_ENV = frozenset({"PYTEST_CURRENT_TEST", "KREPIS_RUN_ID"})


def _frames_fingerprint(source) -> str:
    """A content hash of a `FramePriceSource`'s frames, so two sources that
    differ in any value, index, column or ticker never share a seed."""
    import hashlib

    import pandas as pd

    digest = hashlib.sha256()
    digest.update(f"{type(source).__qualname__}|{source.snapshot_id()}".encode())
    for ticker in sorted(source._frames):
        frame = source._frames[ticker]
        digest.update(f"|{ticker}|{list(frame.columns)}|".encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def seed_data_daily(store, source, days) -> None:
    """Compile `days`, in order, into an EMPTY `LocalStore` with the real job.

    Several grading suites seed every test the same way: the real
    `data.daily` job over the conftest market for the same seven sessions, and
    only then the produce/grade path each test is actually about. That seed
    was ~60% of each such test. It is still the real `run_job("data.daily",
    run_daily)` the first time a given input is seen in the session; every
    later call with an identical input writes back the exact bytes that run
    wrote, manifests included.

    "Identical" is the whole key: the frames' content hash, the snapshot, the
    days, and the process environment (minus `_SEED_KEY_IGNORED_ENV`), so
    a test that changes the market, the window or any setting the job reads
    from the environment gets a fresh real run. The store must be empty,
    because a job's output may depend on what the store already holds.
    """
    import os

    from crucible.data import run_daily
    from crucible.data.point_in_time import UnavailablePointInTimeSource
    from crucible.runner import run_job

    assert isinstance(store, LocalStore), "seed_data_daily replays files into a LocalStore"
    assert next(iter(store.list_keys()), None) is None, "seed_data_daily needs an empty store"
    environment = tuple(
        sorted((k, v) for k, v in os.environ.items() if k not in _SEED_KEY_IGNORED_ENV)
    )
    key = (_frames_fingerprint(source), tuple(days), environment)
    written = _DATA_DAILY_SEEDS.get(key)
    if written is None:
        for day in days:
            run_job(
                "data.daily",
                lambda c: run_daily(
                    c,
                    point_in_time=UnavailablePointInTimeSource(
                        reason="synthetic fixture market carries no fundamentals"
                    ),
                    source=source,
                    expected_symbols=source.symbols(),
                ),
                store=store,
                trading_day=day,
            )
        _DATA_DAILY_SEEDS[key] = {k: store.get_bytes(k) for k in store.list_keys()}
        return
    for k, payload in written.items():
        path = store.root / k
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


@pytest.fixture(autouse=True)
def declared_run_mode(monkeypatch):
    """Every test invocation declares itself LIVE, in one place.

    `run_manifest.v2` requires `run_mode` and `crucible.runmode` refuses to
    guess it, so a job invoked by a test has to declare one exactly as a
    workflow or an operator does. Declaring it here rather than at ~60 call
    sites keeps the requirement in a single readable statement — and it is a
    DECLARATION, not a default: `crucible.runmode.resolve_run_mode` still has
    none, and `tests/test_run_mode_contract.py` clears this variable to show
    the refusal firing, which is what proves the requirement is real.

    `monkeypatch.setenv` unwinds per test, so nothing leaks between them.
    """
    monkeypatch.setenv(RUN_MODE_ENV, RUN_MODE_LIVE)


@pytest.fixture(autouse=True)
def declared_topics(monkeypatch):
    """The account id and every topic name this suite used to carry as
    literals are gone (`alpha-engine-config-I10156`): this repo is public and
    `crucible.alerts.muted_topic`/`pages_topic` now RAISE unless their
    environment variable is set. These values are SYNTHETIC — they name no
    real AWS resource — and exist only so every test declares them exactly as
    a workflow or an operator would, in one place rather than at each call
    site. A test proving the raise-on-unset behaviour itself clears the
    relevant variable with `monkeypatch.delenv`, which unwinds this fixture's
    `setenv` for that one test only.

    `crucible.autonomy.machine_principals` is NOT declared here
    (`alpha-engine-config-I10307`, corrected 2026-09-09): it no longer reads
    an environment variable at all, having been the hand-kept-twin defect
    `alpha-engine-config-I10156` itself introduced. It derives the allowlist
    from a CloudFormation client instead, and `tests/test_autonomy.py`
    supplies a fake one per test rather than through this autouse fixture,
    since (unlike a topic name) the interesting cases are about WHAT the
    stack contains, not merely that a value is present.
    """
    monkeypatch.setenv(MUTED_TOPIC_VAR, "test-muted-topic")
    monkeypatch.setenv(PAGES_TOPIC_VAR, "test-pages-topic")


@pytest.fixture(autouse=True)
def declared_cloudtrail_archive(monkeypatch):
    """`CRUCIBLE_CLOUDTRAIL_ARCHIVE`, declared by default for the same reason
    :func:`declared_topics` declares the two topic names: a test that is not
    testing THIS variable should not have to know which reading needs it.

    Its reader is now `crucible.board._read_human_touch_count`, the standing
    autonomy row. It was `crucible.gate.GATE_REQUIRED_ENV["phase2"]` until
    2026-09-13, when Brian's ruling took `zero_human_mutating_calls` off the
    phase-2 exit gate and no registered gate read the archive any more, so the
    `crucible gate`/`crucible gate.close` startup refusal (`alpha-engine-
    config-I10492`) no longer covers it. An unset archive is now a red
    UNMEASURABLE row on the board rather than a refusal at the CLI.

    A SYNTHETIC value naming no real bucket, exactly like the topic names.
    Tests exercising the unset-archive behaviour itself already clear it with
    `monkeypatch.delenv("CRUCIBLE_CLOUDTRAIL_ARCHIVE", raising=False)`
    (`tests/test_gate_phases_2_5.py`, `tests/test_board_human_touch_count.py`)
    — that unwinds this fixture's `setenv` for that one test only, same as
    `declared_topics`.
    """
    monkeypatch.setenv(CLOUDTRAIL_ARCHIVE_VAR, "s3://test-cloudtrail-archive/trail")


class ActiveCostAllocationTag:
    """A Cost Explorer stand-in whose `system` key reads `Active`.

    The phase-0 tag clause reads Billing's activation state live
    (`alpha-engine-config-I10076` deliverable 4); a test that expects phase 0
    MET supplies this through `crucible.gate._ce_client`. The autouse fixture
    below makes the default REFUSE, so no test constructs a real client.
    """

    def list_cost_allocation_tags(self, **_request) -> dict:
        return {
            "CostAllocationTags": [
                {"TagKey": "system", "Status": "Active", "LastUpdatedDate": "2026-09-06T14:56:34Z"}
            ]
        }


@pytest.fixture(autouse=True)
def no_live_cost_explorer(monkeypatch):
    """No test reaches Cost Explorer by accident.

    Measured 2026-09-06: two phase-0 tests reached the real API through the
    laptop's default identity and read `AccessDeniedException` -- a suite
    whose result depends on the developer's AWS credentials is not a suite.
    `crucible.gate._ce_client` refuses here; a test that needs a reading
    patches it with `ActiveCostAllocationTag()` or its own stand-in.

    Also resets `crucible.cost`'s process-wide cache + call budget
    (`alpha-engine-config-I10389`) before AND after every test. Without this,
    the cache is a module-level singleton shared by the whole pytest
    process: a reading (or a budget-exhaustion trip) left behind by one test
    would silently short-circuit or fail the next test's Cost Explorer call,
    regardless of which fake client that test installs.
    """
    import crucible.cost as cost_module  # noqa: PLC0415 - local to the fixture
    import crucible.gate as gate_module  # noqa: PLC0415 - local to the fixture

    def _refuse():
        raise RuntimeError(
            "tests must not construct a real Cost Explorer client; patch "
            "crucible.gate._ce_client (tests/conftest.py::ActiveCostAllocationTag is "
            "the Active stand-in)"
        )

    cost_module.reset_default_cache()
    original = gate_module._ce_client
    monkeypatch.setattr(gate_module, "_ce_client", _refuse)
    try:
        # The real constructor, for the one test that asserts what it builds
        # (`tests/test_gate_lazy_clients.py`) without calling the API.
        yield original
    finally:
        cost_module.reset_default_cache()


@pytest.fixture(autouse=True)
def _reset_capability_classes_cache():
    """`crucible.llm._capability_classes` reads the registry now
    (`alpha-engine-config-I9971`: `krepis.router.registry_groups()`, in
    place of the fixed `TIER_GROUPS` dict it used to union), so its
    `lru_cache(maxsize=1)` is no longer registry-independent. Left
    uncleared, a stale cache entry from a PRECEDING test's registry file
    (or its absence) would silently answer `_require_capability_class` and
    `registry_preflight` for a DIFFERENT file's declared groups in every
    later test. Cleared before AND after every test — mirrors
    `no_live_cost_explorer`'s reset of `crucible.cost`'s own process-wide
    cache for the identical reason.
    """
    import crucible.llm as llm_module

    def _clear() -> None:
        # A test may itself have monkeypatched `_capability_classes` to a
        # plain lambda (`test_llm_router_route.py`,
        # `test_registry_preflight.py`); pytest's own `monkeypatch` fixture
        # restores the real function on ITS teardown, whose ordering
        # relative to this autouse fixture is not guaranteed, so the
        # attribute may be a bare callable with no `cache_clear` at either
        # boundary here.
        cache_clear = getattr(llm_module._capability_classes, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()

    _clear()
    try:
        yield
    finally:
        _clear()


@pytest.fixture(autouse=True)
def no_tracker_credential(monkeypatch):
    """No test reaches GitHub by accident.

    The tracker adapter (`crucible.gate.tracker_adapter`) is the one adapter in
    this package that talks to
    something other than the store, and it reads its credential from the
    environment. A developer whose shell exports a real token would otherwise
    have the suite post comments to `nousergon/alpha-engine-config` — the
    private tracker — on any test that files a closing record.

    Clearing it here makes the ABSENT case the default everywhere, which is
    also the case every surface must render honestly
    (`tests/test_phase_closing_record.py` grants it explicitly, per test, and
    substitutes the HTTP opener, so the adapter is exercised without a
    socket).
    """
    monkeypatch.delenv(TRACKER_TOKEN_VAR, raising=False)
    # And the App path: with the prefix unset the adapter never imports the
    # minting helper, so no test reaches SSM or GitHub's App endpoint either.
    monkeypatch.delenv(TRACKER_APP_SSM_PREFIX_VAR, raising=False)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path / "store")


@pytest.fixture
def cycle_date() -> dt.date:
    """A real NYSE session, well clear of a holiday, used as the cycle date."""
    return dt.date(2026, 8, 28)


@pytest.fixture
def frames(cycle_date):
    return synthetic_frames(end=cycle_date)


@pytest.fixture
def benchmark_frames(cycle_date):
    """Every slot's declared non-population benchmark (today: S's `SPY`), as
    its own synthetic OHLCV frame with the same shape and history length as
    the rest of the cross-section.

    `data.daily` now fetches every declared benchmark through the source
    alongside the declared universe (`alpha-engine-config-I10635`). Kept
    separate from the `frames` fixture on purpose: `frames` stays exactly
    the population a test declares as its universe (`sorted(frames)`), and
    the benchmark row is merged into a `FramePriceSource` explicitly wherever
    a test builds its own, exactly like production fetches it separately.
    """
    return benchmark_synthetic_frames(end=cycle_date)


def benchmark_synthetic_frames(*, end: dt.date) -> dict[str, object]:
    """The ONE constructor of every declared benchmark's synthetic frame.

    A plain function, not only a fixture, because `tests/acceptance` builds
    its own `FramePriceSource` from a module-level helper that cannot request
    a fixture. crucible-PR244 added the benchmark fetch to `run_daily` and
    merged SPY into this directory's `source` fixture only, so the acceptance
    suite's own source kept serving no SPY and four MET plan §2 clauses read
    UNMET on main for a day (alpha-engine-config-I10735). Every source that
    feeds `run_daily` merges this — never a second literal.
    """
    from crucible.slots import declared_benchmark_symbols

    return synthetic_frames(end=end, names=sorted(declared_benchmark_symbols()), seed=20260902)


@pytest.fixture
def source(frames, benchmark_frames):
    """A test exercising the benchmark-fetch failure path builds its own
    bare `FramePriceSource` instead of this fixture.
    """
    from crucible.data import FramePriceSource

    return FramePriceSource(
        {**frames, **benchmark_frames}, snapshot="frames:conftest-seed-20260901"
    )


@pytest.fixture
def strategy_dir(tmp_path):
    """A minimal strategy tree: three U arms that do not share a callable.

    Three because `min_active_arms` is 3 — a slot with fewer produces zero
    or one comparison, which is the `no_promotable_challenger` defect the
    engine's own config refuses.
    """
    root = tmp_path / "strategy"
    arms = root / "arms" / "u"
    arms.mkdir(parents=True)
    recipes = {
        "momentum_sleeve": ("momentum_sleeve", {"top_n": 8}),
        "tech_score_gate": ("tech_score_gate", {"top_n": 8}),
        "mom_12_1_sleeve": ("mom_12_1_sleeve", {"top_n": 8}),
    }
    for name, (ranker, params) in recipes.items():
        body = [
            f"name: {name}",
            "slot: u",
            f"ranker: {ranker}",
            "registered_at: '2026-06-01'",
            "params:",
        ]
        body += [f"  {k}: {v}" for k, v in params.items()]
        body.append(f"notes: fixture recipe for {name}")
        (arms / f"{name}.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")
    return root


# ──────────────────────────────────────────────────────────────────────────
# Track C fixtures (alpha-engine-config-I9757): a capturing alert transport
# and a fake S3.
#
# Both are real implementations of the contracts they stand in for, not mocks
# that agree with whatever the caller does. A test double that cannot fail the
# way the real thing fails proves nothing — the audit's central finding was a
# grading loop that ran for months while measuring nothing.
# ──────────────────────────────────────────────────────────────────────────

from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402


@dataclass
class CapturedPublish:
    """One call to the transport, recorded verbatim."""

    message: str
    kwargs: dict[str, Any]


@dataclass
class CapturingTransport:
    """Stands in for `krepis.alerts.publish` and counts what was delivered.

    §10.7 requires each scripted fault to produce *exactly one* page, so the
    count has to be observable. It also honours `dedup_key` the way krepis
    does — same key, one delivery — because a transport that delivered twice
    for one key would make the fault-injection assertions pass for the wrong
    reason.
    """

    calls: list[CapturedPublish] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    fail: bool = False

    def __call__(self, message: str, **kwargs: Any) -> Any:
        if self.fail:
            raise RuntimeError("transport unreachable")
        key = kwargs.get("dedup_key")
        if key is not None and key in self.seen:
            # `dedup_skipped=True` alongside `any_ok=True`, because that is
            # what krepis returns and because `crucible.alerts` now reads it
            # to decide whether the bus row may claim delivery. A stand-in
            # that reported a suppressed publish as delivered would make the
            # honesty test pass against a transport that never sent anything.
            return _Result(any_ok=True, destination="deduped", dedup_skipped=True)
        if key is not None:
            self.seen.add(key)
        self.calls.append(CapturedPublish(message, kwargs))
        return _Result(any_ok=True, destination="operator_chat")

    @property
    def pages(self) -> int:
        return len(self.calls)


@dataclass
class _Result:
    any_ok: bool
    destination: str
    #: krepis sets this on a publish its own dedup suppressed. `any_ok` stays
    #: True there — the call did not fail — so `any_ok` alone cannot tell a
    #: delivery from a suppression, and a bus row built on it claims delivery
    #: for a page that never left.
    dedup_skipped: bool = False


@pytest.fixture
def transport() -> CapturingTransport:
    return CapturingTransport()


class FakeS3:
    """An in-memory S3 with the three behaviours the store depends on.

    Pagination, the absent/unreadable distinction, and conditional PUT — the
    three things :class:`crucible.store.S3Store` exists to get right. A fake
    without them would let the store's pagination bug through, which is the
    `--limit N` class that once made a published report 7 of 9 false.
    """

    def __init__(self, page_size: int = 2) -> None:
        self.objects: dict[str, bytes] = {}
        self.page_size = page_size
        self.denied: set[str] = set()
        #: The SERVICE-set write time of each object, as `HeadObject` returns it
        #: in `LastModified`. Stamped by the fake from `now` on every put, never
        #: by the caller's payload, so a test controls it only the way the real
        #: service does — by when it writes (`alpha-engine-config-I10761`).
        self.last_modified: dict[str, dt.datetime] = {}
        self.now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC)

    # -- the boto3 surface the store uses -------------------------------
    def put_object(self, **kw: Any) -> dict[str, Any]:
        key, body = kw["Key"], kw["Body"]
        if "IfNoneMatch" in kw and key in self.objects:
            raise self._client_error("PreconditionFailed")
        if "IfMatch" in kw and self._etag(key) != kw["IfMatch"]:
            raise self._client_error("PreconditionFailed")
        self.objects[key] = body
        self.last_modified[key] = self.now()
        return {"ETag": f'"{self._etag(key)}"'}

    def get_object(self, **kw: Any) -> dict[str, Any]:
        key = kw["Key"]
        self._guard(key)
        if key not in self.objects:
            raise self._client_error("NoSuchKey")
        return {"Body": _Body(self.objects[key])}

    def head_object(self, **kw: Any) -> dict[str, Any]:
        key = kw["Key"]
        self._guard(key)
        if key not in self.objects:
            raise self._client_error("404")
        return {"ETag": f'"{self._etag(key)}"', "LastModified": self.last_modified[key]}

    def get_paginator(self, name: str) -> Any:
        assert name == "list_objects_v2"
        return _Paginator(self)

    def generate_presigned_url(self, operation: str, **kw: Any) -> str:
        """A URL shaped like a real presign, without a real signature.

        boto3 computes this offline from the credential it already holds, so
        the fake does the same: no object lookup, no network. The parameters
        are echoed into the query string so a test can assert WHICH key and
        WHICH lifetime were signed — a fake returning a constant would pass
        for a store that presigned the wrong object.
        """
        params = kw["Params"]
        return (
            f"https://{params['Bucket']}.s3.amazonaws.com/{params['Key']}"
            f"?op={operation}&X-Amz-Expires={kw['ExpiresIn']}&X-Amz-Signature=fake"
        )

    # -- helpers --------------------------------------------------------
    def _guard(self, key: str) -> None:
        if key in self.denied:
            raise self._client_error("AccessDenied")

    def _etag(self, key: str) -> str:
        import hashlib

        return hashlib.md5(self.objects.get(key, b""), usedforsecurity=False).hexdigest()

    @staticmethod
    def _client_error(code: str) -> Exception:
        from botocore.exceptions import ClientError

        return ClientError({"Error": {"Code": code}}, "op")


class _Body:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class _Paginator:
    def __init__(self, fake: FakeS3) -> None:
        self.fake = fake

    def paginate(self, **kw: Any) -> Any:
        prefix = kw.get("Prefix") or ""
        keys = sorted(k for k in self.fake.objects if k.startswith(prefix))
        size = self.fake.page_size
        for i in range(0, len(keys), size) or [0]:
            yield {"Contents": [{"Key": k} for k in keys[i : i + size]]}


@pytest.fixture
def fake_s3() -> FakeS3:
    return FakeS3()


@pytest.fixture(autouse=True)
def _declared_liquidity_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The liquidity gate has no default in this public tree
    (`crucible.features.compute.liquidity_floor_usd` raises without it), so the
    suite declares a synthetic one. Deliberately NOT the production value: a
    test that would still pass against the real number is a test that would
    also pass if the number leaked back into the tree.
    """
    monkeypatch.setenv("CRUCIBLE_LIQUIDITY_FLOOR_USD", "1000000")


@pytest.fixture(autouse=True, scope="session")
def _a_registry_resolves_in_ci(tmp_path_factory):
    """CI mirrors the box: a registry is ALWAYS resolvable.

    Since `alpha-engine-config-I9971`, `crucible.llm._capability_classes`
    enumerates the registry's own declared groups. On a box `registry_preflight`
    refuses the job before any call site asks for a class, so "no registry"
    never reaches a call. On the laptop the walk-up finds
    `alpha-engine-config/private-docs/`. In the public repo's CI neither holds,
    and every test that exercises a call site asking for `high` (the fault
    probes) would fail on membership — a difference between the suite and the
    box, not a property of the code. So when nothing resolves, this writes a
    registry declaring the real group set and points `LLM_MODEL_REGISTRY_PATH`
    at it for the session. Tests that assert the ABSENT case
    (`test_registry_preflight.py`, `test_llm_cap.py`) `delenv` the variable
    themselves and chdir to a tmp path, so they are unaffected.
    """
    import os

    import yaml
    from krepis.router import TIER_GROUPS, _find_registry

    if _find_registry() is not None:
        yield
        return
    groups = {}
    models = []
    for group in sorted(set(TIER_GROUPS.values()) | {"ultra", "chaos_probe"}):
        model_id = f"model-for-{group}"
        groups[group] = [model_id]
        models.append({"id": model_id, "reachable_from": ["ec2", "laptop"]})
    path = tmp_path_factory.mktemp("registry") / "LLM_MODEL_REGISTRY.yaml"
    path.write_text(yaml.safe_dump({"models": models, "model_groups": groups}), encoding="utf-8")
    os.environ["LLM_MODEL_REGISTRY_PATH"] = str(path)
    try:
        yield
    finally:
        os.environ.pop("LLM_MODEL_REGISTRY_PATH", None)


@pytest.fixture
def dispatcher(monkeypatch: pytest.MonkeyPatch):
    """The dispatcher function in production's shape, on Monday evening in New York."""
    from tests.support.dispatcher import Dispatcher, FakeAws

    return Dispatcher(FakeAws(dt.datetime(2026, 12, 21, 23, 15, tzinfo=dt.UTC)), monkeypatch)


@pytest.fixture
def box(tmp_path, dispatcher):
    """A machine that boots what `dispatcher` gave it."""
    from tests.support.dispatcher import Box

    return Box(tmp_path / "box", dispatcher.aws)
