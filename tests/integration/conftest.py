"""Fixtures for the integration tier, which uses real S3 and real ArcticDB. See README.md here.

Each external dependency comes from a required environment variable; a missing one raises, so
nothing can fall back to production. Pull requests only collect this directory (`addopts`
ignores it); `integration-nightly.yml` is the only workflow that runs it.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import pytest

from crucible.calendar import is_trading_day
from crucible.features import min_panel_trading_days
from crucible.required import require_env
from crucible.slots import attribution_factor_symbols, declared_benchmark_symbols
from crucible.slots.grading import DEFAULT_HORIZON_TRADING_DAYS
from crucible.store import Store, open_store

__all__ = [
    "INTEGRATION_TRADING_DAY",
    "SETTLED_TRADING_DAY",
    "integration_seed_trading_days",
]

#: A fixed date, never the wall clock. The trading calendar re-checks it at collection.
INTEGRATION_TRADING_DAY = "2026-09-08"

assert is_trading_day(dt.date.fromisoformat(INTEGRATION_TRADING_DAY)), (
    f"INTEGRATION_TRADING_DAY={INTEGRATION_TRADING_DAY!r} is not a real NYSE trading day "
    "per crucible.calendar — every key this tier writes binds to it (plan §4.12), so a "
    "non-trading literal would fail every job's own refusal rather than this assertion."
)

#: Exactly `DEFAULT_HORIZON_TRADING_DAYS` (21) sessions after `INTEGRATION_TRADING_DAY`.
#: Grading scores only settled shadows, so with a single day it would score nothing, forever.
#: A second day runs the real producers again instead of planting hand-written shadow history.
SETTLED_TRADING_DAY = "2026-10-07"

assert is_trading_day(dt.date.fromisoformat(SETTLED_TRADING_DAY)), (
    f"SETTLED_TRADING_DAY={SETTLED_TRADING_DAY!r} is not a real NYSE trading day per "
    "crucible.calendar — every key this tier writes binds to it (plan §4.12)."
)


#: Spare sessions above the feature catalogue's minimum. A seed at exactly the minimum would fail
#: as soon as either this or the producer's own lookback margin moved by one session.
_SEED_DEPTH_MARGIN_TRADING_DAYS = 20


def integration_seed_trading_days() -> int:
    """Sessions of price history seeded before `INTEGRATION_TRADING_DAY`.

    Derived from the function the producer's `PanelDepthError` guard uses, plus a margin, so the
    seed cannot fall behind when the catalogue's deepest column changes.
    """
    return min_panel_trading_days() + _SEED_DEPTH_MARGIN_TRADING_DAYS


def _sessions_between(start: dt.date, end: dt.date) -> int:
    """Count NYSE sessions after ``start`` up to and including ``end``.

    Walks day by day as `integration_arctic_symbols` does, so the two cannot disagree.
    """
    count = 0
    day = start
    while day < end:
        day += dt.timedelta(days=1)
        if is_trading_day(day):
            count += 1
    return count


assert (
    _sessions_between(
        dt.date.fromisoformat(INTEGRATION_TRADING_DAY), dt.date.fromisoformat(SETTLED_TRADING_DAY)
    )
    == DEFAULT_HORIZON_TRADING_DAYS
), (
    f"SETTLED_TRADING_DAY={SETTLED_TRADING_DAY!r} is not exactly "
    f"{DEFAULT_HORIZON_TRADING_DAYS} NYSE sessions after INTEGRATION_TRADING_DAY="
    f"{INTEGRATION_TRADING_DAY!r} — a shadow produced on the earlier day would not "
    "settle by the later one, and `experiment.grade` would legitimately score zero "
    "cuts against it, same as with only one fixed day."
)

#: The universe this tier seeds and grades: synthetic tickers. The arm recipes in `strategy_dir`
#: are sized from it.
#:
#: Sixteen names, because a recipe whose `top_n` equals the universe makes the planted and null
#: controls pick the same set, and grading refuses the cycle.
#:
#: Append only. The store outlives a run and `experiment.grade` settles old shadows later, so
#: dropping a ticker leaves every shadow that names it impossible to settle.
INTEGRATION_UNIVERSE_SYMBOLS: tuple[str, ...] = ("INTGA", "INTGB", "INTGC") + tuple(
    f"INTG{i:02d}" for i in range(13)
)

#: How many names each fixture recipe selects. Must be smaller than the universe, and no more than
#: the settled names `control_selection` can draw from.
INTEGRATION_ARM_TOP_N = 4

assert 0 < INTEGRATION_ARM_TOP_N < len(INTEGRATION_UNIVERSE_SYMBOLS), (
    f"INTEGRATION_ARM_TOP_N={INTEGRATION_ARM_TOP_N} is not a strict selection from a "
    f"universe of {len(INTEGRATION_UNIVERSE_SYMBOLS)} — the planted and null controls "
    "would pick the same names and every graded cycle would read as a broken grader."
)

#: The production ArcticDB library names this tier must never use. Imported, so a library added
#: to `nousergon_lib.arcticdb` is covered too.
try:
    from nousergon_lib.arcticdb import MACRO_LIB, PRELIMINARY_LIB, UNIVERSE_LIB

    _PRODUCTION_ARCTIC_LIBRARIES = frozenset({UNIVERSE_LIB, MACRO_LIB, PRELIMINARY_LIB})
except ImportError:
    # The `arcticdb` extra may be missing here, and the collision guard still needs the names.
    # This copy must match what `nousergon_lib.arcticdb` declares.
    _PRODUCTION_ARCTIC_LIBRARIES = frozenset({"universe", "macro", "preliminary"})


@pytest.fixture(scope="session")
def integration_store_uri() -> str:
    """The dedicated S3 prefix this tier writes under.

    Refused without an `integration` path segment: infrastructure names may not appear as
    literals here, so the guard cannot compare against the production prefix.
    """
    uri = require_env(
        "CRUCIBLE_INTEGRATION_STORE_URI",
        refusing_to="run the integration tier against a guessed or production store",
    )
    segments = uri.replace("s3://", "").strip("/").split("/")
    assert "integration" in segments, (
        f"CRUCIBLE_INTEGRATION_STORE_URI={uri!r} carries no 'integration' path segment — "
        "this tier refuses to write anywhere that is not visibly a dedicated prefix, per "
        "the hard constraint 'never the production artifact prefixes'."
    )
    return uri


@pytest.fixture(scope="session")
def integration_store(integration_store_uri: str) -> Store:
    return open_store(integration_store_uri)


@pytest.fixture(scope="session")
def integration_arctic_bucket() -> str:
    return require_env(
        "CRUCIBLE_INTEGRATION_ARCTIC_BUCKET",
        refusing_to="open an ArcticDB connection with a guessed or production bucket",
    )


@pytest.fixture(scope="session")
def integration_arctic_library(integration_arctic_bucket: str) -> str:
    """This tier's own library name, never one of the names reserved for production reads."""
    name = require_env(
        "CRUCIBLE_INTEGRATION_ARCTIC_LIBRARY",
        refusing_to="write ArcticDB test rows with a guessed or production library name",
    )
    assert name not in _PRODUCTION_ARCTIC_LIBRARIES, (
        f"CRUCIBLE_INTEGRATION_ARCTIC_LIBRARY={name!r} collides with a production ArcticDB "
        f"library name ({sorted(_PRODUCTION_ARCTIC_LIBRARIES)}) — this tier must never "
        "write into the library the real jobs read from."
    )
    return name


@pytest.fixture(scope="session")
def arctic_library(integration_arctic_bucket: str, integration_arctic_library: str) -> Any:
    """A real, dedicated ArcticDB library.

    Opened directly, because the `nousergon_lib.arcticdb` helpers are fixed to the production
    library names. `create_if_missing=True` matches their cold start.
    """
    from nousergon_lib.arcticdb import open_arctic

    arctic = open_arctic(integration_arctic_bucket)
    return arctic.get_library(integration_arctic_library, create_if_missing=True)


@pytest.fixture(scope="session")
def integration_pages_topic() -> str:
    return require_env(
        "CRUCIBLE_INTEGRATION_PAGES_TOPIC",
        refusing_to="let alerts.sweep/heartbeat publish to a guessed or production topic",
    )


@pytest.fixture(scope="session")
def integration_muted_topic() -> str:
    return require_env(
        "CRUCIBLE_INTEGRATION_MUTED_TOPIC",
        refusing_to="read the old-alerts-muted clause against a guessed or production topic",
    )


def _dedicated_topic_arn(name: str) -> str:
    """The ARN of a dedicated topic known by name.

    This tier's identity may not list topics or stacks, so the ARN is built from the caller's own
    account and region. `crucible.alerts.topic_arn` then refuses it unless its last segment
    equals the declared topic name, so it cannot resolve to a production topic.
    """
    import boto3  # noqa: PLC0415 - lazy, one call site

    session = boto3.session.Session()
    region = (session.region_name or os.environ.get("AWS_REGION") or "").strip()
    if not region:
        raise RuntimeError(
            "no AWS region is configured, so the dedicated SNS topic ARNs cannot be "
            "composed. Set AWS_REGION (integration-nightly.yml declares it) rather than "
            "letting a default region decide which account's topic a page reaches."
        )
    account = session.client("sts").get_caller_identity()["Account"]
    return f"arn:aws:sns:{region}:{account}:{name}"


@pytest.fixture(scope="session")
def dedicated_topic_arns(integration_pages_topic: str, integration_muted_topic: str) -> dict:
    """Both topic ARNs, resolved once per session so the tier makes one `sts:GetCallerIdentity`
    call.
    """
    return {
        "CRUCIBLE_PAGES_TOPIC_ARN": _dedicated_topic_arn(integration_pages_topic),
        "CRUCIBLE_MUTED_TOPIC_ARN": _dedicated_topic_arn(integration_muted_topic),
    }


@pytest.fixture(autouse=True)
def _dedicated_topic_env(
    integration_pages_topic: str,
    integration_muted_topic: str,
    dedicated_topic_arns: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point every job a test runs at the dedicated topics, by name and by ARN.

    Must stay function-scoped: `tests/conftest.py::declared_topics` sets synthetic names for
    every test, and a session-scoped fixture would run first and be silently overwritten. The
    ARNs are needed too, because publishing requires them and checks each against its name.
    """
    monkeypatch.setenv("CRUCIBLE_PAGES_TOPIC", integration_pages_topic)
    monkeypatch.setenv("CRUCIBLE_MUTED_TOPIC", integration_muted_topic)
    for variable, arn in dedicated_topic_arns.items():
        monkeypatch.setenv(variable, arn)


#: Read at import, because `tests/conftest.py::no_tracker_credential` deletes these variables before
#: every test. That is right for the unit suite, but this tier posts a real `report.morning` to a
#: dedicated tracker repository.
_WORKFLOW_TRACKER_ENV = {
    name: os.environ.get(name)
    for name in ("CRUCIBLE_TRACKER_APP_SSM_PREFIX", "CRUCIBLE_TRACKER_TOKEN")
}


@pytest.fixture(autouse=True)
def _real_alert_delivery_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let this tier's publishes actually leave the process.

    `krepis.alerts.publish` suppresses every channel under pytest unless
    `ALPHA_ENGINE_ALLOW_TEST_ALERTS` is set. With it suppressed, `test_report_morning` fails and
    `test_alerts_sweep` and `test_heartbeat` pass without delivering anything. It is safe here
    because every destination is dedicated and notifies nobody.

    `NOUSERGON_ALLOW_TEST_EVENTS` stays unset: fleet events have only a production queue.
    """
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")


@pytest.fixture(autouse=True)
def _tracker_credential_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the tracker credential that the root conftest removes.

    Takes only what the workflow exported, so an unset prefix still fails loudly.
    """
    for name, value in _WORKFLOW_TRACKER_ENV.items():
        if value:
            monkeypatch.setenv(name, value)


#: Where `report.morning` delivers in this tier. An issue always lives in some repository, so
#: synthetic content goes to this public one and stays out of the private production tracker.
#: `console_only` is a real `publish()` that writes a named artifact and sends nothing to Telegram;
#: a dry run would skip the send and prove nothing.
CRUCIBLE_MORNING_TRACKER_REPO = "nousergon/crucible"
CRUCIBLE_MORNING_TELEGRAM_DESTINATION = "console_only"


@pytest.fixture(scope="session", autouse=True)
def _morning_destination_env() -> None:
    os.environ["CRUCIBLE_MORNING_TRACKER_REPO"] = CRUCIBLE_MORNING_TRACKER_REPO
    os.environ["CRUCIBLE_MORNING_TELEGRAM_DESTINATION"] = CRUCIBLE_MORNING_TELEGRAM_DESTINATION


@pytest.fixture(scope="session", autouse=True)
def _arctic_bucket_env(integration_arctic_bucket: str) -> None:
    """Set `CRUCIBLE_ARCTIC_BUCKET`, since the CLI has no bucket flag.

    The bucket is not what isolates this tier; the library is. Every case that reads ArcticDB
    must therefore also pass `--arctic-library`.
    """
    os.environ["CRUCIBLE_ARCTIC_BUCKET"] = integration_arctic_bucket


@pytest.fixture(scope="session", autouse=True)
def _declared_universe_env(
    integration_arctic_symbols: list[str], tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Point `CRUCIBLE_UNIVERSE_URI` at a local document naming this tier's symbols.

    `weekly` needs it: its stages carry no `--symbols`, so `data.weekly` would refuse with
    `UndeclaredUniverseError`. Local paths and `s3://` URIs go through the same loader.
    """
    document = tmp_path_factory.mktemp("integration-universe") / "constituents.json"
    document.write_text(
        json.dumps({"tickers": list(integration_arctic_symbols)}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.environ["CRUCIBLE_UNIVERSE_URI"] = str(document)


@pytest.fixture(scope="session")
def integration_arctic_symbols(arctic_library: Any, strategy_dir: Path) -> list[str]:
    """Write synthetic OHLCV rows into the dedicated library and return the universe's symbols.

    Rows use the raw Open/High/Low/Close/Volume shape `ArcticPriceSource.load_panel` expects, not
    the normalized panel shape of the unit suite's `synthetic_frames`. History is deep enough for
    the deepest feature column and runs through `SETTLED_TRADING_DAY` as one random walk, so a
    shadow from `INTEGRATION_TRADING_DAY` settles against the same price series. Removed after
    the session.

    Also writes the benchmark and attribution symbols `data.daily` reads beyond the universe,
    taken from the producer's own functions. They are not returned, because they are not part of
    the declared universe.
    """
    import math
    import random

    import pandas as pd

    symbols = list(INTEGRATION_UNIVERSE_SYMBOLS)
    extra_symbols = sorted(
        (declared_benchmark_symbols() | attribution_factor_symbols(strategy_dir=strategy_dir))
        - set(symbols)
    )
    seeded_symbols = symbols + extra_symbols
    anchor = dt.date.fromisoformat(INTEGRATION_TRADING_DAY)
    settled = dt.date.fromisoformat(SETTLED_TRADING_DAY)
    days: list[dt.date] = []
    day = anchor
    while len(days) < integration_seed_trading_days():
        if is_trading_day(day):
            days.append(day)
        day -= dt.timedelta(days=1)
    days.sort()
    # Forward tail through the settled day. `anchor` is already the last element above.
    day = anchor
    while day < settled:
        day += dt.timedelta(days=1)
        if is_trading_day(day):
            days.append(day)

    rng = random.Random(20260908)
    for symbol in seeded_symbols:
        # Drift and volatility are drawn once per symbol. Without a lasting drift a momentum ranker
        # is a random selector, and grading would find nothing to measure.
        drift = rng.gauss(0.0004, 0.0009)
        vol = rng.uniform(0.008, 0.02)
        price = rng.uniform(20.0, 200.0)
        rows = []
        for _day in days:
            price = max(1.0, price * math.exp(rng.gauss(drift, vol)))
            rows.append(
                {
                    "Open": price * 0.998,
                    "High": price * 1.005,
                    "Low": price * 0.995,
                    "Close": price,
                    "Volume": rng.uniform(3e5, 4e6),
                }
            )
        frame = pd.DataFrame(rows, index=pd.DatetimeIndex(days))
        arctic_library.write(symbol, frame)
    yield symbols
    for symbol in seeded_symbols:
        if arctic_library.has_symbol(symbol):
            arctic_library.delete(symbol)


@pytest.fixture(scope="session")
def strategy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three U-slot arms that do not share a ranking callable.

    Mirrors `tests/conftest.py::strategy_dir`. Three because `min_active_arms` is 3.
    """
    root = tmp_path_factory.mktemp("integration-strategy") / "strategy"
    arms = root / "arms" / "u"
    arms.mkdir(parents=True)
    # Not the unit suite's 8, which is sized for its 40-name universe: grading refuses to draw more
    # names than have settled.
    top_n = INTEGRATION_ARM_TOP_N
    recipes = {
        "momentum_sleeve": ("momentum_sleeve", {"top_n": top_n}),
        "tech_score_gate": ("tech_score_gate", {"top_n": top_n}),
        "mom_12_1_sleeve": ("mom_12_1_sleeve", {"top_n": top_n}),
    }
    for name, (ranker, params) in recipes.items():
        body = [
            f"name: {name}",
            "slot: u",
            f"ranker: {ranker}",
            f"registered_at: '{INTEGRATION_TRADING_DAY}'",
            "params:",
        ]
        body += [f"  {k}: {v}" for k, v in params.items()]
        body.append(f"notes: integration-tier fixture recipe for {name}")
        (arms / f"{name}.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")
    return root


@pytest.fixture(scope="session", autouse=True)
def seeded_strategy_tree(integration_store: Store, strategy_dir: Path) -> list[str]:
    """Publish this tier's arm recipes into the dedicated store.

    `experiment.run`, `experiment.grade` and `promote` pass no `--strategy-dir`, as in
    production, so they read recipes from the store. The bytes are `strategy_dir`'s own files, so
    the checkout and store cases use the same arms.

    Not removed afterwards: the next run overwrites every key, and this tier's identity has no
    delete permission on the store.
    """
    from crucible.keys import strategy_arm_key

    names: list[str] = []
    for path in sorted((strategy_dir / "arms" / "u").glob("*.yaml")):
        integration_store.put_bytes(strategy_arm_key("u", path.stem), path.read_bytes())
        names.append(path.stem)
    assert names, (
        "the strategy_dir fixture wrote no U-slot recipes, so this fixture seeded an "
        "empty strategy tree — every store-branch arm load would still refuse."
    )
    return names


@pytest.fixture(scope="session")
def compiled_week_panels(
    integration_store_uri: str,
    integration_arctic_library: str,
    integration_arctic_symbols: list[str],
) -> list[str]:
    """Compile every other session of `INTEGRATION_TRADING_DAY`'s week.

    `data.weekly` compiles only its own day and refuses unless the rest of the week already has
    panels. This runs the real `data.daily` for each, as production does. The sessions come from
    `week_sessions`, the function the job checks against.
    """
    from crucible.cli import main as cli_main
    from crucible.data.weekly import week_sessions

    anchor = dt.date.fromisoformat(INTEGRATION_TRADING_DAY)
    compiled: list[str] = []
    for session in week_sessions(anchor):
        if session == anchor:
            continue
        cli_main(
            [
                "data.daily",
                "--store",
                integration_store_uri,
                "--arctic-library",
                integration_arctic_library,
                "--symbols",
                ",".join(integration_arctic_symbols),
                "--run-mode",
                "live",
                "--date",
                session.isoformat(),
            ]
        )
        compiled.append(session.isoformat())
    return compiled
