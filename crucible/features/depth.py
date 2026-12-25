"""Three readings of the live feature layer: is it the deepest one in the store
(`alpha-engine-config-I10498`), did its columns measure anything (`-I10693`), and which source
compiled it (`-I10733`).

**Depth.** The layer is content-addressed: `feature_version()` hashes the catalogue, so a
catalogue edit writes to a NEW `features/{version}/` prefix. If the code moves on while the
backfill stays behind, every reader sees a nearly empty layer that looks as if it was never
built. This compares the live version's session count with the deepest one present.

**Completeness.** Depth counts objects and never looks inside. A column can be null for every
ticker on every session of the deepest layer, so sampled sessions are graded per column on the
fraction of null rows.

**A dead band before a DECLARED SOURCE BOUNDARY is not a defect**
(`crucible.features.boundaries`): some inputs did not exist yet. RED is reserved for a column
dead at or after every boundary that could cover it; a boundary band reads GREEN and is STATED in
the detail.

An ordinary outcome never raises. A genuine read failure propagates, and `crucible.board` renders
it `UNMEASURABLE`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

from crucible.documents import UnreadableDocumentError, read_store_document
from crucible.features.boundaries import DECLARED_SOURCE_BOUNDARIES, explain_dead_columns
from crucible.features.compute import catalog_column_depths, read_features
from crucible.features.registry import feature_names, feature_version
from crucible.keys import coverage_key, features_key, features_prefix
from crucible.store import Store

__all__ = [
    "DECLARED_SOURCE_BOUNDARIES",
    "FEATURES_PREFIX",
    "PARQUET_SUFFIX",
    "NULL_RATIO_CEILING",
    "FeatureLayerDepthReading",
    "FeatureLayerCompletenessReading",
    "check_feature_layer_depth",
    "sample_sessions",
    "sample_coverage_sentence",
    "COMPLETENESS_SAMPLE_SIZE",
    "check_feature_layer_completeness",
    "count_session_objects_by_version",
    "FeatureLayerProvenanceReading",
    "check_feature_layer_provenance",
    "PROVENANCE_SAMPLE_SIZE",
]

#: Where every version is filed: `features/{version}/{trading_day}.parquet`, plus a `registry.json`
#: per version.
FEATURES_PREFIX = "features/"

#: The extension that names a session. `registry.json` sits beside them and must never be counted as
#: one.
PARQUET_SUFFIX = ".parquet"

DepthState = Literal["RED", "GREEN"]


@dataclass(frozen=True)
class FeatureLayerDepthReading:
    """The result of one comparison. `state` is the verdict; every other field is the evidence for
    it.
    """

    state: DepthState
    detail: str
    live_version: str
    live_count: int
    deepest_version: str | None
    deepest_count: int
    counts: dict[str, int] = field(default_factory=dict)


def count_session_objects_by_version(
    store: Store, *, prefix: str = FEATURES_PREFIX
) -> dict[str, int]:
    """`{version: session object count}` for every version prefix present. A version not in the
    store is absent from the dict, never mapped to `0`.
    """
    counts: dict[str, int] = {}
    for key in store.list_keys(prefix):
        rest = key[len(prefix) :] if key.startswith(prefix) else key
        parts = rest.split("/", 1)
        if len(parts) != 2:
            continue
        version, filename = parts
        if not filename.endswith(PARQUET_SUFFIX):
            continue
        counts[version] = counts.get(version, 0) + 1
    return counts


def check_feature_layer_depth(
    store: Store, *, live_version: str | None = None
) -> FeatureLayerDepthReading:
    """RED when the live version's prefix is absent or shallower than the deepest version present;
    GREEN otherwise.

    ``live_version`` defaults to `feature_version()`. Pass a value only for a fixture or a
    replay.
    """
    version = live_version if live_version is not None else feature_version()
    counts = count_session_objects_by_version(store)

    if not counts:
        return FeatureLayerDepthReading(
            state="RED",
            detail=(
                f"no feature layer prefix exists under {FEATURES_PREFIX!r} at all — the "
                f"live feature_version() {version!r} names a prefix that was never built"
            ),
            live_version=version,
            live_count=0,
            deepest_version=None,
            deepest_count=0,
            counts=counts,
        )

    deepest_version, deepest_count = max(counts.items(), key=lambda kv: kv[1])
    live_count = counts.get(version, 0)

    if version not in counts:
        return FeatureLayerDepthReading(
            state="RED",
            detail=(
                f"the live feature_version() {version!r} names a prefix absent from the "
                f"store entirely; the deepest version present is {deepest_version!r} with "
                f"{deepest_count} session object(s) — a catalog edit moved the "
                "content-addressed hash and left a built backfill unreachable at its old "
                "prefix"
            ),
            live_version=version,
            live_count=0,
            deepest_version=deepest_version,
            deepest_count=deepest_count,
            counts=counts,
        )

    if live_count < deepest_count:
        return FeatureLayerDepthReading(
            state="RED",
            detail=(
                f"the live feature_version() {version!r} holds {live_count} session "
                f"object(s), fewer than {deepest_version!r}'s {deepest_count} — every "
                "reader resolves feature_version() first, so the system sees the "
                f"shallower {live_count}-session layer regardless of what the deeper "
                "backfill contains"
            ),
            live_version=version,
            live_count=live_count,
            deepest_version=deepest_version,
            deepest_count=deepest_count,
            counts=counts,
        )

    return FeatureLayerDepthReading(
        state="GREEN",
        detail=(
            f"the live feature_version() {version!r} holds {live_count} session "
            f"object(s), at least as many as any other version present (deepest: "
            f"{deepest_version!r} with {deepest_count})"
        ),
        live_version=version,
        live_count=live_count,
        deepest_version=deepest_version,
        deepest_count=deepest_count,
        counts=counts,
    )


#: The null ratio on one session at or above which a catalogue column is RED. Applied to every
#: column, never through a list of "expected null" names. Tickers younger than a column's depth are
#: far below it (0.44% measured).
NULL_RATIO_CEILING = 0.5


#: Sessions sampled across the live version, always including the newest and oldest. Reading ONLY
#: the newest once missed a null band of about 50 sessions (`alpha-engine-config-I10733`). Over a
#: layer of about 1,180 sessions, any band of 31 or more is certain to be sampled, and the reading
#: STATES its coverage.
COMPLETENESS_SAMPLE_SIZE = 40


@dataclass(frozen=True)
class FeatureLayerCompletenessReading:
    """The result of one column-completeness comparison over a sample of the live version's
    sessions.

    `null_ratios` and `session` come from the WORST sampled session, or the newest when
    everything is clean. `sessions_read` and `sessions_total` make the sample visible.

    `dead_sessions` are the DEFECT sessions: a dead column no declared boundary explains.
    `boundary_sessions` are those whose every dead column IS explained.
    """

    state: DepthState
    detail: str
    live_version: str
    session: str | None
    null_ratios: dict[str, float] = field(default_factory=dict)
    dead_columns: tuple[str, ...] = field(default_factory=tuple)
    sessions_read: tuple[str, ...] = field(default_factory=tuple)
    sessions_total: int = 0
    dead_sessions: tuple[str, ...] = field(default_factory=tuple)
    boundary_sessions: tuple[str, ...] = field(default_factory=tuple)


def sample_sessions(sessions: list[str], size: int = COMPLETENESS_SAMPLE_SIZE) -> list[str]:
    """`size` sessions spread evenly across `sessions`, newest and oldest included, in order and
    without duplicates.

    Even rather than random, so two runs over an unchanged layer agree and any band longer than
    the stride is hit.
    """
    if size <= 0:
        raise ValueError(f"sample size must be positive; got {size}")
    if len(sessions) <= size:
        return list(sessions)
    step = (len(sessions) - 1) / (size - 1)
    picked = {round(i * step) for i in range(size)}
    picked.add(0)
    picked.add(len(sessions) - 1)
    return [sessions[i] for i in sorted(picked)]


def sample_coverage_sentence(sessions: list[str], sampled: list[str]) -> str:
    """The one sentence every sampled reading ends with: how much of the layer was read, and the
    longest band the sample could miss. DERIVED from the sample taken, because `len // size`
    would understate the gap.
    """
    positions = {session_name: index for index, session_name in enumerate(sessions)}
    picked_positions = [positions[candidate] for candidate in sampled]
    widest_gap = max(
        (b - a for a, b in zip(picked_positions, picked_positions[1:], strict=False)),
        default=1,
    )
    return (
        f"{len(sampled)} of {len(sessions)} session(s) sampled evenly across the layer "
        f"({sampled[0]}..{sampled[-1]}); any contiguous band of {widest_gap} session(s) "
        "or more is sampled, a shorter one can sit between two samples unseen"
    )


def check_feature_layer_completeness(
    store: Store, *, live_version: str | None = None
) -> FeatureLayerCompletenessReading:
    """RED when any catalogue column is null on at least :data:`NULL_RATIO_CEILING` of the rows of
    ANY sampled session of the live version; GREEN otherwise.

    Reads a listing plus at most :data:`COMPLETENESS_SAMPLE_SIZE` session parquets.
    """
    version = live_version if live_version is not None else feature_version()
    prefix = features_prefix(version)
    sessions = sorted(
        key[len(prefix) : -len(PARQUET_SUFFIX)]
        for key in store.list_keys(prefix)
        if key.endswith(PARQUET_SUFFIX)
    )

    if not sessions:
        return FeatureLayerCompletenessReading(
            state="RED",
            detail=(
                f"no session parquet exists under {prefix!r} — the live "
                f"feature_version() {version!r} has never been built, so no column's "
                "completeness can be read"
            ),
            live_version=version,
            session=None,
        )

    sampled = sample_sessions(sessions)
    depths = catalog_column_depths()
    catalogue = feature_names()

    empty_sessions: list[str] = []
    #: (session, null ratios, UNEXPLAINED dead columns, row count, all dead columns)
    per_session: list[tuple[str, dict[str, float], tuple[str, ...], int, tuple[str, ...]]] = []
    for candidate in sampled:
        frame = read_features(store.get_bytes(features_key(version, candidate)))
        if len(frame) == 0:
            empty_sessions.append(candidate)
            continue
        columns = [c for c in catalogue if c in frame.columns]
        ratios = {col: float(frame[col].isna().mean()) for col in columns}
        dead = tuple(sorted(col for col, ratio in ratios.items() if ratio >= NULL_RATIO_CEILING))
        # A dead column BEFORE its group's declared boundary is not a defect; only what is left
        # unexplained may turn this RED. A session at or after every boundary keeps every dead
        # column.
        unexplained, _explained, _applied = explain_dead_columns(candidate, dead)
        per_session.append((candidate, ratios, unexplained, len(frame), dead))

    if empty_sessions:
        # A session with no tickers measured nothing, and has no column ratios to weigh.
        return FeatureLayerCompletenessReading(
            state="RED",
            detail=(
                f"{len(empty_sessions)} sampled session parquet(s) under {prefix!r} hold "
                f"zero rows: {', '.join(empty_sessions[:4])} — a session with no tickers "
                "measured nothing"
            ),
            live_version=version,
            session=empty_sessions[0],
            sessions_read=tuple(sampled),
            sessions_total=len(sessions),
        )

    coverage = sample_coverage_sentence(sessions, sampled)

    # Dead ONLY before a declared boundary: not a defect, but always stated.
    boundary_sessions = tuple(
        reading[0] for reading in per_session if reading[4] and not reading[2]
    )
    boundary_note = ""
    if boundary_sessions:
        declared = "; ".join(
            f"{b.group} from {b.first_measurable_session.isoformat()}"
            for b in DECLARED_SOURCE_BOUNDARIES
        )
        boundary_note = (
            f" {len(boundary_sessions)} sampled session(s) are dead ONLY before a declared "
            f"source boundary ({declared}) and are boundaries, not defects: "
            f"{', '.join(boundary_sessions[:6])} — see crucible.features.boundaries, where "
            "each carries its derivation and what would deepen it."
        )

    dead_readings = [reading for reading in per_session if reading[2]]
    if dead_readings:
        # The WORST DEFECT session is reported. Boundary sessions are excluded, or the earliest one,
        # with every source-derived column dead, would always win and hide a real hole.
        worst_session, null_ratios, dead_columns, row_count, _all_dead = max(
            dead_readings, key=lambda reading: (len(reading[2]), max(reading[1].values()))
        )
        named = ", ".join(
            f"{col!r} (declared depth {depths.get(col, 'unknown')} session(s))"
            for col in dead_columns
        )
        dead_sessions = tuple(reading[0] for reading in dead_readings)
        detail = (
            f"{features_key(version, worst_session)!r}: catalogue column(s) null on >= "
            f"{NULL_RATIO_CEILING:.0%} of {row_count} row(s) of session {worst_session}, "
            f"with no declared source boundary to explain them: "
            f"{named} — a column that looks computed and measured nothing for most of "
            "the universe, the avg_volume_20d/residual_momentum class. "
            "catalog_column_depths() explains an ordinary null for one ticker younger "
            "than a column's declared depth; it never explains every ticker null at once. "
            f"{len(dead_sessions)} of the sampled session(s) read dead past a boundary: "
            f"{', '.join(dead_sessions[:6])}.{boundary_note} {coverage}"
        )
        return FeatureLayerCompletenessReading(
            state="RED",
            detail=detail,
            live_version=version,
            session=worst_session,
            null_ratios=null_ratios,
            dead_columns=dead_columns,
            sessions_read=tuple(sampled),
            sessions_total=len(sessions),
            dead_sessions=dead_sessions,
            boundary_sessions=boundary_sessions,
        )

    newest_session, null_ratios, _, row_count, _all_dead = per_session[-1]
    worst_col, worst_ratio, worst_where = None, 0.0, newest_session
    for candidate, ratios, _unexplained, _rows, _dead in per_session:
        if not ratios:
            continue
        col, ratio = max(ratios.items(), key=lambda kv: kv[1])
        if ratio >= worst_ratio:
            worst_col, worst_ratio, worst_where = col, ratio, candidate
    detail = (
        f"no catalogue column is null on >= {NULL_RATIO_CEILING:.0%} of rows on any "
        f"sampled session of {version!r}; worst null ratio {worst_ratio:.2%} on "
        f"{worst_col!r} (session {worst_where}).{boundary_note} {coverage}"
    )
    return FeatureLayerCompletenessReading(
        state="GREEN",
        detail=detail,
        live_version=version,
        session=newest_session,
        null_ratios=null_ratios,
        dead_columns=(),
        sessions_read=tuple(sampled),
        sessions_total=len(sessions),
        boundary_sessions=boundary_sessions,
    )


#: The same number as :data:`COMPLETENESS_SAMPLE_SIZE`, so both readings of the layer carry the same
#: coverage guarantee.
PROVENANCE_SAMPLE_SIZE = COMPLETENESS_SAMPLE_SIZE


@dataclass(frozen=True)
class FeatureLayerProvenanceReading:
    """Which point-in-time source or sources compiled the live feature layer.

    `sources` maps each source to the sampled sessions that carry it. `missing` is the sampled
    sessions with no coverage record: unobserved, never folded into green.
    """

    state: DepthState
    detail: str
    live_version: str
    expected_source: str
    sources: dict[str, tuple[str, ...]] = field(default_factory=dict)
    missing: tuple[str, ...] = field(default_factory=tuple)
    unreadable: tuple[str, ...] = field(default_factory=tuple)
    sessions_read: tuple[str, ...] = field(default_factory=tuple)
    sessions_total: int = 0


def check_feature_layer_provenance(
    store: Store,
    *,
    live_version: str | None = None,
    expected_source: str | None = None,
) -> FeatureLayerProvenanceReading:
    """RED when the live feature layer was not compiled, end to end, by the one production
    point-in-time source; GREEN when every sampled session names it.

    Depth and completeness cannot see this: a session compiled from a shallower source is a
    well-formed parquet that is only wrong beside its neighbours. `data/{day}/coverage.json`
    records each session's source.

    `expected_source` defaults to
    :data:`crucible.data.point_in_time.PRODUCTION_FUNDAMENTALS_SOURCE`. An ABSENT coverage record
    is a fact about that session, reported as `missing`; a read failure propagates.
    """
    from crucible.data.point_in_time import (  # noqa: PLC0415 - avoids an import cycle
        PRODUCTION_FUNDAMENTALS_SOURCE,
    )

    wanted = expected_source if expected_source is not None else PRODUCTION_FUNDAMENTALS_SOURCE
    version = live_version if live_version is not None else feature_version()
    prefix = features_prefix(version)
    sessions = sorted(
        key[len(prefix) : -len(PARQUET_SUFFIX)]
        for key in store.list_keys(prefix)
        if key.endswith(PARQUET_SUFFIX)
    )

    if not sessions:
        return FeatureLayerProvenanceReading(
            state="RED",
            detail=(
                f"no session parquet exists under {prefix!r} — the live "
                f"feature_version() {version!r} has never been built, so no session's "
                "point-in-time provenance can be read"
            ),
            live_version=version,
            expected_source=wanted,
            sessions_total=0,
        )

    read = sample_sessions(sessions, PROVENANCE_SAMPLE_SIZE)
    found: dict[str, list[str]] = {}
    missing: list[str] = []
    unreadable: list[str] = []
    for day in read:
        key = coverage_key(day)
        # ABSENT and UNREADABLE are facts about the session; an ACCESS problem is about us, so it is
        # raised.
        outcome = read_store_document(store, key)
        if outcome.absent:
            missing.append(day)
            continue
        if outcome.problem is not None:
            if outcome.access_problem:
                raise UnreadableDocumentError(outcome.problem)
            unreadable.append(day)
            continue
        record = outcome.document or {}
        point_in_time = cast("dict[str, object]", record.get("point_in_time") or {})
        source = point_in_time.get("source")
        found.setdefault(str(source), []).append(day)

    sources = {name: tuple(days) for name, days in sorted(found.items())}
    sampled = sample_coverage_sentence(sessions, read)

    wrong = {name: days for name, days in sources.items() if name != wanted}
    if wrong or missing or unreadable:
        parts: list[str] = []
        for name, days in sorted(wrong.items()):
            parts.append(
                f"{len(days)} sampled session(s) were compiled by {name!r} "
                f"(e.g. {', '.join(days[:6])})"
            )
        if unreadable:
            parts.append(
                f"{len(unreadable)} sampled session(s) carry a coverage record that "
                f"could not be parsed, so what compiled them cannot be read "
                f"(e.g. {', '.join(unreadable[:6])})"
            )
        if missing:
            parts.append(
                f"{len(missing)} sampled session(s) carry no "
                f"{coverage_key('{day}')!r} record at all, so what compiled them cannot "
                f"be read (e.g. {', '.join(missing[:6])})"
            )
        return FeatureLayerProvenanceReading(
            state="RED",
            detail=(
                f"the live feature_version() {version!r} was not compiled end to end by "
                f"the production point-in-time source {wanted!r}: "
                + "; ".join(parts)
                + ". A session compiled by a shallower source is a well-formed parquet "
                "with plausible columns — neither the depth nor the completeness reading "
                "can see it, because it is only wrong relative to its neighbours. " + sampled
            ),
            live_version=version,
            expected_source=wanted,
            sources=sources,
            missing=tuple(missing),
            unreadable=tuple(unreadable),
            sessions_read=tuple(read),
            sessions_total=len(sessions),
        )

    return FeatureLayerProvenanceReading(
        state="GREEN",
        detail=(
            f"every sampled session of the live feature_version() {version!r} was "
            f"compiled by the production point-in-time source {wanted!r}. " + sampled
        ),
        live_version=version,
        expected_source=wanted,
        sources=sources,
        sessions_read=tuple(read),
        sessions_total=len(sessions),
    )
