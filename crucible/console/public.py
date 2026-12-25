"""The PUBLIC surface: one static render from v2 artifacts, with no alpha on it
(`alpha-engine-config-I10223`).

**A second render, not a flag on the operator console**, so the public boundary is a
**projection** and not a branch inside a renderer. No document is copied through: every field on
:class:`PublicPage` is built by name, so a field a producer adds reaches this page only when
someone writes the line for it.

**What it reads, and nothing else:**

* `gates/ladder.json`: the phase ladder, through :func:`crucible.console.render._read_ladder`, so
  the two surfaces agree on staleness.
* `board/current.json`: its `standing` rows only.
* `arena/{slot}/{trading_day}/arena_cycle.json`: the slots' arms and the cycle's verdict.
* `champions/{slot}/current.json`: who is serving.
* `report/{trading_day}/attribution.json`: the STATUS of each graded layer, never its value.
* the morning report's delivered headline, filtered (:func:`_read_headline`).

**Three things are structurally absent:**

1. **No figure with a magnitude**: no value, cost, score, ratio, return, p-value or n.
  `tests/test_console_public.py` plants a distinctive figure in every source and asserts that
  none reaches the output.
2. **No free-text `reason` or `detail` from a producer**, because such text often quotes the
  score. A static legend is shown instead, so a red row here says *what*, not *why*.
3. **No infrastructure identifier.** The evidence column is the artifact's own bucket-relative
  store key.

**Absence is rendered, never skipped**: a section that could not be read says so in red, with the
key named.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
from dataclasses import dataclass, field
from typing import TypeGuard, cast

from crucible.calendar import is_trading_day, resolve_trading_day
from crucible.console.render import STATUS_COLORS, _read_ladder, _state_class
from crucible.documents import read_store_document
from crucible.gate import LADDER_KEY
from crucible.keys import (
    BOARD_CURRENT_KEY,
    PUBLIC_JSON_KEY,
    PUBLIC_KEY,
    arena_cycle_key,
    attribution_key,
    champion_key,
    morning_report_key,
)
from crucible.manifest import manifest_prefix
from crucible.slots import SLOTS
from crucible.store import Store

__all__ = [
    "FORBIDDEN_SOURCE_FIELDS",
    "HEADLINE_JOB",
    "PUBLIC_JSON_KEY",
    "PUBLIC_KEY",
    "STANDING_SOURCE",
    "VERDICT_LEGEND",
    "PublicPage",
    "build_public_page",
    "render_public_html",
    "write_public_page",
]

#: Fields that must never reach the public surface even when they sit in a document it opens. A
#: REGISTER, not a scrubber: `tests/test_console_public.py` asserts that no name here is a key
#: anywhere in the published JSON.
#:
#: They are the graded figures and other magnitudes, producer free text that may quote one, and
#: infrastructure identifiers.
FORBIDDEN_SOURCE_FIELDS: frozenset[str] = frozenset(
    {
        "cost_usd",
        "detail",
        "excess_return",
        "ic",
        "log_location",
        "means_when_red",
        "metric",
        "n",
        "nav",
        "p_value",
        "pnl",
        "ratio",
        "reason",
        "release_sha",
        "returns",
        "run_id",
        "score",
        "sharpe",
        "source_path",
        "status_reason",
        "tracker_url",
        "unit",
        "value",
    }
)

#: The board source whose rows this page renders. The others are internal build state; `standing`
#: answers the public question, whether the system is running itself.
STANDING_SOURCE = "standing"

#: The component whose delivered message carries the headline.
HEADLINE_JOB = "report.morning"

#: What each `arena_cycle.decision.status` means, in this module's own words rather than the
#: producer's `reason`. :func:`_verdict_label` raises on a status that is not here.
VERDICT_LEGEND: dict[str, str] = {
    "decided": "a comparison ran and chose the serving arm",
    "held": "a comparison ran and the incumbent kept the pointer",
    "unmeasurable": "the cycle could not be scored; no arm was chosen",
    "unservable": "no arm cleared its serving preconditions",
    "bootstrap": "the slot's first cycle; there was no incumbent to beat",
}

#: How a verdict renders. `unmeasurable` and `unservable` are RED because nothing trustworthy was
#: produced; `held` and `bootstrap` are grey because a cycle ran and did not move the pointer.
VERDICT_STATE: dict[str, str] = {
    "decided": "HEALTHY",
    "held": "RUNNING",
    "bootstrap": "ARMED",
    "unmeasurable": "UNREPORTED",
    "unservable": "FAILED",
}

#: A headline line is dropped when it is a link line or the pending operator action. Matched on the
#: RAW line before tags are stripped, so an `<a href>` cannot survive.
_HEADLINE_DROP = re.compile(r"<a\s|https?://|^\s*pending operator action", re.IGNORECASE)

_TAG = re.compile(r"<[^>]+>")

#: A trading day used ONLY to ask `crucible.keys.morning_report_key` what it names the delivered
#: file, so the basename is not restated here.
_BASENAME_PROBE_DAY = "2026-01-02"

#: What `report.morning` calls the delivered message, derived not restated.
_MESSAGE_BASENAME = morning_report_key(_BASENAME_PROBE_DAY, _BASENAME_PROBE_DAY).rsplit("/", 1)[-1]

#: How many earlier sessions `_read_headline` looks back for the latest delivered headline. The page
#: is rendered before that morning's report is delivered, so its own trading day has none yet. One
#: trading week; further back is no longer "the latest report".
HEADLINE_LOOKBACK_SESSIONS = 5

#: Refused outright: anything that still looks like a URL after the drop filter and tag strip.
_URL = re.compile(r"https?://|www\.", re.IGNORECASE)


#: One projected row of the page: field name to a JSON scalar.
_Row = dict[str, object]


def _is_object(value: object) -> TypeGuard[dict[str, object]]:
    """A JSON object read from a stored document (string keys by construction)."""
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


@dataclass
class PublicPage:
    """Everything the public page shows, as data. Every field is a projection built by name, and
    `faults` is published so an unreadable section says so on the page.
    """

    trading_day: str
    generated_utc: str
    #: The filtered morning headline. Empty when it could not be read; ``headline_fault`` says why.
    headline: list[str] = field(default_factory=list)
    headline_fault: str | None = None
    #: The trading day the headline reports on. May be EARLIER than ``trading_day``
    #: (:data:`HEADLINE_LOOKBACK_SESSIONS`), and the page then says so. ``None`` when there is no
    #: headline.
    headline_trading_day: str | None = None
    #: One row per plan §6 phase: number, title, state, clauses met of total.
    phases: list[_Row] = field(default_factory=list)
    phase_ladder_fault: str | None = None
    #: One row per slot in `crucible.slots.SLOTS` order: the serving arm, the cycle's verdict, and
    #: how many arms were active and scored.
    slots: list[_Row] = field(default_factory=list)
    #: The `standing` rows of `board/current.json`: title, state, last read.
    slo: list[_Row] = field(default_factory=list)
    slo_fault: str | None = None
    #: One row per graded attribution layer: its name and its STATUS, never its value.
    integrity: list[_Row] = field(default_factory=list)
    integrity_fault: str | None = None
    #: `{"key": ..., "fault": ...}` for every artifact that could not be read, once per key.
    faults: list[dict[str, str]] = field(default_factory=list)

    def to_json(self) -> bytes:
        return json.dumps(self.__dict__, indent=2, sort_keys=True).encode("utf-8")


def _record(faults: list[dict[str, str]], key: str, fault: str) -> str:
    """Record ``fault`` against ``key`` once, and return it for a section field. The sentence always
    NAMES the key, because a section field is rendered away from the faults table.
    """
    named = fault if key in fault else f"{key}: {fault}"
    if not any(entry["key"] == key for entry in faults):
        faults.append({"key": key, "fault": named})
    return named


def _read_text(store: Store, key: str) -> tuple[str | None, str | None]:
    """``(text, None)`` or ``(None, why)`` for one store key holding plain text.

    The broad `except` is not a swallow: the returned sentence is published as ``headline_fault``
    and in ``faults``. `crucible.documents.read_document` does the same for JSON.
    """
    try:
        return store.get_bytes(key).decode("utf-8"), None
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed; see above
        return None, f"{key} could not be read: {type(exc).__name__}: {exc}"


def _sessions_back_from(trading_day: str, count: int) -> list[str]:
    """``trading_day`` then the ``count`` sessions before it, newest first."""
    day = dt.date.fromisoformat(trading_day)
    days = [trading_day]
    while len(days) <= count:
        day -= dt.timedelta(days=1)
        if is_trading_day(day):
            days.append(day.isoformat())
    return days


def _read_headline(store: Store, trading_day: str) -> tuple[list[str], str | None, str | None]:
    """The latest delivered morning headline, filtered, or why there is none: ``(lines, fault,
    reported_trading_day)``.

    The delivered message is written for the operator and carries private links and instructions.
    Whole LINES are dropped before tags are stripped (:data:`_HEADLINE_DROP`); if anything that
    looks like a URL survives, the headline is refused and the fault says so.

    The file is found by listing the job's prefix, because a report is delivered on a CALENDAR
    morning against a TRADING day. When the page's own day has none, the latest EARLIER session's
    is used and its day returned. A listing that FAILS stops the walk: showing an older report
    would hide that the newer one could not be read.
    """
    sessions = _sessions_back_from(trading_day, HEADLINE_LOOKBACK_SESSIONS)
    candidates: list[str] = []
    reported: str | None = None
    for session in sessions:
        prefix = manifest_prefix(HEADLINE_JOB, session)
        try:
            candidates = sorted(
                k for k in store.list_keys(prefix) if k.rsplit("/", 1)[-1] == _MESSAGE_BASENAME
            )
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed; see below
            # Not a swallow: `headline_fault` and the published `faults` name the prefix and the
            # cause.
            return [], f"{prefix} could not be listed: {type(exc).__name__}: {exc}", None
        if candidates:
            reported = session
            break
    if not candidates or reported is None:
        return (
            [],
            (
                f"no morning headline under {manifest_prefix(HEADLINE_JOB, trading_day)} or "
                f"the {HEADLINE_LOOKBACK_SESSIONS} sessions before it — `crucible report.morning` "
                "has delivered nothing for this trading week."
            ),
            None,
        )
    key = candidates[-1]
    raw, fault = _read_text(store, key)
    if raw is None:
        return [], fault or f"{key} could not be read", None
    kept: list[str] = []
    for line in raw.splitlines():
        if not line.strip() or _HEADLINE_DROP.search(line):
            continue
        kept.append(html.unescape(_TAG.sub("", line)).strip())
    if any(_URL.search(line) for line in kept):
        return (
            [],
            (
                f"{key} still carries a URL after the public filter ran. The headline is "
                "withheld rather than partially published — a link on this page would reach "
                "the private tracker."
            ),
            None,
        )
    if not kept:
        return (
            [],
            f"{key} carries no publishable line once links and operator actions are dropped.",
            None,
        )
    return kept, None, reported


def _phase_rows(ladder: dict[str, object]) -> list[_Row]:
    """The ladder's phases, projected by name. `detail` and `tracker_url` are deliberately
    absent.
    """
    rows: list[_Row] = []
    for phase in cast("list[object]", ladder.get("phases", [])):
        if not _is_object(phase):
            continue
        rows.append(
            {
                "number": phase.get("number"),
                "title": phase.get("title"),
                "state": phase.get("state"),
                "clauses_met": phase.get("clauses_met"),
                "clauses_total": phase.get("clauses_total"),
                "artifact": LADDER_KEY,
            }
        )
    return rows


def _verdict_label(status: object) -> str:
    """:data:`VERDICT_LEGEND`'s sentence for ``status``, refusing an unknown one: a blank cell would
    read as "nothing happened".
    """
    if status not in VERDICT_LEGEND:
        raise KeyError(
            f"arena decision status {status!r} has no entry in VERDICT_LEGEND, so the "
            "public page has no declared wording for it — add one before it can render."
        )
    return VERDICT_LEGEND[cast(str, status)]


def _slot_rows(store: Store, trading_day: str, faults: list[dict[str, str]]) -> list[_Row]:
    """One row per slot: who serves it, and what this cycle decided.

    The pointer and the cycle are read independently, because each can be absent without the
    other.
    """
    rows: list[_Row] = []
    for slot in SLOTS:
        cycle_key = arena_cycle_key(slot, trading_day)
        row: _Row = {
            "slot": slot,
            "serving_arm": None,
            "serving_as_of": None,
            "verdict": None,
            "verdict_state": "UNREPORTED",
            "verdict_means": None,
            "moved": None,
            "active_arms": None,
            "scored_arms": None,
            "artifact": cycle_key,
            "fault": None,
        }
        pointer_key = champion_key(slot)
        pointer = read_store_document(store, pointer_key)
        if pointer.problem is not None:
            row["fault"] = _record(faults, pointer_key, f"{pointer_key}: {pointer.problem}")
        elif pointer.document is not None:
            # Projected field by field: the pointer also carries infrastructure provenance.
            row["serving_arm"] = pointer.document.get("arm_id")
            row["serving_as_of"] = pointer.document.get("as_of")
        cycle = read_store_document(store, cycle_key)
        if cycle.problem is not None:
            row["fault"] = _record(faults, cycle_key, f"{cycle_key}: {cycle.problem}")
        elif cycle.document is not None:
            decision = cycle.document.get("decision")
            if not _is_object(decision):
                row["fault"] = _record(
                    faults,
                    cycle_key,
                    f"{cycle_key} carries no `decision` object — the cycle exists and does "
                    "not say what it decided, which is not the same as having decided "
                    "nothing.",
                )
            else:
                status = decision.get("status")
                row["verdict"] = status
                row["verdict_means"] = _verdict_label(status)
                row["verdict_state"] = VERDICT_STATE[cast(str, status)]
                row["moved"] = decision.get("moved")
            active: object = cycle.document.get("active_arms")
            scored: object = cycle.document.get("scored_arms")
            row["active_arms"] = len(active) if _is_list(active) else None
            row["scored_arms"] = len(scored) if _is_list(scored) else None
        rows.append(row)
    return rows


def _slo_rows(store: Store, faults: list[dict[str, str]]) -> tuple[list[_Row], str | None]:
    """The board's `standing` rows, projected to title, state, last read and artifact key. `detail`
    and `means_when_red` are operator free text and are left out.
    """
    read = read_store_document(store, BOARD_CURRENT_KEY)
    if read.absent:
        return [], _record(
            faults,
            BOARD_CURRENT_KEY,
            f"{BOARD_CURRENT_KEY} is absent — `crucible board` has published nothing.",
        )
    problem = read.require("rows", list)
    if problem is not None:
        return [], _record(faults, BOARD_CURRENT_KEY, problem)
    assert read.document is not None  # `require` returned None, so it read
    rows: list[_Row] = [
        {
            "id": row.get("id"),
            "title": row.get("title"),
            "state": row.get("state"),
            "last_read": row.get("last_read"),
            "artifact": BOARD_CURRENT_KEY,
        }
        for row in cast("list[object]", read.document["rows"])
        if _is_object(row) and row.get("source") == STANDING_SOURCE
    ]
    if not rows:
        # Honestly empty, and said so: this is a board older than the standing rows.
        return [], _record(
            faults,
            BOARD_CURRENT_KEY,
            f"{BOARD_CURRENT_KEY} carries no `{STANDING_SOURCE}` rows — this board predates "
            "the standing-SLO source, so no standing obligation is being rendered.",
        )
    return rows, None


def _integrity_rows(
    store: Store, trading_day: str, faults: list[dict[str, str]]
) -> tuple[list[_Row], str | None]:
    """Each graded layer's NAME and STATUS from the attribution artifact, never its `value` or
    `unit`. The status is about the instrument; the magnitude is the experiment's result.
    """
    key = attribution_key(trading_day)
    read = read_store_document(store, key)
    if read.absent:
        return [], _record(
            faults,
            key,
            f"{key} is absent — no report card has been graded for this trading day.",
        )
    problem = read.require("rows", list)
    if problem is not None:
        return [], _record(faults, key, problem)
    assert read.document is not None  # `require` returned None, so it read
    return [
        {"layer": row.get("name"), "status": row.get("status")}
        for row in cast("list[object]", read.document["rows"])
        if _is_object(row)
    ], None


def build_public_page(store: Store, *, now: dt.datetime | None = None) -> PublicPage:
    """Assemble the public page from the store. Reads artifacts; computes no state."""
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    trading_day = resolve_trading_day(moment)
    day = trading_day.isoformat()
    faults: list[dict[str, str]] = []

    ladder, ladder_fault = _read_ladder(store, trading_day)
    if ladder_fault is not None:
        _record(faults, LADDER_KEY, ladder_fault)
    headline, headline_fault, headline_day = _read_headline(store, day)
    if headline_fault is not None:
        _record(faults, manifest_prefix(HEADLINE_JOB, day), headline_fault)
    slo, slo_fault = _slo_rows(store, faults)
    integrity, integrity_fault = _integrity_rows(store, day, faults)

    return PublicPage(
        trading_day=day,
        generated_utc=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        headline=headline,
        headline_fault=headline_fault,
        headline_trading_day=headline_day,
        phases=_phase_rows(ladder),
        phase_ladder_fault=ladder_fault,
        slots=_slot_rows(store, day, faults),
        slo=slo,
        slo_fault=slo_fault,
        integrity=integrity,
        integrity_fault=integrity_fault,
        faults=faults,
    )


_STYLE = (
    """
:root { color-scheme: light dark; --fg:#111; --bg:#fff; --muted:#666; --line:#ddd; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8e8e8; --bg:#111; --muted:#999; --line:#333; }
}
body { font: 15px/1.6 ui-sans-serif, system-ui, sans-serif; color: var(--fg);
       background: var(--bg); margin: 0 auto; padding: 24px; max-width: 60rem; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 15px; margin: 28px 0 8px; }
.sub { color: var(--muted); margin: 0 0 16px; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { font-weight: 600; white-space: nowrap; }
code { font: 12px ui-monospace, monospace; }
.note { color: var(--muted); max-width: 68ch; }
.state { font-weight: 600; white-space: nowrap; }
pre.headline { font: 13px/1.5 ui-monospace, monospace; white-space: pre-wrap;
               border-left: 3px solid var(--line); padding: 8px 12px; margin: 0; }
"""
    + "\n".join(f".s-{name} {{ color: {color}; }}" for name, color in STATUS_COLORS.items())
    + """
.empty { color: var(--muted); font-style: italic; }
"""
)

#: The page's own statement of what it is and what it leaves out. Rendered, so a reader knows that
#: alpha is absent ON PURPOSE.
_PREAMBLE = (
    "Crucible is an experiment harness. It runs concurrent experiments across four "
    "slots — universe, research, model and strategy — and grades each one against its "
    "own benchmark on a trading-day axis. This page reports whether the harness is "
    "running, what it decided, and whether its own measurements are sound. It does not "
    "publish any experiment's performance: no return, no alpha, no score. Those are the "
    "experiments' results and they are not a public claim."
)


def _e(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _fault_note(fault: str | None) -> str:
    """An UNREPORTED paragraph naming the cause, in the page's own red."""
    return (
        f'<p class="note {_state_class("UNREPORTED")}">{_e(fault)}</p>'
        if fault
        else '<p class="empty">Nothing to report.</p>'
    )


def render_public_html(page: PublicPage) -> str:
    """One page, no JavaScript, no polling, no third-party request."""
    parts = [
        "<title>Crucible — experiment harness</title>",
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<style>{_STYLE}</style>",
        "<h1>Crucible</h1>",
        f'<p class="sub">Trading day <code>{_e(page.trading_day)}</code> · rendered '
        f"<code>{_e(page.generated_utc)}</code></p>",
        f'<p class="note">{_e(_PREAMBLE)}</p>',
        "<h2>Morning report</h2>",
    ]
    if page.headline:
        if page.headline_trading_day and page.headline_trading_day != page.trading_day:
            parts.append(
                f'<p class="note">The latest delivered report, for trading day '
                f"<code>{_e(page.headline_trading_day)}</code>. The report for "
                f"<code>{_e(page.trading_day)}</code> had not been delivered when this "
                "page was rendered.</p>"
            )
        parts.append(f'<pre class="headline">{_e(chr(10).join(page.headline))}</pre>')
    else:
        parts.append(_fault_note(page.headline_fault))

    parts.append("<h2>Build ladder</h2>")
    if page.phases:
        parts.append(
            '<div class="wrap"><table><thead><tr><th>Phase</th><th>Title</th>'
            "<th>State</th><th>Clauses met</th><th>Evidence</th>"
            "</tr></thead><tbody>"
        )
        for row in page.phases:
            met, total = row["clauses_met"], row["clauses_total"]
            fraction = "—" if met is None or total is None else f"{met}/{total}"
            parts.append(
                "<tr>"
                f"<td>{_e(row['number'])}</td>"
                f"<td>{_e(row['title'])}</td>"
                f'<td class="state {_state_class(row["state"])}">{_e(row["state"])}</td>'
                f"<td>{_e(fraction)}</td>"
                f"<td><code>{_e(row['artifact'])}</code></td>"
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    else:
        parts.append(_fault_note(page.phase_ladder_fault))

    parts.append("<h2>Slots</h2>")
    parts.append(
        '<div class="wrap"><table><thead><tr><th>Slot</th><th>Serving arm</th>'
        "<th>Since</th><th>Verdict</th><th>Pointer moved</th><th>Arms active</th>"
        "<th>Arms scored</th><th>Evidence</th></tr></thead><tbody>"
    )
    for row in page.slots:
        moved = "—" if row["moved"] is None else ("yes" if row["moved"] else "no")
        verdict = row["verdict"] or "no cycle"
        parts.append(
            "<tr>"
            f"<td><code>{_e(row['slot'])}</code></td>"
            f"<td><code>{_e(row['serving_arm'] or '—')}</code></td>"
            f"<td>{_e(row['serving_as_of'] or '—')}</td>"
            f'<td class="state {_state_class(row["verdict_state"])}" '
            f'title="{_e(row["verdict_means"] or "")}">{_e(verdict)}</td>'
            f"<td>{_e(moved)}</td>"
            f"<td>{_e('—' if row['active_arms'] is None else row['active_arms'])}</td>"
            f"<td>{_e('—' if row['scored_arms'] is None else row['scored_arms'])}</td>"
            f"<td><code>{_e(row['artifact'])}</code></td>"
            "</tr>"
        )
    parts.append("</tbody></table></div>")
    parts.append(
        '<p class="note">'
        + _e(" · ".join(f"{name}: {meaning}" for name, meaning in sorted(VERDICT_LEGEND.items())))
        + "</p>"
    )

    parts.append("<h2>Standing obligations</h2>")
    if page.slo:
        parts.append(
            '<div class="wrap"><table><thead><tr><th>Obligation</th><th>State</th>'
            "<th>Last read</th><th>Evidence</th></tr></thead><tbody>"
        )
        for row in page.slo:
            parts.append(
                "<tr>"
                f"<td>{_e(row['title'])}</td>"
                f'<td class="state {_state_class(row["state"])}">{_e(row["state"])}</td>'
                f"<td>{_e(row['last_read'] or '—')}</td>"
                f"<td><code>{_e(row['artifact'])}</code></td>"
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    else:
        parts.append(_fault_note(page.slo_fault))

    parts.append("<h2>Measurement integrity</h2>")
    parts.append(
        '<p class="note">Whether each layer of the report card was graded at all, and '
        "whether the grade breached its declared objective. The graded values are the "
        "experiments' results and are not published here.</p>"
    )
    if page.integrity:
        parts.append(
            '<div class="wrap"><table><thead><tr><th>Layer</th><th>Status</th></tr></thead><tbody>'
        )
        for row in page.integrity:
            parts.append(
                "<tr>"
                f"<td><code>{_e(row['layer'])}</code></td>"
                f'<td class="state {_state_class(row["status"])}">{_e(row["status"])}</td>'
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    else:
        parts.append(_fault_note(page.integrity_fault))

    if page.faults:
        parts.append("<h2>Artifacts this page could not read</h2>")
        parts.append(
            '<div class="wrap"><table><thead><tr><th>Artifact</th><th>Why</th></tr></thead><tbody>'
        )
        for entry in page.faults:
            parts.append(
                "<tr>"
                f"<td><code>{_e(entry['key'])}</code></td>"
                f'<td class="note">{_e(entry["fault"])}</td>'
                "</tr>"
            )
        parts.append("</tbody></table></div>")

    parts.append(
        f'<p class="note">The machine-readable twin of this page is '
        f"<code>{_e(PUBLIC_JSON_KEY)}</code>, served at the same path with "
        "<code>.json</code>.</p>"
    )
    return "\n".join(parts)


def write_public_page(store: Store, page: PublicPage) -> tuple[str, ...]:
    """Write the public HTML and its JSON twin. Returns the keys. The JSON is for automated readers
    (`console-policy` §3.8).
    """
    store.put_bytes(PUBLIC_KEY, render_public_html(page).encode("utf-8"))
    store.put_bytes(PUBLIC_JSON_KEY, page.to_json())
    return PUBLIC_KEY, PUBLIC_JSON_KEY
