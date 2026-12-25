"""`crucible report.morning`: the 6am PT accountability report (`alpha-engine-config-I9896`).

**It reads and reports; it never renders the board and never runs a job.** The board
comes from `board.yml`. A surface that made the artifacts it reports on could satisfy its
own reading.

**It is not a page.** Plan §4.6 admits two page conditions, absence and failure. This goes
out on Telegram only, with `severity="info"`, and never touches an SNS pages topic.

One delivery makes three documents (`alpha-engine-config-I10123`):

- :func:`render_full_update`, everything there is to say, as a comment on one rolling
  issue in the tracker, with a copy filed as `update.md`;
- :func:`render_history_body`, that issue's body: one row per trading day, newest first;
- :func:`render_message`, the short Telegram headline that links to both and to the board.

The comment is posted before the headline is rendered, because the headline carries its
link. A failed post or a failed delivery raises, so the run reads `failed`.

No PR, commit or findings counts and no progress prose: the acceptance count is the only
progress figure (§12 rule 3). A stale board is announced in the first line of both the
update and the headline, never at the bottom.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeGuard, cast
from zoneinfo import ZoneInfo

from nousergon_lib.gates import report
from nousergon_lib.gates.report import UndeliveredError, wire_length

from crucible.calendar import previous_trading_day
from crucible.console.classify import not_yet_due
from crucible.documents import load_store_document, read_document, read_listed_document
from crucible.gate import LADDER_KEY, PHASES, tracker_adapter
from crucible.keys import (
    BOARD_CURRENT_KEY,
    BOARD_HTML_KEY,
    acceptance_reading_key,
    board_key,
    manifest_key,
    manifest_prefix,
    morning_history_row_key,
    morning_report_key,
    morning_trigger_key,
    morning_update_key,
    parse_acceptance_reading,
    parse_weekly_backstop_exhausted_key,
    runs_prefix,
    weekly_backstop_prefix,
)
from crucible.required import optional_env
from crucible.store import PRESIGN_MAX_S, LocalStore, S3Store, Store, open_store

__all__ = [
    "ACCEPTANCE_NOT_ON_ANY_ARTIFACT",
    "ACCEPTANCE_UNREADABLE",
    "BOARD_URL_CAVEAT",
    "BOARD_URL_EXPIRES_S",
    "BOARD_URL_UNAVAILABLE",
    "BOARD_URL_UNREADABLE",
    "CLAUSE_SEPARATOR",
    "FORBIDDEN_PROGRESS_TOKENS",
    "BOARD_JOB",
    "DELIVERY_CRON_UTC",
    "DELIVERY_CRON_UTC_HOUR",
    "DELIVERY_SEVERITY",
    "DELIVERY_SOURCE",
    "DELIVERY_TZ",
    "HEADLINE_BOARD_IN_UPDATE",
    "HEADLINE_TARGET_LINES",
    "HISTORY_ROW_BASENAME",
    "MORNING_JOB",
    "MorningInputs",
    "NO_OPERATOR_ACTION",
    "ROLLING_ISSUE_TITLE",
    "SILENT_STATES",
    "STALE_AFTER",
    "TELEGRAM_DESTINATION_OVERRIDE_VAR",
    "TRACKER_REPO_OVERRIDE_VAR",
    "UPDATE_MESSAGE_MAX_CHARS",
    "UndeliveredError",
    "TRANSPORT_PREFIX",
    "deliver",
    "morning_handler",
    "read_inputs",
    "render_full_update",
    "render_history_body",
    "render_message",
    "resolve_trigger",
    "run_report",
    "store_uri",
    "wire_length",
    "BACKSTOP_INCIDENT_WINDOW_DAYS",
    "INCIDENT_LABEL",
    "file_weekly_backstop_incidents",
    "weekly_backstop_incident_title",
]

#: The CLI job name, shared by the handler, the registry row and the manifest key.
MORNING_JOB = "report.morning"

#: The job whose artifact this one reports.
BOARD_JOB = "board"

#: What :func:`deliver` publishes under. `krepis.alerts.publish` puts both in front of the
#: message, so they count toward its length (:data:`TRANSPORT_PREFIX`).
DELIVERY_SEVERITY = "info"
DELIVERY_SOURCE = f"crucible-v2/{MORNING_JOB}"

#: Overrides for the tracker repository and the Telegram destination. Unset means the
#: production value. The nightly integration tests set both, so that they run the real report
#: without reaching the operator (`alpha-engine-config-I10458`).
TRACKER_REPO_OVERRIDE_VAR = "CRUCIBLE_MORNING_TRACKER_REPO"
#: Where the report and its incidents go. `crucible.gate.TRACKER_REPO` is the
#: older tracker, kept only for the phase issues that already live there.
REPORT_REPO = "nousergon/system-ops"
TELEGRAM_DESTINATION_OVERRIDE_VAR = "CRUCIBLE_MORNING_TELEGRAM_DESTINATION"

#: The board states that mean "nobody can read this", as opposed to "this reads no". Counted
#: apart from the red rows. Not the same set as `crucible.board.GREY_STATES`.
SILENT_STATES: tuple[str, ...] = ("UNMEASURED", "UNMEASURABLE")

#: How old `board/current.json` may be before its age becomes the headline. A calendar day,
#: because the board renders every calendar day.
STALE_AFTER = dt.timedelta(days=1)

#: The zone the delivery time is printed in. The cron itself is UTC.
DELIVERY_TZ = ZoneInfo("America/Los_Angeles")

#: When this job's cron fires, in UTC. `tests/test_morning.py` holds the workflow file to it.
#:
#: Three hours before the intended 06:00 PT, because GitHub starts scheduled workflows three
#: to five hours late (`alpha-engine-config-I9966`).
DELIVERY_CRON_UTC = "0 10 * * *"

#: The UTC hour of :data:`DELIVERY_CRON_UTC`.
DELIVERY_CRON_UTC_HOUR = int(DELIVERY_CRON_UTC.split()[1])

#: The line when no artifact carries the acceptance count. The number in this process's own
#: checkout is never used instead: it would pass for `main`'s reading.
ACCEPTANCE_NOT_ON_ANY_ARTIFACT = "acceptance count: not on any artifact"

#: The line when the acceptance reading could not be reached, which is not the same as
#: absent. S3 answers 403 for a missing key when the caller may not list the prefix
#: (`alpha-engine-config-I9896`).
ACCEPTANCE_UNREADABLE = "acceptance count: unreadable ({code})"

#: The line when nothing is pending. Always printed, so that "nothing" is not mistaken for a
#: line that failed to render.
NO_OPERATOR_ACTION = "pending operator action: none exposed by the board's producer"


#: How the board separates the clauses of one row's `detail`.
CLAUSE_SEPARATOR = "; "

#: Phrases plan §12 rule 3 keeps out of a status report. They are filtered out of the board's
#: free text, clause by clause. A short closed list on purpose: a new phrasing can slip
#: through, but no real reading is dropped unannounced.
FORBIDDEN_PROGRESS_TOKENS: tuple[str, ...] = (
    "pull request",
    " pr ",
    " prs ",
    "merged",
    "commits",
    "findings",
    "progress",
)

#: The rule named in the marker that replaces a withheld clause. It contains no forbidden
#: phrase itself.
WITHHELD_NOTE = "plan §12 rule 3"

#: The title of the rolling issue, searched for word for word and used to create it once.
ROLLING_ISSUE_TITLE = "[v2 board] daily update"

#: The cap on the headline. :func:`render_message` raises past it instead of cutting, so an
#: unbounded field is noticed.
UPDATE_MESSAGE_MAX_CHARS = 1200

#: The headline's length on an ordinary day. A stale board or a pending operator action may
#: add a line each.
HEADLINE_TARGET_LINES = 10

#: The longest of `crucible.board.BOARD_STATES`. `tests/test_morning.py` holds it to that.
_STATE_COLUMN_WIDTH = 12

#: The presigned lifetime asked for: the longest there is, seven days.
BOARD_URL_EXPIRES_S = PRESIGN_MAX_S

#: Printed beside a presigned link: it dies with the signing role's session, which can end
#: before the seven days do.
BOARD_URL_CAVEAT = (
    "presigned GET, expires {expires} or when the signing role's session ends, whichever is first"
)

#: The console page that shows the board's rows. A path only; the host is
#: `CRUCIBLE_CONSOLE_URL`, which has no default here (`alpha-engine-config-I9926`).
BOARD_CONSOLE_PATH = "/decision?pipeline=crucible-board"

#: Printed beside the console link: what the page is, and that its address does not expire.
BOARD_CONSOLE_CAVEAT = (
    "fleet console — the Decision list filtered to this board, every row of "
    "board/current.json and none hidden; stable address, no expiry"
)

#: The line when there is no page to link to. FAILURE MODE SWALLOWED: `board/index.html` is
#: absent. RECORDING SURFACE: this line, in the delivered message.
BOARD_URL_UNAVAILABLE = (
    f"no page at {BOARD_HTML_KEY} — the board render published none, so there is "
    "nothing to link to. That is a defect in the board job, not in this report."
)

#: The line when the page could not be reached, which is not the same as absent. FAILURE MODE
#: SWALLOWED: a botocore read failure on `board/index.html`. RECORDING SURFACE: this line, in
#: the delivered message.
BOARD_URL_UNREADABLE = (
    f"the page at {BOARD_HTML_KEY} could not be read ({{code}}) — this is an access failure, "
    "not a missing page, so it is a gap in this job's permissions rather than a defect in "
    "the board job."
)


#: What `krepis.alerts.publish` puts in front of the message. Telegram counts it, so the
#: headline's budget must too. A test compares it with krepis' real output.
TRANSPORT_PREFIX = report.transport_prefix(severity=DELIVERY_SEVERITY, source=DELIVERY_SOURCE)


def _plain_withhold(detail: str) -> str:
    """Withhold the clauses plan §12 rule 3 forbids, for both documents.

    The number of removed clauses is printed in their place. The result is not escaped; the
    headline escapes what it renders.
    """
    return report.filter_withheld_clauses(
        detail,
        tokens=frozenset(FORBIDDEN_PROGRESS_TOKENS),
        separator=CLAUSE_SEPARATOR,
        note=WITHHELD_NOTE,
    )


def _md_cell(text: str) -> str:
    """Make ``text`` safe as one cell of a GitHub Markdown table."""
    return text.replace("|", "/").replace("\n", " ")


def store_uri(store: Store) -> str:
    """The store this reading came from, as a string a human can act on (plan §6 rule 2).

    Taken from the live store object, because no bucket name may appear in this tree.
    """
    if isinstance(store, S3Store):
        return f"s3://{store.bucket}/{store.prefix}" if store.prefix else f"s3://{store.bucket}"
    if isinstance(store, LocalStore):
        return str(store.root)
    raise TypeError(
        f"{type(store).__name__} cannot name itself, so a reading taken from it could "
        "not be quoted with its store (plan §6 rule 2). A new Store backend adds a "
        "branch here; falling back to repr() would put an object address on the "
        "operator's phone."
    )


@dataclass(frozen=True)
class MorningInputs:
    """Everything the message is rendered from, read once.

    A field that can be absent has a sibling that says why: absent and unreadable are
    different facts.
    """

    board: dict[str, Any]
    board_uri: str
    previous: dict[str, Any] | None
    previous_reason: str
    previous_day: dt.date
    board_code_sha: str | None
    board_run_note: str
    operator_action: str | None
    #: The one progress figure as filed, or `None` when absent, corrupt or denied.
    acceptance: dict[str, object] | None
    #: A presigned GET on `board/index.html`, or `None`.
    board_url: str | None
    #: When the link stops working at the latest; see :data:`BOARD_URL_CAVEAT`.
    board_url_expires: str
    #: The failure code when the page could not be reached.
    board_url_denied_code: str | None
    #: The failure code when the acceptance reading could not be reached.
    acceptance_denied_code: str | None
    #: The console address of the board, or `None` when no console is configured. When set it is
    #: the only link offered.
    board_console_url: str | None = None
    #: When `gates/ladder.json` was generated, or `None` with the reason below. A board rendered
    #: before the day's gate reading is stale, however young it is
    #: (`alpha-engine-config-I10872`).
    ladder_generated_utc: str | None = None
    ladder_reason: str | None = "the ladder was not read by this caller"


def _is_object(value: object) -> TypeGuard[dict[str, object]]:
    """A JSON object read from a stored document."""
    return isinstance(value, dict)


def _is_clause_list(value: object) -> TypeGuard[list[dict[str, object]]]:
    """A board row's `clauses`."""
    return isinstance(value, list)


def _client_error_code(exc: BaseException) -> str | None:
    """The service's code for a botocore read failure, or `None` for any other exception."""
    from botocore.exceptions import (  # pyright: ignore[reportMissingTypeStubs]  # noqa: PLC0415 - lazy on purpose; dependency has no stubs
        BotoCoreError,
        ClientError,
    )

    if isinstance(exc, ClientError):
        # JSON-like error response boundary.
        response = cast("dict[str, dict[str, object]]", exc.response)
        return str(response.get("Error", {}).get("Code", "")) or type(exc).__name__
    if isinstance(exc, BotoCoreError):
        return type(exc).__name__
    return None


class _OneReader:
    """`crucible.documents`' strict reader, in the shape `read_optional` fetches through.

    The library tells present, absent and denied apart; this repository decides what counts
    as a readable document.
    """

    def __init__(self, store: Store) -> None:
        self._store = store

    def get_json(self, key: str) -> dict[str, object]:
        return load_store_document(self._store, key)


def _read_json(store: Store, key: str) -> report.Read:
    """Read and parse ``key``. Never raises for absent, corrupt or denied.

    FAILURE MODES SWALLOWED: a missing key, a malformed document, and a botocore read failure
    other than not-found, because an optional artifact must not stop today's report.
    RECORDING SURFACE: `.reason` and `.denied_code`, rendered into the delivered message.

    `board/current.json` is not read this way: without it there is no report.
    """
    return report.read_optional(_OneReader(store), key)


def _board_url(store: Store, *, now: dt.datetime) -> tuple[str | None, str, str | None]:
    """A presigned GET on the board page, when it expires, and why there is none.

    FAILURE MODE SWALLOWED: the page is absent, or a botocore read failure on it, because the
    report is what would tell anybody that the page is missing. RECORDING SURFACE:
    :data:`BOARD_URL_UNAVAILABLE` or :data:`BOARD_URL_UNREADABLE`, in the delivered message.
    Anything else, such as a malformed store URI, propagates.
    """
    expires = (now + dt.timedelta(seconds=BOARD_URL_EXPIRES_S)).astimezone(dt.UTC)
    stamp = expires.strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        return store.presigned_url(BOARD_HTML_KEY, BOARD_URL_EXPIRES_S), stamp, None
    except KeyError:
        return None, stamp, None
    except Exception as exc:  # reclassified below; re-raised unless it's a named botocore code
        code = _client_error_code(exc)
        if code is None:
            raise
        if code in ("NoSuchKey", "404"):
            return None, stamp, None
        return None, stamp, code


def read_inputs(
    store: Store,
    *,
    trading_day: dt.date,
    now: dt.datetime | None = None,
    console_url: str | None = None,
) -> MorningInputs:
    """Read every artifact the message quotes. Reads; never runs.

    `board/current.json` has no fallback: a report without the board has nothing to say.

    ``now`` dates the presigned link's expiry. With a ``console_url`` the console's stable
    address is linked and the presigned page is not read at all.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    board = load_store_document(store, BOARD_CURRENT_KEY)
    board_day = str(board.get("trading_day") or trading_day.isoformat())

    previous_day = previous_trading_day(dt.date.fromisoformat(board_day))
    previous_read = _read_json(store, board_key(previous_day.isoformat()))
    previous = previous_read.document
    # Denied is "cannot say", never "nothing moved", and names its code (plan §6 rule 1).
    previous_reason = (
        (previous_read.reason or "")
        if previous_read.denied_code is None
        else f"unreadable ({previous_read.denied_code})"
    )

    run_read = _read_json(store, manifest_key(BOARD_JOB, board_day))
    run = run_read.document
    code_sha: str | None = None
    operator_action: str | None = None
    if run is None:
        run_note_reason = (
            f"unreadable ({run_read.denied_code})" if run_read.denied_code else run_read.reason
        )
        note = f"no board run manifest ({run_note_reason})"
        operator_action = (
            f"the {BOARD_JOB} render filed no manifest for {board_day} "
            f"({manifest_key(BOARD_JOB, board_day)}) — the daily render is not completing, "
            "so the readings quoted here are from whichever earlier render last succeeded"
        )
    else:
        code_sha = run.get("code_sha") or None
        note = "" if code_sha else "the board run manifest carries no code_sha"
        if run.get("status") == "failed":
            operator_action = (
                f"the {BOARD_JOB} render for {board_day} failed: "
                f"{run.get('reason') or 'no reason recorded'}"
            )

    # FAILURE MODE SWALLOWED: an absent, corrupt or denied ladder. RECORDING SURFACE:
    # `ladder_reason`, in the full update.
    ladder_read = _read_json(store, LADDER_KEY)
    ladder_generated_utc: str | None = None
    if ladder_read.document is None:
        ladder_reason = (
            f"unreadable ({ladder_read.denied_code})"
            if ladder_read.denied_code
            else ladder_read.reason
        )
    else:
        stamp = ladder_read.document.get("generated_utc")
        if isinstance(stamp, str) and stamp.strip():
            ladder_generated_utc, ladder_reason = stamp, ""
        else:
            ladder_reason = f"{LADDER_KEY} carries no generated_utc"

    acceptance_read = _read_json(store, acceptance_reading_key(board_day))
    board_console_url: str | None = None
    if console_url:
        board_console_url = console_url.rstrip("/") + BOARD_CONSOLE_PATH
        board_url, board_url_denied_code, board_url_expires = None, None, ""
    else:
        board_url, board_url_expires, board_url_denied_code = _board_url(store, now=moment)

    return MorningInputs(
        board=board,
        board_uri=store_uri(store),
        board_url=board_url,
        board_url_expires=board_url_expires,
        board_url_denied_code=board_url_denied_code,
        board_console_url=board_console_url,
        previous=previous,
        previous_reason=previous_reason,
        previous_day=previous_day,
        board_code_sha=code_sha,
        board_run_note=note,
        operator_action=operator_action,
        acceptance=acceptance_read.document,
        acceptance_denied_code=acceptance_read.denied_code,
        ladder_generated_utc=ladder_generated_utc,
        ladder_reason=ladder_reason,
    )


def _parse_utc(stamp: str) -> dt.datetime | None:
    try:
        parsed = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=dt.UTC)


def _predates_ladder(generated_at: str, ladder_generated_utc: str | None) -> str | None:
    """The headline when the board is older than the gate reading it summarises.

    Age alone does not show this; the order of the two readings does
    (`alpha-engine-config-I10872`). `None` when there is no ladder to compare with, or when
    the board's own stamp is unparseable, which :func:`_staleness` reports.
    """
    if ladder_generated_utc is None:
        return None
    board_moment = _parse_utc(generated_at)
    if board_moment is None:
        return None
    ladder_moment = _parse_utc(ladder_generated_utc)
    if ladder_moment is None:
        return (
            f"STALE BOARD: {LADDER_KEY} generated_utc={ladder_generated_utc!r} is not a "
            "timestamp, so whether this board predates the live gate reading is unknown."
        )
    if board_moment >= ladder_moment:
        return None
    return (
        f"STALE BOARD: board/current.json was generated {generated_at}, BEFORE the gate "
        f"reading in {LADDER_KEY} ({ladder_generated_utc}). The phase states below predate "
        "the live ladder."
    )


def _headline(inputs: MorningInputs, now: dt.datetime) -> str | None:
    """Every staleness finding, as one headline, or `None`."""
    generated_at = str(inputs.board.get("generated_at", ""))
    parts = [
        part
        for part in (
            _staleness(generated_at, now),
            _predates_ladder(generated_at, inputs.ladder_generated_utc),
        )
        if part
    ]
    return " ".join(parts) or None


def _ladder_comparison_line(inputs: MorningInputs) -> str:
    if inputs.ladder_generated_utc is None:
        return f"board-to-ladder order: cannot say — {LADDER_KEY} is {inputs.ladder_reason}"
    return (
        f"board generated {inputs.board.get('generated_at')}; "
        f"{LADDER_KEY} generated {inputs.ladder_generated_utc}"
    )


def _staleness(generated_at: str, now: dt.datetime) -> str | None:
    """The stale-board headline, or `None`."""
    return report.staleness(
        generated_at=generated_at,
        now=now,
        stale_after=STALE_AFTER,
        label=BOARD_CURRENT_KEY,
        prefix="STALE BOARD",
    )


def _phase_table_rows(board: dict[str, Any]) -> list[str]:
    """The ladder as Markdown table rows: phase, state, clauses met, holding.

    An empty ladder is named as a defect. The fraction comes from the row's own `clauses`,
    never from the prose in `detail`.
    """
    rows = [row for row in board.get("rows", []) if row.get("source") == "phase"]
    if not rows:
        return [
            "| _no phase row on the board_ | | | "
            "_the ladder is not being rendered — a defect in the board_ |"
        ]
    out: list[str] = []
    for row in rows:
        clauses = row.get("clauses")
        if _is_clause_list(clauses) and clauses:
            met = sum(1 for c in clauses if c.get("met"))
            unmet = [str(c.get("name", "?")) for c in clauses if not c.get("met")]
            holding = _md_cell(_plain_withhold(", ".join(unmet))) if unmet else ""
            out.append(f"| {row['id']} | {row['state']} | {met}/{len(clauses)} | {holding} |")
        elif _is_clause_list(clauses):
            # Read, and it declares nothing. `0/0` would read as a measurement.
            out.append(
                f"| {row['id']} | {row['state']} | no clauses | this gate measured nothing |"
            )
        else:
            # No clause list: quote the detail and invent no fraction from it.
            out.append(
                f"| {row['id']} | {row['state']} | — | {_md_cell(_plain_withhold(row['detail']))} |"
            )
        if row["state"] == "OUT_OF_ORDER":
            out.append(f"| | | | out of order: {_md_cell(_plain_withhold(row['detail']))} |")
    return out


def _schedule_table_rows(board: dict[str, Any]) -> list[str]:
    """One Markdown table row per plan §6.1 milestone, overdue ones first."""
    rows = [row for row in board.get("rows", []) if row.get("source") == "schedule"]
    if not rows:
        return [
            "| _no schedule row on the board_ | | "
            "_the plan §6.1 milestones are not being rendered — a defect in the board_ |"
        ]
    ordered = sorted(rows, key=lambda row: 0 if row["state"] == "UNMET" else 1)
    return [
        f"| {'OVERDUE ' if row['state'] == 'UNMET' else ''}{row['id']} | {row['state']} | "
        f"{_md_cell(_plain_withhold(row['detail']))} |"
        for row in ordered
    ]


def _moved_lines_plain(inputs: MorningInputs) -> list[str]:
    """What changed since the previous board, old -> new, as Markdown list items.

    When the previous board could not be read this says so, never "nothing moved".
    """
    result = _moves(inputs)
    if result.cannot_say is not None:
        return result.lines
    lines = result.lines or ["nothing moved"]
    if result.deferred:
        lines.append("")
        lines.append(
            f"not yet due ({result.deferred_count}) — RUNNING or ARMED in either board, so "
            "the change is schedule phase, not a move:"
        )
        lines += result.deferred_lines
    return lines


def _defer_not_yet_due(
    was_row: dict[str, object] | None, now_row: dict[str, object] | None
) -> bool:
    """Whether a changed row is only schedule phase: RUNNING or ARMED in either board."""
    return not_yet_due(
        cast("str | None", was_row.get("component_state")) if was_row else None,
        cast("str | None", now_row.get("component_state")) if now_row else None,
    )


def _moves(inputs: MorningInputs) -> report.MovedResult:
    """The previous-board diff. Rows that are not yet due are set aside and counted separately
    (`alpha-engine-config-I10872`).
    """
    return report.moved_since(
        previous=inputs.previous,
        current=inputs.board,
        previous_reason=f"the {inputs.previous_day} board is {inputs.previous_reason}",
        defer=_defer_not_yet_due,
    )


def _moved_count(inputs: MorningInputs) -> str:
    """The headline's version of :func:`_moved_lines_plain`: a count."""
    if inputs.previous is None:
        return f"cannot say ({report.escape(inputs.previous_reason)})"
    result = _moves(inputs)
    if result.deferred:
        return f"{result.count} (+{result.deferred_count} not yet due)"
    return str(result.count)


def _acceptance_line(reading: dict[str, object] | None, *, denied_code: str | None) -> str:
    """The one progress figure (§12 rule 3): read, absent or denied. Plain text, not escaped.

    An incomplete reading counts as absent; `crucible.keys.parse_acceptance_reading` decides,
    as it does for the board page.
    """
    if denied_code is not None:
        return ACCEPTANCE_UNREADABLE.format(code=denied_code)
    parsed = parse_acceptance_reading(reading)
    if parsed is None:
        return ACCEPTANCE_NOT_ON_ANY_ARTIFACT
    return (
        f"acceptance count: {parsed.met} met / {parsed.unmet} unmet / "
        f"{parsed.unmeasurable} unmeasurable of {parsed.total} (commit {parsed.commit})"
    )


def _acceptance_lines_plain(
    reading: dict[str, object] | None, *, denied_code: str | None
) -> list[str]:
    """The acceptance count, then the clause ids behind it, for the full update.

    When the producer filed no names this says so: that is not the same as no unmet clauses.
    """
    lines: list[str] = [_acceptance_line(reading, denied_code=denied_code)]
    if denied_code is not None:
        return lines
    parsed = parse_acceptance_reading(reading)
    if parsed is None:
        return lines
    for named, label in (
        (parsed.unmet_clauses, "unmet"),
        (parsed.unmeasurable_clauses, "unmeasurable"),
    ):
        if named:
            lines.append(f"  {label}: {_plain_withhold(', '.join(named))}")
        else:
            lines.append(f"  the artifact names no {label} clause ids")
    return lines


def _silence_line(board: dict[str, Any]) -> str:
    counts = board.get("counts", {})
    parts = ", ".join(f"{counts.get(state, 0)} {state}" for state in SILENT_STATES)
    return f"silence: {parts} of {board.get('row_count', 0)} rows"


def _board_link_lines_plain(inputs: MorningInputs) -> list[str]:
    """The board link for the full update, or the reason there is none."""
    if inputs.board_console_url is not None:
        return [inputs.board_console_url, BOARD_CONSOLE_CAVEAT]
    if inputs.board_url_denied_code is not None:
        return [BOARD_URL_UNREADABLE.format(code=inputs.board_url_denied_code)]
    if inputs.board_url is None:
        return [BOARD_URL_UNAVAILABLE]
    return [inputs.board_url, BOARD_URL_CAVEAT.format(expires=inputs.board_url_expires)]


def render_full_update(inputs: MorningInputs, *, now: dt.datetime) -> str:
    """The full daily update, as GitHub-flavored Markdown.

    Depends on ``now`` and ``inputs`` alone. Nothing is cut for length; only the clauses
    plan §12 rule 3 forbids are withheld.
    """
    board = inputs.board
    local = now.astimezone(DELIVERY_TZ)
    commit = inputs.board_code_sha or f"UNKNOWN ({inputs.board_run_note})"
    lines: list[str] = []

    headline = _headline(inputs, now)
    if headline:
        lines += [f"**{headline}**", ""]

    lines.append(f"# Crucible v2 — board for trading day {board.get('trading_day')}")
    lines.append(f"store: `{inputs.board_uri}/{BOARD_CURRENT_KEY}`  ")
    lines.append(f"generated: {board.get('generated_at')}  commit: `{commit}`  ")
    lines.append(f"delivered: {local:%Y-%m-%d %H:%M %Z}")
    lines.append("")

    lines.append("## Ladder")
    lines.append("| phase | state | clauses met | holding |")
    lines.append("|---|---|---|---|")
    lines += _phase_table_rows(board)
    lines.append("")
    lines.append(_ladder_comparison_line(inputs))
    lines.append("")

    lines.append("## Schedule (plan §6.1)")
    lines.append("| milestone | state | detail |")
    lines.append("|---|---|---|")
    lines += _schedule_table_rows(board)
    lines.append("")

    lines.append("## Acceptance")
    lines += _acceptance_lines_plain(inputs.acceptance, denied_code=inputs.acceptance_denied_code)
    lines.append("")

    lines.append(f"## Moved since {inputs.previous_day}")
    lines += _moved_lines_plain(inputs)
    lines.append("")

    lines.append("## Silence")
    lines.append(_silence_line(board))
    lines.append(
        f"pending operator action: {inputs.operator_action}"
        if inputs.operator_action
        else NO_OPERATOR_ACTION
    )
    lines.append("")

    lines.append("## Board")
    lines += _board_link_lines_plain(inputs)

    return "\n".join(lines)


#: What the headline says when the only board link is a presigned page, which it cannot carry.
HEADLINE_BOARD_IN_UPDATE = "Board: link in Full update"


def _headline_board_link(inputs: MorningInputs) -> str | None:
    """The headline's "Board" link: the console address, or `None`.

    Never a presigned URL: its signature alone is longer than the whole headline may be
    (`alpha-engine-config-I10707`). The full update carries that one.
    """
    return inputs.board_console_url


def render_message(
    inputs: MorningInputs, *, now: dt.datetime, update_url: str, history_url: str
) -> str:
    """The Telegram headline (`alpha-engine-config-I10123`).

    A title with the trading day, one line per plan phase, the acceptance line, the number of
    moves, a pending operator action if there is one, and one line with the links. At most
    :data:`UPDATE_MESSAGE_MAX_CHARS` characters.

    ``update_url`` and ``history_url`` are required, because the comment and the issue exist
    before this is called. Depends on its arguments alone.
    """
    board = inputs.board
    lines: list[str] = []

    headline = _headline(inputs, now)
    if headline:
        lines.append(f"<b>{report.escape(headline)}</b>")

    lines.append(f"<b>CRUCIBLE V2 — {report.escape(str(board.get('trading_day')))}</b>")

    rows_by_id = {row.get("id"): row for row in board.get("rows", [])}
    for phase in PHASES:
        row = rows_by_id.get(_PHASE_ROW_ID[phase.id])
        if row is None:
            lines.append(f"Phase {phase.number}  ABSENT — no reading on this board")
            continue
        clauses = row.get("clauses")
        fraction = (
            f"{sum(1 for c in clauses if c.get('met'))}/{len(clauses)}"
            if _is_clause_list(clauses) and clauses
            else "—"
        )
        state = report.escape(str(row.get("state")))
        line = f"Phase {phase.number}  {state:<{_STATE_COLUMN_WIDTH}} {fraction}"
        # A latched phase stays MET while its live fraction can fall below the total, so say why.
        latch = rows_by_id.get(f"{_PHASE_ROW_ID[phase.id]}:regression")
        if latch is not None:
            line = f"{line} latched"
            if latch.get("state") != "MET":
                line = f"{line} — {report.escape(str(latch.get('state')))} regression"
        lines.append(line)

    lines.append(
        report.escape(
            _acceptance_line(inputs.acceptance, denied_code=inputs.acceptance_denied_code)
        )
    )
    lines.append(f"moved since {inputs.previous_day}: {_moved_count(inputs)}")
    if inputs.operator_action:
        lines.append(f"pending operator action: {report.escape(inputs.operator_action)}")

    link_parts = [
        f'<a href="{report.escape(update_url)}">Full update</a>',
        f'<a href="{report.escape(history_url)}">History</a>',
    ]
    board_link = _headline_board_link(inputs)
    if board_link:
        link_parts.append(f'<a href="{report.escape(board_link)}">Board</a>')
    elif inputs.board_url is not None and inputs.board_url_denied_code is None:
        link_parts.append(HEADLINE_BOARD_IN_UPDATE)
    lines.append(" · ".join(link_parts))

    message = "\n".join(lines)
    budget = UPDATE_MESSAGE_MAX_CHARS - wire_length(TRANSPORT_PREFIX)
    if wire_length(message) > budget:
        raise ValueError(
            f"the headline is {wire_length(message)} wire characters, over the "
            f"{budget}-character budget left after the transport prefix. The headline's "
            "shape is fixed (a title, one line per plan phase, three more fixed lines, "
            "one links line) and should never reach this — a board with more phases than "
            "the plan declares, an operator action of unbounded length, or an overlong "
            "link target on the links line (a presigned S3 URL is ~1,400 characters, "
            "which is why the headline never carries one) "
            "is the likeliest cause, and the fix is at the source of that field, not a "
            "truncation here: a headline that silently shortened itself would be the "
            "illegible message this ruling exists to end, in a new shape."
        )
    return message


def _krepis_publish(*args: Any, **kwargs: Any) -> Any:
    """The real transport, imported at call time to keep an HTTP client off the import path."""
    from krepis.alerts import publish  # noqa: PLC0415 - lazy on purpose

    return publish(*args, **kwargs)


def _operator_chat() -> str:
    """The Telegram destination :func:`deliver` publishes to.

    The default comes from krepis, so a renamed destination cannot leave a stale name here.
    The integration tests override it with `console_only`, which publishes to the
    `console_artifact` and sends nothing to Telegram (`alpha-engine-config-I10458`).
    """
    from krepis.alerts import DESTINATION_OPERATOR_CHAT  # noqa: PLC0415 - lazy on purpose

    return optional_env(TELEGRAM_DESTINATION_OVERRIDE_VAR, default=DESTINATION_OPERATOR_CHAT)


def _tracker_repo() -> str:
    """The `owner/repo` the update is posted to. The integration tests override it, to keep test
    content out of the production tracker.
    """
    return optional_env(TRACKER_REPO_OVERRIDE_VAR, default=REPORT_REPO)


def deliver(
    message: str,
    *,
    transport: Callable[..., object] | None = None,
    console_artifact: str | None = None,
) -> str:
    """Send ``message`` on the operator channel. Returns the destination.

    - Telegram only, `severity="info"`: this is not a page (plan §4.6).
    - Not silent: the first report went out silently and was not seen
      (`alpha-engine-config-I9916`).
    - No dedup key: the message must arrive every day, even when it equals yesterday's.
    - The destination is explicit: resolved by severity, it would move to the log chat the day
      someone configures one.
    - An undelivered message raises, also when krepis calls a muted publish a success.
    - ``message`` is HTML and already escaped.

    ``console_artifact`` names where this message is also stored. Only a `console_only`
    override reads it.

    A manifest write that fails after the delivery sends the message again on the retry. A
    duplicate is better than a missing report.
    """
    return report.deliver(
        message,
        severity=DELIVERY_SEVERITY,
        source=DELIVERY_SOURCE,
        # The lib declares `str`; a caller naming no artifact passes `None` through unchanged.
        console_artifact=console_artifact,  # pyright: ignore[reportArgumentType]
        destination=_operator_chat(),
        parse_mode="HTML",
        transport=transport if transport is not None else _krepis_publish,
    )


#: The variable a dispatcher outside GitHub names its trigger in. Read after
#: `GITHUB_EVENT_NAME`, which a workflow cannot override, so that a person's dispatch cannot
#: pass for a schedule.
TRIGGER_OVERRIDE_VAR = "CRUCIBLE_TRIGGER"


def resolve_trigger(environ: dict[str, str] | None = None) -> str:
    """What started this run, as a key-safe name.

    Never inferred from the clock. `TRIGGER_UNKNOWN` when the invocation did not say, which is
    stored like any other trigger.
    """
    return report.resolve_trigger(override_var=TRIGGER_OVERRIDE_VAR, environ=environ)


#: The rolling issue's first body. The tracker reference is spelled out so that
#: `tests/test_no_stale_tracker_literals.py` does not take it for a hardcoded pointer.
_ROLLING_ISSUE_BODY = (
    "Rolling daily update for the crucible v2 board. One comment per "
    "delivery, oldest first; this issue is never closed or edited by "
    "automation. (alpha-engine-config, issue 10123)"
)


def _find_or_create_rolling_issue() -> int:
    """The rolling issue's number, creating the issue once.

    A second open issue with this title raises `TrackerError`. Never called under `--dry-run`.
    """
    return tracker_adapter(_tracker_repo()).find_or_create_issue(
        title=ROLLING_ISSUE_TITLE, body=_ROLLING_ISSUE_BODY
    )


#: The label of every weekly-backstop incident (`alpha-engine-config-I13712`).
INCIDENT_LABEL = "incident"

#: How far back an exhausted marker is still filed. It only bounds the title searches of one
#: morning.
BACKSTOP_INCIDENT_WINDOW_DAYS = 35


def weekly_backstop_incident_title(week: str, stage: str | None) -> str:
    """The incident's title, and so its dedup key: one per week."""
    return f"[incident] crucible-v2 weekly arc {week} failed at {stage or 'an unnamed stage'}"


def file_weekly_backstop_incidents(store: Store, *, trading_day: dt.date) -> list[tuple[str, int]]:
    """File every recent exhausted weekly-arc backstop as an `incident` issue.

    The dispatcher relaunches a failed weekly arc a few times and then writes one
    `exhausted.json` for that week. This files one issue per week, found by its exact title,
    closed issues included, so a week a person closed is not filed again
    (`alpha-engine-config-I13712`).

    Returns ``(week, issue number)`` per marker. Raises on an unreadable marker or a tracker
    fault.
    """
    oldest = trading_day - dt.timedelta(days=BACKSTOP_INCIDENT_WINDOW_DAYS)
    adapter = None
    filed: list[tuple[str, int]] = []
    for key in sorted(store.list_keys(weekly_backstop_prefix())):
        week = parse_weekly_backstop_exhausted_key(key)
        if week is None or dt.date.fromisoformat(week) < oldest:
            continue
        read = read_listed_document(store, key)
        if read.document is None:
            raise RuntimeError(f"weekly backstop marker {key} could not be read: {read.problem}")
        marker = read.document
        stage = marker.get("failed_stage")
        stage = stage if isinstance(stage, str) and stage else None
        title = weekly_backstop_incident_title(week, stage)
        body = "\n".join(
            [
                f"The crucible-v2 weekly arc for the week of {week} reads `failed`, and the "
                f"dispatcher's weekday backstop relaunched it {marker.get('attempts')} times "
                "without an `ok` arc, so it has stopped relaunching.",
                "",
                f"- Failed stage: `{stage or 'unknown'}`",
                f"- Store marker: `{key}`",
                "",
                "Last reason recorded on the arc manifest:",
                "",
                "```",
                str(marker.get("reason") or "(none recorded)")[-2000:],
                "```",
                "",
                "Filed by `crucible report.morning` from the weekly backstop marker.",
            ]
        )
        if adapter is None:
            adapter = tracker_adapter(_tracker_repo())
        number = adapter.find_or_create_issue(
            title=title, body=body, labels=[INCIDENT_LABEL], include_closed=True
        )
        filed.append((week, number))
    return filed


def _record_backstop_incidents(
    record_metric: Callable[[dict[str, object]], None],
    store: Store,
    *,
    trading_day: dt.date,
    now: dt.datetime,
) -> None:
    filed = file_weekly_backstop_incidents(store, trading_day=trading_day)
    record_metric(
        {
            "name": "weekly_backstop_incidents",
            "module": "crucible.morning",
            "metric_type": "operational",
            "value": float(len(filed)),
            "unit": "count",
            "n_floor": 0,
            "status": "OK",
            "status_reason": (
                "; ".join(f"{week} -> {_tracker_repo()}#{number}" for week, number in filed)
                or "no exhausted weekly backstop in the window"
            ),
            "source_path": weekly_backstop_prefix(),
            "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )


#: The basename of one delivery's history facts (`crucible.keys.morning_history_row_key`).
HISTORY_ROW_BASENAME = "history_row.json"

#: The board's row id of each phase's gate reading. A row with `source == "phase"` can also
#: be a phase's closing row, so match on the id and not on the source.
_PHASE_ROW_ID: dict[str, str] = {p.id: f"phase:{p.id}" for p in PHASES}

#: The history table's phase columns, the same six on every day.
_HISTORY_PHASE_IDS: tuple[str, ...] = tuple(p.id for p in PHASES)


def _history_row_payload(
    inputs: MorningInputs, *, now: dt.datetime, comment_url: str
) -> dict[str, object]:
    """The compact facts one delivery adds to the history index.

    Built from the same ``inputs`` as the update it links to, so the two cannot disagree.
    """
    rows_by_id = {
        row.get("id"): row for row in cast("list[dict[str, object]]", inputs.board.get("rows", []))
    }
    phases: list[dict[str, object]] = []
    for phase in PHASES:
        row = rows_by_id.get(_PHASE_ROW_ID[phase.id])
        if row is None:
            continue
        clauses = row.get("clauses")
        clause_rows = clauses if _is_clause_list(clauses) and clauses else None
        phases.append(
            {
                # The bare phase id, not the board's row id.
                "id": phase.id,
                "state": row.get("state"),
                "met": (
                    sum(1 for c in clause_rows if c.get("met")) if clause_rows is not None else None
                ),
                "total": len(clause_rows) if clause_rows is not None else None,
            }
        )
    parsed = (
        None
        if inputs.acceptance_denied_code is not None
        else parse_acceptance_reading(inputs.acceptance)
    )
    return {
        "trading_day": str(inputs.board.get("trading_day")),
        "delivered_pt": now.astimezone(DELIVERY_TZ).strftime("%Y-%m-%d %H:%M %Z"),
        "phases": phases,
        "acceptance_met": parsed.met if parsed else None,
        "acceptance_total": parsed.total if parsed else None,
        "comment_url": comment_url,
    }


def _read_history_rows(store: Store) -> list[tuple[str, dict[str, object] | None, str]]:
    """Every `history_row.json` under `report.morning`'s manifest root, as
    `(key, document_or_none, problem)`.

    A corrupt or vanished row is named in its own triple, so that one bad day neither blanks
    the history nor goes unseen. Ascending key order: the last entry of a trading day is that
    day's latest delivery.
    """
    prefix = runs_prefix(MORNING_JOB)
    rows: list[tuple[str, dict[str, object] | None, str]] = []
    for key in sorted(store.list_keys(prefix)):
        if not key.endswith(f"/{HISTORY_ROW_BASENAME}"):
            continue
        try:
            raw = store.get_bytes(key)
        except KeyError:
            rows.append((key, None, "vanished between listing and read"))
            continue
        read = read_document(key, lambda raw=raw: raw)
        if read.problem is not None:
            rows.append((key, None, read.problem))
        else:
            rows.append((key, read.document, ""))
    return rows


def _phase_cell(phases: dict[str, dict[str, object]], phase_id: str) -> str:
    phase = phases.get(phase_id)
    if phase is None:
        return "—"
    if phase.get("met") is None or phase.get("total") is None:
        return str(phase.get("state", "—"))
    return f"{phase.get('state', '—')} {phase['met']}/{phase['total']}"


def render_history_body(store: Store, *, console_url: str | None = None) -> str:
    """The rolling issue's body: a history index, newest first.

    One row per trading day, its latest delivery, with a link to that day's comment. A day
    that cannot be read gets a row that says so.
    """
    latest: dict[str, dict[str, object]] = {}
    faulted: dict[str, str] = {}
    for key, document, problem in _read_history_rows(store):
        # `key` segments: "runs", "report.morning", "{trading_day}", ...
        trading_day = key.split("/")[2]
        if document is not None:
            latest[trading_day] = document
            faulted.pop(trading_day, None)
        else:
            faulted[trading_day] = problem
            latest.pop(trading_day, None)

    lines: list[str] = ["# Crucible v2 — daily update history", ""]
    if console_url:
        lines.append(f"Board: {console_url.rstrip('/')}{BOARD_CONSOLE_PATH}")
        lines.append("")
    header = ["trading day", "delivered (PT)", *_HISTORY_PHASE_IDS, "acceptance", "full update"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))

    days = sorted(set(latest) | set(faulted), reverse=True)
    legacy_days: list[str] = []
    for day in days:
        if day in faulted:
            lines.append(
                f"| {day} | unreadable: {faulted[day]} | "
                + " | ".join(["—"] * (len(header) - 2))
                + " |"
            )
            continue
        row = latest[day]
        raw_phases = cast("list[object]", row.get("phases", []))
        phases = {cast(str, p["id"]): p for p in raw_phases if _is_object(p)}
        # A row written before phase ids were matched correctly. Its dashes are a known gap and get
        # a footnote.
        if raw_phases and not (phases.keys() & set(_HISTORY_PHASE_IDS)):
            legacy_days.append(day)
            cells = ["—*"] * len(_HISTORY_PHASE_IDS)
        else:
            cells = [_phase_cell(phases, phase_id) for phase_id in _HISTORY_PHASE_IDS]
        met, total = row.get("acceptance_met"), row.get("acceptance_total")
        acceptance = f"{met}/{total}" if met is not None and total is not None else "—"
        link = f"[comment]({row.get('comment_url', '')})" if row.get("comment_url") else "—"
        lines.append(
            f"| {day} | {row.get('delivered_pt', '—')} | "
            + " | ".join(cells)
            + f" | {acceptance} | {link} |"
        )
    if not days:
        lines.append(
            "| _no delivery has filed a history row yet_ | "
            + " | ".join(["—"] * (len(header) - 1))
            + " |"
        )
    if legacy_days:
        lines.append("")
        lines.append(
            "\\* phase state unavailable: this delivery's history row predates a fix to "
            "how phase ids are matched ("
            + ", ".join(legacy_days)
            + "). Re-running `report.morning` for that trading day backfills it."
        )
    return "\n".join(lines)


#: Who started this run: `relay` (the on-time dispatch), `schedule` (the GitHub cron, as a
#: backstop) or `manual`. Set by `morning-report.yml`. Unset means a person ran the CLI.
REPORT_SOURCE_VAR = "CRUCIBLE_REPORT_SOURCE"

#: The starters that send at most one message per market close. Saturday, Sunday and Monday
#: all resolve to Friday's close, which would otherwise be repeated. A manual run always
#: delivers.
ONCE_PER_CLOSE_SOURCES = frozenset({"relay", "schedule"})


def earlier_delivery(store: Store, *, trading_day: str, calendar_date: str) -> str | None:
    """The calendar date that already delivered this close, or None.

    Only a filed `message.txt` counts, because it is recorded after `deliver` returns. A
    listing that fails counts as not delivered: a duplicate costs less than a missed close.
    """
    prefix = manifest_prefix(MORNING_JOB, trading_day)
    try:
        keys = sorted(store.list_keys(prefix))
    except Exception:  # noqa: BLE001 - fail toward delivering
        return None
    for key in keys:
        other = key[len(prefix) :].split("/", 1)[0]
        if other != calendar_date and key == morning_report_key(trading_day, other):
            return other
    return None


def morning_handler(args: argparse.Namespace) -> int:
    """`crucible report.morning [--date] [--dry-run] [--store]`.

    The full update is posted before the headline is rendered. A failed post or delivery
    raises, and `alerts.sweep` covers this job like any other.

    `--dry-run` prints the full update. It files nothing, sends nothing and makes no tracker
    call.
    """
    from crucible.runner import RunContext, run_job  # noqa: PLC0415 - lazy; see cli.py

    dry_run = bool(getattr(args, "dry_run", False))
    # A store that refuses writes under `--dry-run`, besides the check in `body`.
    store = open_store(getattr(args, "store", None), dry_run=dry_run)
    from crucible.config import settings as _settings  # noqa: PLC0415 - lazy; see cli.py

    console_url = _settings().console_url or None

    source = optional_env(REPORT_SOURCE_VAR, default="")

    def body(ctx: RunContext) -> None:
        now = ctx.started
        if not dry_run and source in ONCE_PER_CLOSE_SOURCES:
            earlier = earlier_delivery(
                store,
                trading_day=ctx.trading_day.isoformat(),
                calendar_date=ctx.calendar_date.isoformat(),
            )
            if earlier is not None:
                # The run still files an `ok` manifest, so this morning does not read as an absence.
                ctx.record_metric(
                    {
                        "name": "morning_report_close_already_delivered",
                        "module": "crucible.morning",
                        "metric_type": "operational",
                        "value": 0.0,
                        "unit": "count",
                        "n_floor": 1,
                        "status": "OK",
                        "status_reason": (
                            f"the {ctx.trading_day.isoformat()} close was already "
                            f"delivered on {earlier}; one message per close"
                        ),
                        "source_path": morning_report_key(ctx.trading_day.isoformat(), earlier),
                        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )
                # Incidents are filed on a morning that sends nothing too.
                _record_backstop_incidents(
                    ctx.record_metric, store, trading_day=ctx.trading_day, now=now
                )
                return
        inputs = read_inputs(store, trading_day=ctx.trading_day, now=now, console_url=console_url)
        update = render_full_update(inputs, now=now)
        if dry_run:
            print(update)
            return
        repo = _tracker_repo()
        adapter = tracker_adapter(repo)
        issue_number = _find_or_create_rolling_issue()
        history_url = f"https://github.com/{repo}/issues/{issue_number}"
        update_url = adapter.post_comment(issue_number, update)
        message = render_message(inputs, now=now, update_url=update_url, history_url=history_url)
        payload = message.encode("utf-8")
        artifact = morning_report_key(ctx.trading_day.isoformat(), ctx.calendar_date.isoformat())
        destination = deliver(message, console_artifact=f"{store_uri(store)}/{artifact}")
        ctx.record_output(artifact, payload)
        update_artifact = morning_update_key(
            ctx.trading_day.isoformat(), ctx.calendar_date.isoformat()
        )
        ctx.record_output(update_artifact, update.encode("utf-8"))
        history_row = _history_row_payload(inputs, now=now, comment_url=update_url)
        ctx.record_output(
            morning_history_row_key(ctx.trading_day.isoformat(), ctx.calendar_date.isoformat()),
            json.dumps(history_row, sort_keys=True).encode("utf-8"),
        )
        # What started this delivery. The trigger is in the key, so "did a schedule ever deliver
        # this" is answered by a listing (`alpha-engine-config-I9960`).
        trigger = resolve_trigger()
        ctx.record_output(
            morning_trigger_key(
                ctx.trading_day.isoformat(), ctx.calendar_date.isoformat(), trigger
            ),
            f"{trigger}\n".encode(),
        )
        ctx.record_metric(
            {
                "name": "morning_report_delivered",
                "module": "crucible.morning",
                "metric_type": "operational",
                "value": 1.0,
                "unit": "count",
                "n_floor": 1,
                # Always OK: a failed delivery raises before this line.
                "status": "OK",
                "status_reason": f"delivered to {destination}",
                "source_path": artifact,
                "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        ctx.record_metric(
            {
                "name": "morning_report_tracker_comment",
                "module": "crucible.morning",
                "metric_type": "operational",
                "value": float(issue_number),
                "unit": "issue_number",
                "n_floor": 1,
                "status": "OK",
                "status_reason": (f"posted the full update to {repo}#{issue_number}: {update_url}"),
                "source_path": update_url,
                "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        # After the delivery, so that a failure here fails the run and costs no message.
        history_body = render_history_body(store, console_url=console_url)
        adapter.update_issue_body(issue_number, history_body)
        _record_backstop_incidents(ctx.record_metric, store, trading_day=ctx.trading_day, now=now)

    run_job(
        MORNING_JOB,
        body,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        # The firing and not the trading day: weekend runs all resolve to Friday's close and would
        # overwrite one another.
        discriminator=lambda ctx: ctx.calendar_date.isoformat(),
        dry_run=dry_run,
    )
    return 0


def run_report(
    store: Store,
    *,
    trading_day: dt.date,
    now: dt.datetime,
    console_url: str | None = None,
) -> str:
    """Read the board and render the full update: no tracker call, no delivery.

    Split out so that the render can be tested on its own. The headline has no such
    equivalent, because it needs the posted comment's URL.
    """
    return render_full_update(
        read_inputs(store, trading_day=trading_day, now=now, console_url=console_url),
        now=now,
    )
