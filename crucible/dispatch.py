"""`python -m crucible.dispatch [--wait SECONDS] JOB -- ARGS...`: run a job on AWS and grade it.

One Lambda call starts the box, which files `runs/_dispatch/{job}/{id}.exit.json`
(`crucible.dispatch_exit`) as it ends. That record names this attempt's exit code
and the manifest it bound, so nothing here works out which manifest to look for.
A box the dispatcher relaunches is followed to its successor's record.

It is not a job: it writes nothing to the store. The function name and the store
are deployment configuration, read from `CRUCIBLE_DISPATCHER_FUNCTION` and
`CRUCIBLE_STORE`. Each step prints one JSON line. The exit code is the verdict:

    0   ok, or the dispatcher launched nothing because the work is done
    1   the run failed, or ended clean without the manifest it owed
    2   refused here; nothing was launched
    75  no verdict: the box still runs, or died before it could file its record
        (`crucible.alerts` pages that), or AWS did not answer the launch or a read
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Protocol, cast

from crucible.alerts import DISPATCH_ABSENCE_HORIZON
from crucible.cli import JOBS, build_parser, resolve_date
from crucible.documents import load_store_document
from crucible.keys import (
    dispatch_attempts_prefix,
    dispatch_exit_key,
    dispatch_key,
    dispatch_prefix,
    parse_dispatch_key,
)
from crucible.models import DispatchExitDocument, DispatchRecordDocument
from crucible.store import Store, open_store, read_only

__all__ = ["main", "refusal", "unfinished", "wait_for_exit"]

FUNCTION_ENV = "CRUCIBLE_DISPATCHER_FUNCTION"
OK, FAILED, REFUSED, UNKNOWN = 0, 1, 2, 75
POLL_SECONDS = 30.0
#: The box's shell splits the arguments on spaces, so anything else could run as a command there.
_SAFE_ARGUMENT = re.compile(r"[A-Za-z0-9._:/=,+@-]+")
#: The dispatcher names a relaunch `{first id}-r{attempt}`.
_RELAUNCH = re.compile(r"-r(\d+)$")

type Launch = Callable[[dict[str, str]], dict[str, object]]


class _Body(Protocol):
    def read(self) -> bytes: ...


class _Lambda(Protocol):
    def invoke(self, *, FunctionName: str, Payload: bytes) -> dict[str, object]: ...


def _log(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def refusal(args: Sequence[str], parsed: argparse.Namespace) -> str | None:
    """Why this dispatch must not launch, or `None`."""
    if not all(_SAFE_ARGUMENT.fullmatch(arg) for arg in args):
        return "an argument holds a character the box's shell would interpret"
    options = [arg[2:].replace("-", "_") for arg in args if arg.startswith("--")]
    # The dispatcher looks for the exact word `--date`; argparse also takes `--dat` and `--date=`.
    if any(name not in parsed and f"{name}_date" not in parsed for name in options):
        return "write each option in full, with its value as a separate word"
    if parsed.store is not None:
        return "--store is refused: the box and this command use the deployed store"
    # The dispatcher answers --skip-if-ok from the week's manifest, before a box could rehearse.
    if getattr(parsed, "skip_if_ok", False) and not _writes_manifest(parsed):
        return "--skip-if-ok does not go with --dry-run or --preflight"
    if parsed.run_mode is None:
        return "--run-mode is required: live writes production artifacts, replay does not"
    for name in ("date", "from_date", "to_date", "now"):
        if (value := cast("str | None", getattr(parsed, name, None))) is not None:
            try:
                resolve_date(value)
            except SystemExit:
                return f"--{name.removesuffix('_date')} must be YYYY-MM-DD"
    # A handler outside JOBS repairs records already filed, and takes no date.
    if parsed.job in JOBS and parsed.date is None and not getattr(parsed, "skip_if_ok", False):
        return "--date is required: it decides which day's records this run writes"
    return None


def _last_attempt(keys: Iterable[str], job: str, dispatch_id: str) -> str:
    """The newest attempt of this dispatch on file; `dispatch_id` when none is yet."""
    prefix = dispatch_attempts_prefix(job, dispatch_id)
    found = [
        parsed[1] for key in keys if key.startswith(prefix) and (parsed := parse_dispatch_key(key))
    ]
    number = {a: int(m[1]) if (m := _RELAUNCH.search(a)) else 1 for a in found}
    return max(number, key=lambda attempt: number[attempt], default=dispatch_id)


def _final_exit(
    store: Store, keys: Collection[str], job: str, attempt: str
) -> DispatchExitDocument | None:
    if (key := dispatch_exit_key(job, attempt)) not in keys:
        return None
    record = DispatchExitDocument.model_validate(load_store_document(store, key))
    return None if record.redispatch_expected else record


def unfinished(store: Store, job: str, *, now: dt.datetime) -> str | None:
    """A dispatch of this job that has not ended, or `None`.

    One without an exit record counts until `crucible.alerts` calls it lost.
    """
    keys = set(store.list_keys(dispatch_prefix(job)))
    dispatches = {_RELAUNCH.sub("", found[1]) for key in keys if (found := parse_dispatch_key(key))}
    for attempt in sorted(_last_attempt(keys, job, one) for one in dispatches):
        document = load_store_document(store, dispatch_key(job, attempt))
        started = DispatchRecordDocument.model_validate(document).dispatched_at_utc
        if started and now - dt.datetime.fromisoformat(started) >= DISPATCH_ABSENCE_HORIZON:
            continue
        if _final_exit(store, keys, job, attempt) is None:
            return attempt
    return None


def wait_for_exit(
    store: Store,
    job: str,
    dispatch_id: str,
    *,
    wait_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> DispatchExitDocument | None:
    """The exit record of this dispatch's last attempt, or `None` when the wait ends first."""
    deadline = clock() + wait_seconds
    current = dispatch_id
    while True:
        # Listed, not fetched: S3 answers 403 for an absent object, the same as for lost access.
        keys = set(store.list_keys(dispatch_attempts_prefix(job, dispatch_id)))
        if (attempt := _last_attempt(keys, job, dispatch_id)) != current:
            current = attempt
            _log("dispatch_relaunched", job=job, dispatch_id=current)
        if record := _final_exit(store, keys, job, current):
            return record
        if clock() >= deadline:
            return None
        sleep(POLL_SECONDS)


def _writes_manifest(parsed: argparse.Namespace) -> bool:
    if getattr(parsed, "dry_run", False) or getattr(parsed, "preflight", False):
        return False
    # Only `gate` has `--publish`; without it, it reads and files nothing.
    return parsed.job in JOBS and bool(getattr(parsed, "publish", True))


def _grade(store: Store, record: DispatchExitDocument, *, writes_manifest: bool) -> int:
    manifest: dict[str, object] = {}
    # A rehearsal names the key too, but what lies there is an earlier run's.
    if writes_manifest and record.manifest_written and record.expected_manifest_key:
        manifest = load_store_document(store, record.expected_manifest_key)
    ok = record.exit_code == 0 and (manifest.get("status") == "ok" or not writes_manifest)
    _log(
        "dispatch_ended",
        job=record.job,
        dispatch_id=record.dispatch_id,
        outcome="ok" if ok else "failed",
        exit_class=record.exit_class,
        exit_code=record.exit_code,
        run_id=manifest.get("run_id"),
        manifest=record.expected_manifest_key,
        manifest_status=manifest.get("status"),
        log_group=record.log_group,
        log_stream=record.log_stream,
    )
    return OK if ok else FAILED


def _launch(payload: dict[str, str]) -> dict[str, object]:
    # As in `crucible.store`: no AWS SDK on the import path.
    import boto3  # noqa: PLC0415  # pyright: ignore[reportMissingTypeStubs]
    from botocore.config import Config  # noqa: PLC0415  # pyright: ignore[reportMissingTypeStubs]

    # One attempt: a retried call would start a second box.
    config = Config(read_timeout=120, retries={"total_max_attempts": 1})
    client = cast("_Lambda", boto3.client("lambda", config=config))  # pyright: ignore[reportUnknownMemberType]
    answer = client.invoke(
        FunctionName=os.environ[FUNCTION_ENV], Payload=json.dumps(payload).encode("utf-8")
    )
    body = cast("dict[str, object]", json.loads(cast("_Body", answer["Payload"]).read()))
    if answer.get("FunctionError"):
        _log("dispatcher_failed", error=body.get("errorType"))
        raise RuntimeError("the dispatcher failed; its own log says why")
    return body


def main(argv: Sequence[str] | None = None, *, launch: Launch = _launch) -> int:
    parser = argparse.ArgumentParser(prog="python -m crucible.dispatch", description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--wait", type=int, default=2400, metavar="SECONDS")
    parser.add_argument("--requested-by", default="operator", help="recorded on the dispatch")
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="start beside a running one; only where neither can overwrite the other",
    )
    parser.add_argument("args", nargs="*", help="the job's own arguments, after --")
    options = parser.parse_args(argv)
    job, args = cast("str", options.job), cast("list[str]", options.args)

    try:
        # argparse names an unknown job or option, or a missing value, on stderr.
        parsed = build_parser().parse_args([job, *args])
    except SystemExit:
        return REFUSED  # `--help` too: it exits 0, which here would mean the job is done
    why = refusal(args, parsed)
    if why is None and not os.environ.get(FUNCTION_ENV):
        why = f"{FUNCTION_ENV} is not set"
    if why is not None:
        _log("dispatch_refused", job=job, reason=why)
        return REFUSED
    try:
        # Opened before the launch, so a missing store refuses instead of losing sight of a box.
        store = read_only(open_store(None), reason="a dispatch only reads the store")
        beside = (
            None
            if options.allow_concurrent
            else unfinished(store, job, now=dt.datetime.now(dt.UTC))
        )
    except Exception as exc:  # noqa: BLE001 -- whatever it was, nothing is launched
        _log(
            "dispatch_refused", job=job, reason="the store cannot be read", error=type(exc).__name__
        )
        return REFUSED
    if beside is not None:
        _log("dispatch_refused", job=job, reason="this job is still running", dispatch_id=beside)
        return REFUSED

    requested_by = cast("str", options.requested_by)
    dispatch_id = error = None
    try:
        started = launch({"job": job, "args": " ".join(args), "requested_by": requested_by})
        if skipped := started.get("skipped"):
            _log("dispatch_skipped", job=job, reason=skipped)
            return OK
        dispatch_id = cast("str", started["dispatch_id"])
        _log(
            "dispatch_started",
            job=job,
            dispatch_id=dispatch_id,
            instance=started.get("instance_id"),
        )
        record = wait_for_exit(store, job, dispatch_id, wait_seconds=cast("int", options.wait))
        if record is not None:
            return _grade(store, record, writes_manifest=_writes_manifest(parsed))
    except Exception as exc:  # noqa: BLE001 -- losing sight of a run says nothing about it
        # The type only: AWS puts account ids and resource names in its messages.
        error = type(exc).__name__
    _log("dispatch_unknown", job=job, dispatch_id=dispatch_id, error=error)
    return UNKNOWN


if __name__ == "__main__":
    sys.exit(main())
