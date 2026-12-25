"""Was this run SYNTHETIC? One answer, derived from what the run declared
(`alpha-engine-config-I10366`).

A deliberate probe or a replay must not page a person as if production had failed.

**The marker is derived, never matched.** Every synthetic run DECLARED it: `run_mode`
(`crucible.runmode`) and `fault_capability_class` (`crucible.llm.parse_fault_capability_class`)
are operator statements on the manifest. This module reads those two fields and nothing else;
matching a job name or a sentinel ticker would miss the next one.

**It marks, and it re-routes. It never silences.** Every synthetic page still writes its bus row,
reaches a transport and renders on the console. From :data:`SYNTHETIC_ROUTING_ACTIVE_FROM` it
goes to the muted topic, and the page-ceiling clause stops counting it.
"""

from __future__ import annotations

import datetime as dt
import shlex
from typing import Any

from crucible.runmode import RUN_MODE_REPLAY

__all__ = [
    "SYNTHETIC_ROUTING_ACTIVE_FROM",
    "SYNTHETIC_SUBJECT_PREFIX",
    "args_synthetic_marker",
    "manifest_synthetic_marker",
    "synthetic_marker",
    "synthetic_routing_active",
]

#: Prepended to an incident SUBJECT, so a synthetic incident and a real one never share a page
#: group, a dedup key or a bus row. A dot, because `crucible.alerts.INCIDENT_ID_RE` admits it and
#: the subject is one store-key segment.
SYNTHETIC_SUBJECT_PREFIX = "synthetic."


def synthetic_marker(*, run_mode: str | None, fault_capability_class: str | None) -> str | None:
    """The human-readable descriptor, or ``None`` for a real live run. "Replay" and "fault-injected"
    are different reasons not to be alarmed, so both are rendered.
    """
    parts: list[str] = []
    if run_mode == RUN_MODE_REPLAY:
        parts.append("replay")
    if fault_capability_class:
        parts.append(f"fault-injected: {fault_capability_class}")
    return "; ".join(parts) if parts else None


def manifest_synthetic_marker(manifest: Any) -> str | None:
    """:func:`synthetic_marker` for a run manifest document.

    The alert sweep also passes documents that failed validation, so anything that is not a
    mapping gets no marker. A corrupt manifest already pages on its own, and treating it as real
    is the safe direction.
    """
    if not isinstance(manifest, dict):
        return None
    return synthetic_marker(
        run_mode=manifest.get("run_mode"),
        fault_capability_class=manifest.get("fault_capability_class"),
    )


def args_synthetic_marker(args: Any) -> str | None:
    """:func:`synthetic_marker` for a dispatch record's ``args`` string, which is all there is for a
    dispatch that produced NO manifest.

    Parsed with :mod:`shlex` (``--flag value`` and ``--flag=value``), never with a substring
    test: the text appearing somewhere is not the flag being set.
    """
    if not isinstance(args, str) or not args.strip():
        return None
    try:
        tokens = shlex.split(args)
    except ValueError:
        return None
    values = _flag_values(tokens, ("--run-mode", "--fault-capability-class"))
    return synthetic_marker(
        run_mode=values.get("--run-mode"),
        fault_capability_class=values.get("--fault-capability-class"),
    )


def _flag_values(tokens: list[str], flags: tuple[str, ...]) -> dict[str, str]:
    found: dict[str, str] = {}
    for index, token in enumerate(tokens):
        for flag in flags:
            if token == flag and index + 1 < len(tokens):
                found[flag] = tokens[index + 1]
            elif token.startswith(f"{flag}="):
                found[flag] = token.split("=", 1)[1]
    return found


#: The day synthetic pages began to route to the muted topic and leave the page ceiling.
#:
#: A date, so readings of the phase-2 window before it stay reproducible: the same store gives the
#: same answer whoever reads it, and wherever. The one constant every reader derives from;
#: `tests/test_synthetic_routing_activation.py` asserts what differs on either side of it.
SYNTHETIC_ROUTING_ACTIVE_FROM = dt.date(2026, 9, 20)


def synthetic_routing_active(*, on: dt.date | dt.datetime | None = None) -> bool:
    """Whether synthetic pages route to the muted topic and leave the ceiling.

    ``on`` is the moment being asked about: the send for a routing decision, the READING for a
    gate clause. Defaults to today in UTC. A function of the moment and not of the ROW, because a
    clause grades the whole store under one rule.
    """
    if on is None:
        moment = dt.datetime.now(dt.UTC).date()
    elif isinstance(on, dt.datetime):
        moment = on.astimezone(dt.UTC).date()
    else:
        moment = on
    return moment >= SYNTHETIC_ROUTING_ACTIVE_FROM
