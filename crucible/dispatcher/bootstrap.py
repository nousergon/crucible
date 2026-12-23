"""The start-up script of a machine, and the small stub that fetches it."""

import hashlib
import json
import re
import string
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

from crucible.dispatcher.context import Context, Settings
from crucible.dispatcher.contract import (
    DISPATCH_ROOT,
    EXIT_RECORD_SUFFIX,
    REPLAY_JOB,
    TRADER_JOB_PREFIX,
)

#: The value of `llm_cap_usd` that leaves crucible's own cap in force.
DEFAULT_LLM_CAP = "crucible-default"

#: What a relaunch adds to the id of the dispatch it follows, before the attempt's number.
RELAUNCH_MARK = "-r"

#: A read of the instance's own metadata; the shell appends the path. The service wants a token.
IMDS_GET = (
    'curl -sf -H "X-aws-ec2-metadata-token: '
    "$(curl -sfX PUT http://169.254.169.254/latest/api/token"
    " -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')\""
    " http://169.254.169.254/latest/meta-data"
)

#: Prints the digest a release pointer names, or nothing when the pointer is unreadable, malformed
#: or names another environment than its own address. No single quotes: the shell adds them.
RELEASE_POINTER_DIGEST = """\
import json,re,sys
try:
 e=sys.argv[2].split("/")[-2];d=json.load(open(sys.argv[1]));g=str(d.get("digest"))
 if d.get("schema")=="release_manifest_pointer.v1" and d.get("env")==e \
and re.fullmatch("[0-9a-f]{64}",g): print(g)
except BaseException: pass
"""


_BOX_FILES = Path(__file__).with_name("box")


class Attempt(TypedDict):
    n: int
    reason: str


@dataclass(frozen=True)
class Dispatch:
    """One start of one job. `attempts` is every try so far, this one included."""

    job: str
    args: str
    dispatch_id: str
    attempts: list[Attempt]

    @property
    def for_trader(self) -> bool:
        return self.job.startswith(TRADER_JOB_PREFIX)

    @property
    def record_stem(self) -> str:
        """Where this dispatch keeps its documents, without their endings."""
        return f"{DISPATCH_ROOT}{self.job}/{self.dispatch_id}"


class _ShellText(string.Template):
    """`string.Template` with a delimiter that no shell line uses."""

    delimiter = "@@"


def publish_and_stub(context: Context, dispatch: Dispatch) -> str:
    """Store the start-up script and return the stub that fetches, checks and runs it."""
    script = start_up_script(context.settings, dispatch)
    name = dispatch.record_stem + ".bootstrap.sh"
    context.write_text(name, script, "text/x-shellscript")
    values = _values(context.settings, dispatch) | {
        "bootstrap_uri": f"s3://{context.settings.store_bucket}/{name}",
        "bootstrap_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
    }
    return _render(_read("stub"), values)


def start_up_script(settings: Settings, dispatch: Dispatch) -> str:
    text = _read("bootstrap")
    for name, block in _blocks(settings, dispatch).items():
        text = text.replace(f"@@{{{name}}}\n", block)
    return _render(text, _values(settings, dispatch))


def _blocks(settings: Settings, dispatch: Dispatch) -> dict[str, str]:
    """The lines only some machines run. An empty block leaves no line behind."""
    staged = not settings.is_production
    if staged and not settings.read_through_before:
        raise RuntimeError("READ_THROUGH_BEFORE must be set outside production")
    replay = _replay_universe(settings, dispatch)
    capped = settings.llm_cap_usd != DEFAULT_LLM_CAP
    synthetic = _synthetic_tag(dispatch.args)
    return {
        "job_failed_metric": _read(f"job_failed_metric{'_synthetic' if synthetic else ''}"),
        "replay_store": (
            "export CRUCIBLE_REPLAY_STORE=s3://@@{store_bucket}/crucible-replay\n" if replay else ""
        ),
        "llm_cap": "export CRUCIBLE_LLM_CAP_USD=@@{llm_cap_usd}\n" if capped else "",
        "environment_name": "export NE_ENV=@@{ne_env}\n" if staged else "",
        "crucible_release": _read("release_candidate" if staged else "release_current"),
        "candidate_confirmed": _read("release_candidate_confirmed") if staged else "",
        "trader_wheel": _read("trader_wheel") if dispatch.for_trader else "",
    }


def _values(settings: Settings, dispatch: Dispatch) -> dict[str, str]:
    command = "crucible-trader-dispatch" if dispatch.for_trader else "crucible"
    relaunched = RELAUNCH_MARK in dispatch.dispatch_id
    return asdict(settings) | {
        "job": dispatch.job,
        "args": dispatch.args,
        "dispatch_id": dispatch.dispatch_id,
        "attempts": json.dumps(dispatch.attempts, separators=(",", ":")),
        "log_group": f"/crucible/{dispatch.job}",
        "exit_record_uri": (
            f"s3://{settings.store_bucket}/{dispatch.record_stem}{EXIT_RECORD_SUFFIX}"
        ),
        "synthetic_tag": _synthetic_tag(dispatch.args),
        "job_universe_uri": _replay_universe(settings, dispatch) or settings.universe_uri,
        "job_command": f"/opt/crucible/bin/{command}",
        # The store that owns the release manifest also owns the wheels it names.
        "release_store": settings.release_pointer_uri.rsplit("/releases/env/", 1)[0],
        "release_pointer_digest": RELEASE_POINTER_DIGEST,
        "imds_get": IMDS_GET,
        "after_failed_fetch": (
            "this WAS the one re-dispatch, nothing relaunches it"
            if relaunched
            else f"{settings.aws_lambda_function_name} re-dispatches it once, on demand"
        ),
    }


def _replay_universe(settings: Settings, dispatch: Dispatch) -> str:
    return settings.replay_universe_uri if dispatch.job == REPLAY_JOB else ""


def _synthetic_tag(args: str) -> str:
    """What a page's subject says about a deliberate exercise; empty for a real run.

    Read from the declared flags, never from a job's name, as `crucible.synthetic` does.
    """
    words = args.replace("--run-mode=", "--run-mode ")
    words = words.replace("--fault-capability-class=", "--fault-capability-class ").split()
    replay = _word_after(words, "--run-mode") == "replay"
    fault = _word_after(words, "--fault-capability-class")
    reasons = (["replay"] if replay else []) + ([f"fault-injected: {fault}"] if fault else [])
    return f"SYNTHETIC ({'; '.join(reasons)}) " if reasons else ""


def _word_after(words: list[str], flag: str) -> str:
    return words[words.index(flag) + 1] if flag in words[:-1] else ""


def _read(name: str) -> str:
    """A shell file of this package without its comment lines."""
    text = (_BOX_FILES / f"{name}.sh").read_text(encoding="utf-8")
    return re.sub(r"^ *# .*\n", "", text, flags=re.MULTILINE)


def _render(text: str, values: dict[str, str]) -> str:
    """Fill every placeholder. One without a value raises."""
    return _ShellText(text).substitute(values).removesuffix("\n")
