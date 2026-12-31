"""An AWS account in memory for the dispatcher, and a machine for its start-up scripts.

`FakeAws` checks each request and each answer against botocore's own service model, so a misspelled
or missing argument fails here as it would at AWS. `Box` runs a machine's real user data under bash,
from first boot to shutdown, with only the commands that leave the machine replaced.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import uuid
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace

import botocore.session
import botocore.validate
import pytest
from botocore.exceptions import ClientError

from crucible.dispatcher.context import Context, Settings
from crucible.dispatcher.handler import handler
from tests.support.releases import publish_v4

STORE = "store"
RELEASES = "releases"
SHA = "a" * 40
ROUTER = "router"

REPO = Path(__file__).resolve().parents[2]


# -- the function ---------------------------------------------------------------------------------


@functools.cache
def _operations(service: str) -> dict:
    model = botocore.session.get_session().get_service_model(service)
    return {
        botocore.xform_name(name): model.operation_model(name) for name in model.operation_names
    }


def _refused(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


class FakeAws:
    """What the function sees of AWS. `calls` keeps every request in order."""

    def __init__(self, now: dt.datetime) -> None:
        self.now = now
        self.calls: list[tuple[str, dict]] = []
        self.objects: dict[str, bytes] = {}
        self.written_at: dict[str, dt.datetime] = {}
        self.versions = {1: "", 7: "deployed by the stack", 9: "crucible-v2 dispatch left-over"}
        self.machines: dict[str, dict] = {}
        self.bought: dict[str, str] = {}
        #: EC2's codes when no pool gives a spot machine; none: the first pool gives one.
        self.fleet_errors: list[str] = []
        #: Operations that AWS refuses.
        self.refused: set[str] = set()

    def client(self, service: str) -> object:
        operations = _operations(service)
        assert operations
        return _Client(self, operations)

    def requests(self, operation: str) -> list[dict]:
        return [request for name, request in self.calls if name == operation]

    def put(self, key: str, document: object) -> None:
        self.objects[key] = json.dumps(document).encode()
        self.written_at[key] = self.now

    def document(self, key: str) -> dict:
        return json.loads(self.objects[key])

    def keys(self, start: str) -> list[str]:
        return sorted(key for key in self.objects if key.startswith(start))

    def user_data(self, machine: str) -> str:
        return self.machines[machine]["user_data"]

    # Each method below answers one operation, with the fields AWS documents for it.

    def describe_launch_template_versions(self, _request: dict) -> dict:
        return {
            "LaunchTemplateVersions": [
                {"VersionNumber": number, "VersionDescription": text}
                for number, text in self.versions.items()
            ]
        }

    def create_launch_template_version(self, request: dict) -> dict:
        number = max(self.versions) + 1
        self.versions[number] = request["VersionDescription"]
        return {"LaunchTemplateVersion": {"VersionNumber": number}}

    def delete_launch_template_versions(self, request: dict) -> dict:
        for number in request["Versions"]:
            del self.versions[int(number)]
        return {}

    def describe_subnets(self, _request: dict) -> dict:
        return {"Subnets": [{"SubnetId": "subnet-a"}, {"SubnetId": "subnet-b"}]}

    def create_fleet(self, request: dict) -> dict:
        if self.fleet_errors:
            return {"Instances": [], "Errors": [{"ErrorCode": c} for c in self.fleet_errors]}
        pool = request["LaunchTemplateConfigs"][0]["Overrides"][0]
        machine = self._start(request["TagSpecifications"])
        self.machines[machine]["InstanceLifecycle"] = "spot"
        return {
            "Instances": [
                {
                    "InstanceIds": [machine],
                    "InstanceType": pool["InstanceType"],
                    "LaunchTemplateAndOverrides": {"Overrides": pool},
                }
            ]
        }

    def run_instances(self, request: dict) -> dict:
        token = request.get("ClientToken")
        machine = self.bought.get(token or "")
        if machine is None:
            machine = self._start(request["TagSpecifications"], request["UserData"])
        if token:
            self.bought[token] = machine
        return {"Instances": [{"InstanceId": machine, "InstanceType": request["InstanceType"]}]}

    def describe_instances(self, request: dict) -> dict:
        wanted = {f["Name"].removeprefix("tag:"): f["Values"] for f in request.get("Filters", [])}
        found = [
            {"InstanceId": machine} | {k: v for k, v in facts.items() if k != "user_data"}
            for machine, facts in self.machines.items()
            if machine in request.get("InstanceIds", self.machines)
            and all(
                any(tag["Key"] == name and tag["Value"] in values for tag in facts["Tags"])
                for name, values in wanted.items()
            )
        ]
        return {"Reservations": [{"Instances": found}] if found else []}

    def put_metric_data(self, _request: dict) -> dict:
        return {}

    def invoke(self, _request: dict) -> dict:
        return {"StatusCode": 202}

    def publish(self, _request: dict) -> dict:
        return {"MessageId": "page"}

    def put_object(self, request: dict) -> dict:
        if request.get("IfNoneMatch") == "*" and request["Key"] in self.objects:
            raise _refused("PreconditionFailed", "PutObject")
        self.objects[request["Key"]] = request["Body"]
        self.written_at[request["Key"]] = self.now
        return {}

    def get_object(self, request: dict) -> dict:
        if request["Key"] not in self.objects:
            # The function's role may not list the whole bucket, so absence reads as a refusal.
            raise _refused("AccessDenied", "GetObject")
        return {"Body": io.BytesIO(self.objects[request["Key"]])}

    def list_objects_v2(self, request: dict) -> dict:
        found = self.keys(request["Prefix"])
        listed = [{"Key": key, "LastModified": self.written_at[key]} for key in found]
        return {"Contents": listed} if listed else {}

    def _start(self, tag_specifications: list[dict], user_data: str = "") -> str:
        machine = f"i-{len(self.machines) + 1}"
        self.machines[machine] = {
            "Tags": tag_specifications[0]["Tags"],
            "LaunchTime": self.now,
            "user_data": user_data,
        }
        return machine


class _Client:
    def __init__(self, aws: FakeAws, operations: dict) -> None:
        self._aws, self._operations = aws, operations

    def __getattr__(self, name: str):  # noqa: ANN204
        operation = self._operations[name]

        def call(**request: object) -> dict:
            botocore.validate.validate_parameters(request, operation.input_shape)
            self._aws.calls.append((name, request))
            if name in self._aws.refused:
                raise _refused("UnauthorizedOperation", name)
            answer = getattr(self._aws, name)(request)
            if operation.output_shape:
                botocore.validate.validate_parameters(answer, operation.output_shape)
            return answer

        return call


@dataclass
class Dispatcher:
    """The function in one environment. Its clock is the fake account's `now`."""

    aws: FakeAws
    monkeypatch: pytest.MonkeyPatch
    settings: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        defaults = {f.name.upper(): f"{f.name.replace('_', '-')}-value" for f in fields(Settings)}
        defaults |= {
            "NE_ENV": "prod",
            "INSTANCE_TYPES": "r6a.large,r6i.large",
            "STORE_BUCKET": STORE,
            "SF_WATCH_ROUTER_FUNCTION": ROUTER,
            "LLM_CAP_USD": "crucible-default",
            "TRADER_INSTANCE_PROFILE_ARN": "trader-profile",
            "PAGES_TOPIC_ARN": "arn:aws:sns:region:account:pages",
            "MUTED_TOPIC_ARN": "arn:aws:sns:region:account:muted",
            "RELEASE_POINTER_URI": f"s3://{RELEASES}/crucible/releases/env/prod/current",
            "MODEL_REGISTRY_URI": "s3://registry/models.yaml",
            "GITLEAKS_SHA256": hashlib.sha256(gitleaks_archive()).hexdigest(),
        }
        self.use(**defaults | self.settings)
        self.monkeypatch.setattr("boto3.client", self.aws.client)
        self.monkeypatch.setattr(Context, "now", lambda _context: self.aws.now)

    def use(self, **variables: str) -> None:
        for name, value in variables.items():
            self.monkeypatch.setenv(name, value)

    def send(self, event: dict, request_id: str | None = None) -> dict:
        """Deliver an event. Lambda's retry of a failed one carries the same request id."""
        return handler(event, SimpleNamespace(aws_request_id=request_id or str(uuid.uuid4())))

    def start(self, job: str, args: str = "", **request: object) -> dict:
        return self.send({"job": job, "args": args, **request})

    def reclaim(self, machine: str) -> dict:
        """EC2 warns that it takes the spot machine."""
        return self._machine_event("EC2 Spot Instance Interruption Warning", machine)

    def shut_down(
        self, machine: str, *, after: int = 120, by: str = "Client.InstanceInitiatedShutdown"
    ) -> dict:
        self.aws.machines[machine]["StateReason"] = {"Code": by}
        self.aws.now += dt.timedelta(seconds=after)
        return self._machine_event("EC2 Instance State-change Notification", machine)

    def _machine_event(self, kind: str, machine: str) -> dict:
        return self.send({"detail-type": kind, "detail": {"instance-id": machine}})


# -- the machine ----------------------------------------------------------------------------------

_AWS_CLI = """
import json, pathlib, shutil, sys
box = pathlib.Path(BOX)
words = sys.argv[1:]
def option(name):
    return words[words.index(name) + 1] if name in words else ""
def local(uri):
    return box / "s3" / uri.removeprefix("s3://")
def note(name, value):
    with open(box / name, "a") as out:
        out.write(json.dumps(value) + "\\n")
command = words[:2]
if command == ["s3", "cp"]:
    values = {"--content-type", "--cli-connect-timeout", "--cli-read-timeout"}
    source, target = [w for i, w in enumerate(words[2:], 2) if w == "-" or
                      not w.startswith("--") and words[i - 1] not in values]
    stalls = box / "stalled-downloads"
    if stalls.exists() and stalls.read_text():
        stalls.write_text(stalls.read_text()[1:])
        sys.exit("Read timeout on endpoint URL")
    if source == "-":
        local(target).parent.mkdir(parents=True, exist_ok=True)
        local(target).write_bytes(sys.stdin.buffer.read())
    elif not local(source).is_file():
        sys.exit("fatal error: An error occurred (404) when calling the HeadObject operation")
    elif target == "-":
        sys.stdout.buffer.write(local(source).read_bytes())
    else:
        shutil.copy(local(source), target)
        later = local(source).with_suffix(".later")  # what the next reader finds
        if later.exists():
            later.replace(local(source))
elif command == ["sns", "publish"]:
    subject = option("--subject")
    if len(subject) > 100 or not subject.isascii() or (box / "sns-refuses").exists():
        sys.exit("InvalidParameter")
    note("pages", [option("--topic-arn"), subject, option("--message")])
elif command == ["cloudwatch", "put-metric-data"]:
    rows = json.loads(option("--metric-data") or "null")
    names = [row["MetricName"] for row in rows] if rows else [option("--metric-name")]
    for name in names:
        note("metrics", [name, option("--value")])
elif command == ["logs", "put-log-events"]:
    for event in json.loads(open(option("--log-events").removeprefix("file://")).read()):
        note("shipped", event["message"])
elif words[0] != "logs":
    sys.exit("this machine has no command aws " + " ".join(command))
"""

_CURL = """
all="$*"
case "$all" in
  *api/token*) echo token ;;
  *spot/instance-action*) if [ -e "$BOX/reclaim" ]; then echo 200; else echo 404; exit 22; fi ;;
  *meta-data/instance-id) echo i-box ;;
  *meta-data/*) echo "${all##*/}" ;;
  *gitleaks*) cp "$BOX/gitleaks.tar.gz" "${all##*-o }" ;;
  *) exit 6 ;;
esac
"""

_VENV = """
[ "$1 $2" = "-m venv" ] || exit 1
mkdir -p "$3/bin"; cp "$BOX"/venv/* "$3/bin/"
"""

#: The venv's own interpreter: crucible's exit writer runs for real, against a local store.
_VENV_PYTHON = """
case "$1 $2" in
  --version*) echo "Python 3.12.0" ;;
  "-m crucible.dispatch_exit")
    [ ! -e "$BOX/wheel-is-broken" ] || exit 1
    export PYTHONPATH=REPO
    exec PYTHON "${@/#s3:\\/\\//$BOX/s3/}" ;;
  *) echo "models: ok" ;;
esac
"""

_RUN_JOB = """
env > "$BOX/job-env"
echo "${0##*/} $*" > "$BOX/job-command"
. "$BOX/job.sh"
"""


@functools.cache
def gitleaks_archive() -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        archive.addfile(tarfile.TarInfo("gitleaks"))
    return out.getvalue()


class Box:
    """A machine that boots the user data the function gave it."""

    def __init__(self, root: Path, aws: FakeAws) -> None:
        self.root, self.aws = root, aws
        for name in ("bin", "venv", "tmp", "opt", "usr/local/bin", "state"):
            (root / name).mkdir(parents=True)
        (root / "gitleaks.tar.gz").write_bytes(gitleaks_archive())
        python = sys.executable
        bash_commands = {
            "aws": f'exec {python} -S "$BOX/aws.py" "$@"',
            "curl": _CURL,
            "dnf": '[ ! -e "$BOX/dnf.sh" ] || . "$BOX/dnf.sh"',
            "install": 'cp "${@: -2:1}" "${@: -1}"',
            "python3": f'exec {python} "$@"',
            "python3.12": _VENV,
            "shutdown": 'echo "$*" >> "$BOX/shutdown"',
            "sleep": "exec /usr/bin/sleep 0.02",
        }
        for name, body in bash_commands.items():
            self._command(root / "bin" / name, body)
        venv_python = _VENV_PYTHON.replace("PYTHON ", f"{python} ").replace("=REPO", f"={REPO}")
        self._command(root / "venv/python", venv_python)
        self._command(root / "venv/pip", 'echo "$*" >> "$BOX/pip"')
        self._command(root / "venv/crucible", _RUN_JOB)
        self._command(root / "venv/crucible-trader-dispatch", _RUN_JOB)
        (root / "aws.py").write_text(_AWS_CLI.replace("BOX", repr(str(root)), 1))
        self.job("exit 0")
        self._publish_release()

    def job(self, script: str) -> None:
        """What the job does when the machine reaches it."""
        (self.root / "job.sh").write_text(script)

    def upload(self, uri: str, content: bytes | str) -> str:
        """Put an object in S3 and return its hash."""
        data = content.encode() if isinstance(content, str) else content
        path = self.root / "s3" / uri.removeprefix("s3://")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def boot(self, machine: str) -> int:
        """Run the machine's user data to its end and return the exit code."""
        user_data = self._local(self.aws.user_data(machine))
        for key, content in self.aws.objects.items():
            if key.endswith(".bootstrap.sh"):
                script = self._local(content.decode())
                served = self.upload(f"s3://{STORE}/{key}", script)
                user_data = user_data.replace(hashlib.sha256(content).hexdigest(), served)
        environment = {
            # No /usr/sbin: a missing replacement must fail, never shut this host down.
            "PATH": f"{self.root}/bin:/usr/bin:/bin",
            "BOX": str(self.root),
            "CRUCIBLE_BOOTSTRAP_LOG": str(self.root / "console"),
            "CRUCIBLE_STATE_DIR": str(self.root / "state"),
        }
        path = self.root / "user-data.sh"
        path.write_text(user_data)
        done = subprocess.run(
            ["bash", str(path)], env=environment, capture_output=True, text=True, timeout=60
        )
        self.output = done.stdout + done.stderr
        return done.returncode

    def notes(self, name: str) -> list:
        path = self.root / name
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    @property
    def subjects(self) -> list[str]:
        return [subject for _topic, subject, _message in self.notes("pages")]

    def text(self, name: str) -> str:
        path = self.root / name
        return path.read_text() if path.exists() else ""

    def exit_record(self, job: str, dispatch_id: str) -> dict:
        path = self.root / "s3" / STORE / "crucible/runs/_dispatch" / job
        return json.loads((path / f"{dispatch_id}.exit.json").read_text())

    def _local(self, script: str) -> str:
        """The same script with its absolute paths moved into this machine's folder."""
        return re.sub(r"(?<![\w/.:-])/(tmp|opt|usr/local/bin)\b", rf"{self.root}/\1", script)

    def _command(self, path: Path, body: str) -> None:
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)

    def _publish_release(self) -> None:
        publish_v4(self.root / "s3" / STORE / "crucible", SHA)
        self.upload(f"s3://{STORE}/crucible/releases/current", json.dumps({"sha": SHA}))
        self.upload("s3://registry/models.yaml", "")

    def publish_manifest(self, env: str, **facts: object) -> str:
        """Name a release manifest as the one in force and return its digest."""
        home = f"s3://{RELEASES}/crucible/releases"
        manifest = {"schema": "release_manifest.v1", "repos": {"crucible": SHA}} | facts
        text = json.dumps(manifest)
        digest = hashlib.sha256(text.encode()).hexdigest()
        self.upload(f"{home}/manifests/{digest}.json", text)
        pointer = {"schema": "release_manifest_pointer.v1", "env": env, "digest": digest}
        self.upload(f"{home}/env/{env}/current", json.dumps(pointer))
        return digest
