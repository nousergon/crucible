#!/bin/bash
# What a crucible box runs from first boot to shutdown. Rendered by crucible.dispatcher.bootstrap:
# `@@{name}` is a value or a block file of this folder, and whole-line `# ` comments are dropped,
# so `$LINENO` in a page counts lines of the script on the box, not of this file.
set -Eeuo pipefail
export CRUCIBLE_PAGES_TOPIC_ARN=@@{pages_topic_arn}
INSTANCE_ID=$(@@{imds_get}/instance-id || echo unknown)
LOG="${CRUCIBLE_BOOTSTRAP_LOG:-/var/log/crucible-bootstrap.log}"
exec > >(tee -a "$LOG") 2>&1
# Exported, because the crucible process reads it too: it leaves its manifest key here.
export CRUCIBLE_STATE_DIR="${CRUCIBLE_STATE_DIR:-/run/crucible}"
mkdir -p "$CRUCIBLE_STATE_DIR"
# Every AWS call is bounded, so a hung call cannot keep the box running. A box without `timeout`
# runs them unbounded and says so, instead of failing each one silently.
if ! command -v timeout >/dev/null 2>&1; then echo "timeout missing: AWS calls run unbounded"; timeout() { shift; "$@"; }; fi
# The caller passes the failing line: `$LINENO` in here would be this function's own.
# PAGED is set only when SNS accepted the page; the JobFailed metric covers the case where it did not.
_page() {
  local ln="${1:-unknown}"
  timeout 60 aws sns publish --topic-arn "$CRUCIBLE_PAGES_TOPIC_ARN" --subject "crucible-v2 @@{synthetic_tag}bootstrap FAILED: @@{job}" --message "$INSTANCE_ID @@{job} @@{args} line $ln: $BASH_COMMAND" && PAGED=1 || true
}
# Ships the complete lines written since the last accepted batch; `final` also ships a partial last
# line. Returns 0 only when something was shipped. The lock keeps its three callers from shipping one
# range twice. Lines are cut at 250 bytes so 3000 of them stay under PutLogEvents' 1 MiB limit.
# Output of the calls goes to log-ship.err: this shell's stdout is the very file being shipped.
_ship_logs() {
  local final="${1:-}" offset next
  {
  command -v flock >/dev/null 2>&1 && flock -w 70 9
  if [ ! -f "$CRUCIBLE_STATE_DIR/log-stream" ]; then
    timeout 60 aws logs create-log-group --log-group-name @@{log_group} >/dev/null 2>>"$CRUCIBLE_STATE_DIR/log-ship.err" || true
    timeout 60 aws logs put-retention-policy --log-group-name @@{log_group} --retention-in-days 90 >/dev/null 2>>"$CRUCIBLE_STATE_DIR/log-ship.err" || true
    timeout 60 aws logs create-log-stream --log-group-name @@{log_group} --log-stream-name "$INSTANCE_ID" >/dev/null 2>>"$CRUCIBLE_STATE_DIR/log-ship.err" || true
  fi
  offset=$(cat "$CRUCIBLE_STATE_DIR/log-offset" 2>/dev/null || echo 0)
  next=$(python3 -c 'import json,sys,time; t=int(time.time()*1000); o=int(sys.argv[3]); d=open(sys.argv[1],errors="replace").read(); L=d.splitlines(); L=L if (sys.argv[4] or d.endswith("\n")) else L[:-1]; P=L[o:o+3000]; P and json.dump([{"timestamp":t,"message":(l.encode("utf-8")[:250].decode("utf-8","ignore") or " ")} for l in P],open(sys.argv[2],"w")); print(o+len(P))' "$LOG" "$CRUCIBLE_STATE_DIR/log-events.json" "$offset" "$final" || true)
  if [ -z "$next" ] || [ "$next" = "$offset" ]; then return 1; fi
  timeout 60 aws logs put-log-events --log-group-name @@{log_group} --log-stream-name "$INSTANCE_ID" --log-events "file://$CRUCIBLE_STATE_DIR/log-events.json" >/dev/null 2>>"$CRUCIBLE_STATE_DIR/log-ship.err" || { timeout 60 aws cloudwatch put-metric-data --namespace @@{metric_namespace} --metric-name LogShipFailed --dimensions Job=@@{job} --unit Count --value 1 >/dev/null 2>>"$CRUCIBLE_STATE_DIR/log-ship.err"; return 1; }
  touch "$CRUCIBLE_STATE_DIR/log-stream"
  echo "$next" > "$CRUCIBLE_STATE_DIR/log-offset"
  } 9>"$CRUCIBLE_STATE_DIR/log-ship.lock"
}
# Background loops drop the inherited traps, or a failing command in one would page a failed boot.
_log_shipper() {
  trap - ERR EXIT TERM INT HUP
  set +e
  while :; do sleep 15; while _ship_logs; do :; done; done
}
# The exit record is written after the last log shipment, so its failure is a metric: with the job, and
# without a dimension for the alarm, which cannot read across jobs.
_exit_record_failed() { timeout 60 aws cloudwatch put-metric-data --namespace @@{metric_namespace} --metric-data '[{"MetricName":"DispatchExitRecordFailed","Dimensions":[{"Name":"Job","Value":"@@{job}"}],"Unit":"Count","Value":1},{"MetricName":"DispatchExitRecordFailed","Unit":"Count","Value":1}]' || true; }
# The one way out of the box: record, page, ship, shut down.
_finish() {
  local status="$1" code phase i=0
  trap - ERR EXIT TERM INT HUP
  set +e
  if [ -n "${LOG_SHIPPER_PID:-}" ]; then kill "$LOG_SHIPPER_PID" 2>/dev/null; fi
  if [ -n "${SPOT_WATCHER_PID:-}" ]; then kill "$SPOT_WATCHER_PID" 2>/dev/null; fi
  # reclaimed: relaunched from outside, so no page. job: the job returned. interrupted: a signal came
  # while it ran. bootstrap: it never started.
  if [ -f "$CRUCIBLE_STATE_DIR/spot-notice" ] && [ "${CRUCIBLE_EXIT:-}" != 0 ]; then code="${CRUCIBLE_EXIT:-$status}"; phase=reclaimed; echo "reclaimed by a spot interruption (exit $code): no page; @@{aws_lambda_function_name} re-dispatches this job from the interruption warning"; elif [ -n "${CRUCIBLE_EXIT:-}" ]; then code="$CRUCIBLE_EXIT"; phase=job; elif [ -n "${JOB_STARTED:-}" ]; then code="$status"; phase=interrupted; else code="$status"; phase=bootstrap; fi
  timeout 60 aws cloudwatch put-metric-data --namespace @@{metric_namespace} --metric-name JobExit --dimensions Job=@@{job} --unit None --value "$code" || true
  if [ "$phase" = bootstrap ] && [ "$code" != 0 ] && [ -z "${PAGED:-}" ]; then timeout 60 aws sns publish --topic-arn "$CRUCIBLE_PAGES_TOPIC_ARN" --subject "crucible-v2 @@{synthetic_tag}bootstrap FAILED: @@{job}" --message "$INSTANCE_ID @@{job} @@{args} exit $code before the job ran; no ERR trap fired (function-internal, unbound-variable or signal exit); log @@{log_group} $INSTANCE_ID" && PAGED=1 || true; fi
  if [ "$phase" = interrupted ]; then timeout 60 aws sns publish --topic-arn "$CRUCIBLE_PAGES_TOPIC_ARN" --subject "crucible-v2 @@{synthetic_tag}job INTERRUPTED (exit $code): @@{job}" --message "$INSTANCE_ID @@{job} @@{args} signalled during the job (spot reclaim or shutdown), exit $code; log @@{log_group} $INSTANCE_ID; no run manifest was written by this attempt" && PAGED=1 || true; fi
  # Exit 2 is argparse refusing the arguments: the job never ran, which is not a job failure.
  if [ "$phase" = job ] && [ "$code" = 2 ]; then timeout 60 aws sns publish --topic-arn "$CRUCIBLE_PAGES_TOPIC_ARN" --subject "crucible-v2 @@{synthetic_tag}MALFORMED DISPATCH: @@{job}" --message "$INSTANCE_ID @@{job} @@{args} exit 2 (argparse usage error) BEFORE crucible.runner.run_job ever ran; this is a malformed dispatch, not a job failure; no run manifest was written by this attempt; log @@{log_group} $INSTANCE_ID" && PAGED=1 || true; fi
  if [ "$phase" = job ] && [ "$code" != 0 ] && [ "$code" != 2 ]; then timeout 60 aws sns publish --topic-arn "$CRUCIBLE_PAGES_TOPIC_ARN" --subject "crucible-v2 @@{synthetic_tag}job exited $code: @@{job}" --message "$INSTANCE_ID @@{job} @@{args} exit $code; log @@{log_group} $INSTANCE_ID; if no run manifest exists the harness died before writing one" && PAGED=1 || true; fi
  # Backstop for a page SNS refused. After a delivered page it would page the same failure twice.
@@{job_failed_metric}
  # Ship first: the exit record quotes the end of a complete console.
  while [ "$i" -lt 50 ] && _ship_logs final; do i=$((i+1)); done
  R=""; if [ "$phase" = reclaimed ]; then R=--reclaimed; fi
  J=""; if [ -n "${JOB_STARTED:-}" ]; then J=--job-started; fi
  # crucible writes the validated record; the shell writes the same document when it could not, for
  # example because the box died before crucible was installed.
  EXIT_RECORDED=""; if [ -x /opt/crucible/bin/python ] && [ -n "${CRUCIBLE_STORE:-}" ]; then timeout 120 /opt/crucible/bin/python -m crucible.dispatch_exit --dispatch-id @@{dispatch_id} --instance-id "$INSTANCE_ID" --job @@{job} --argv '@@{args}' --exit-code "$code" $R $J --console "$LOG" --log-group @@{log_group} --log-stream "$INSTANCE_ID" --expected-manifest-key-file "$CRUCIBLE_STATE_DIR/manifest-key" --attempts "${CRUCIBLE_DISPATCH_ATTEMPTS:-}" --store "$CRUCIBLE_STORE" && EXIT_RECORDED=1 || { echo "dispatch exit record NOT written by the wheel"; _exit_record_failed; }; fi
  if [ -z "$EXIT_RECORDED" ]; then python3 -c 'import json,sys;c=int(sys.argv[1]);p=sys.argv[2];r=sys.argv[3];g=sys.argv[4];t=None;a=None
try:
 a=json.loads(r) if r else None
except Exception: a=None
try:
 f=open(g,"rb");f.seek(0,2);n=f.tell();f.seek(max(0,n-4000));t=f.read().decode("utf-8","replace")
except Exception: t=None
k="ok" if c==0 else "spot_reclaimed" if p=="reclaimed" else "refused" if c==2 else "failed" if p in ("job","interrupted") else "bootstrap_failed"
d=k=="spot_reclaimed" and (a is None or len(a)<2)
json.dump({"schema_version":"dispatch_exit.v1","dispatch_id":"@@{dispatch_id}","instance_id":sys.argv[5],"job":"@@{job}","argv":sys.argv[6],"exit_code":c,"exit_class":k,"last_error_line":None,"console_tail":t,"log_group":"@@{log_group}","log_stream":sys.argv[5],"expected_manifest_key":None,"manifest_written":False,"redispatch_expected":d,"next_attempt_dispatch_id":("@@{dispatch_id}-r%d"%(len(a)+1) if d and a else None),"attempts":a,"finished_at_utc":sys.argv[7]},sys.stdout)' "$code" "$phase" "${CRUCIBLE_DISPATCH_ATTEMPTS:-}" "$LOG" "$INSTANCE_ID" "@@{args}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | timeout 60 aws s3 cp - @@{exit_record_uri} --content-type application/json || { echo "dispatch exit record NOT written by the shell fallback"; _exit_record_failed; }; fi
  if [ -s "$CRUCIBLE_STATE_DIR/log-ship.err" ]; then echo "log shipping errors (not shipped; I10737):"; tail -n 20 "$CRUCIBLE_STATE_DIR/log-ship.err"; fi
  shutdown -h now
  # In a signal trap bash would otherwise resume the script after this function.
  exit "$code"
}
# A reclaim is announced only in the instance metadata, about two minutes ahead. Mark it, ship the
# log while there is time, then stop the job, or the boot when no job runs yet.
_spot_watcher() {
  trap - ERR EXIT TERM INT HUP
  set +e
  local action_code job_pid
  while :; do
    action_code=$(timeout 5 curl -sf -o /dev/null -w '%{http_code}' -H "X-aws-ec2-metadata-token: $(timeout 5 curl -sfX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/spot/instance-action || echo 000)
    if [ "$action_code" = "200" ]; then
      touch "$CRUCIBLE_STATE_DIR/spot-notice"
      echo "spot interruption notice received on $INSTANCE_ID; the dispatcher re-dispatches this job"
      _ship_logs
      job_pid=$(cat "$CRUCIBLE_STATE_DIR/job.pid" 2>/dev/null)
      if [ -n "$job_pid" ]; then kill -TERM "$job_pid" 2>/dev/null; else kill -TERM $$; fi
      return 0
    fi
    sleep 5
  done
}
# Single quotes: the values are read when a trap fires.
trap '_page $LINENO' ERR
trap '_finish $?' EXIT
trap '_finish 143' TERM INT HUP
# Both loops run from here, so a reclaim during the install leaves a log and stops the boot.
_log_shipper &
LOG_SHIPPER_PID=$!
_spot_watcher &
SPOT_WATCHER_PID=$!
export CRUCIBLE_LIFECYCLE=$(@@{imds_get}/instance-life-cycle || echo unknown)
# Declared, because not every AWS client falls back to the instance metadata for its region.
export AWS_DEFAULT_REGION=@@{job_region}
export AWS_REGION=$AWS_DEFAULT_REGION
# Its presence tells crucible.runner that a reclaimed box is relaunched from outside.
export CRUCIBLE_DISPATCH_ATTEMPTS='@@{attempts}'
export CRUCIBLE_INSTANCE_TYPE=$(@@{imds_get}/instance-type || echo unknown)
export CRUCIBLE_STORE=s3://@@{store_bucket}/crucible
export CRUCIBLE_ARCTIC_BUCKET=@@{data_bucket}
export CRUCIBLE_UNIVERSE_URI=@@{job_universe_uri}
@@{replay_store}
export CRUCIBLE_RUN_MODE=live
@@{llm_cap}
@@{environment_name}
export CRUCIBLE_MUTED_TOPIC_ARN=@@{muted_topic_arn}
# The last segment of a topic ARN is its name.
export CRUCIBLE_PAGES_TOPIC=${CRUCIBLE_PAGES_TOPIC_ARN##*:}
export CRUCIBLE_MUTED_TOPIC=${CRUCIBLE_MUTED_TOPIC_ARN##*:}
export CRUCIBLE_LIQUIDITY_FLOOR_USD=@@{liquidity_floor_usd}
export CRUCIBLE_CLOUDTRAIL_ARCHIVE=@@{cloudtrail_archive_uri}
@@{crucible_release}
export CRUCIBLE_RELEASE_SHA=$SHA
export CRUCIBLE_CODE_SHA=$SHA
# Offline install from the hash-locked wheelhouse the release names: objects are fetched by the names
# in the record and checked against its hashes. There is no fallback to a package index.
aws s3 cp s3://@@{store_bucket}/crucible/releases/$SHA/release.json /tmp/crucible-release.json
WHEEL_FILENAME=$(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); w=r.get("wheelhouse") or sys.exit("release "+str(r.get("sha"))+" ("+str(r.get("schema_version"))+") publishes no wheelhouse. Boxes install offline from a hash-locked wheelhouse only and never fall back to PyPI (alpha-engine-config-I10812). Fix: crucible release.pin a release that carries one (any release deployed since the wheelhouse landed), or merge to crucible main so deploy.yml publishes a new one. Re-deploying this sha cannot add one: its release.json is immutable."); d=sys.argv[2]; open(d+".files","w").write("".join(n+"\n" for n in [x["filename"] for x in w["wheels"]]+[w["lock_filename"]])); open(d+".sha256","w").write("".join("%s  %s/%s\n"%(x["sha256"],d,x["filename"]) for x in w["wheels"]+[{"sha256":w["lock_sha256"],"filename":w["lock_filename"]}])+"%s  /tmp/%s\n"%(r["wheel_sha256"],r["wheel_filename"])); e=",".join(w["extras"]); open(d+".requirements.txt","w").write("crucible%s @ file:///tmp/%s --hash=sha256:%s\n"%("["+e+"]" if e else "",r["wheel_filename"],r["wheel_sha256"])); open(d+".digest","w").write(w["digest"]); print(r["wheel_filename"])' /tmp/crucible-release.json /tmp/crucible-wheelhouse)
mkdir -p /tmp/crucible-wheelhouse
xargs -P 8 -I{} aws s3 cp --only-show-errors s3://@@{store_bucket}/crucible/releases/$SHA/wheelhouse/{} /tmp/crucible-wheelhouse/{} < /tmp/crucible-wheelhouse.files
aws s3 cp "s3://@@{store_bucket}/crucible/releases/$SHA/$WHEEL_FILENAME" "/tmp/$WHEEL_FILENAME"
sha256sum --check --strict --quiet /tmp/crucible-wheelhouse.sha256
# Assigned before the export: `export X=$(...)` would hide a failed read.
WHEELHOUSE_DIGEST=$(cat /tmp/crucible-wheelhouse.digest)
export CRUCIBLE_WHEELHOUSE_DIGEST=$WHEELHOUSE_DIGEST
# The run record names the release manifest in force. An unreadable pointer leaves it unset, so the run
# counts as unknown rather than under a wrong digest.
rm -f /tmp/crucible-release-pointer.json; timeout 60 aws s3 cp --only-show-errors '@@{release_pointer_uri}' /tmp/crucible-release-pointer.json 2>/dev/null || rm -f /tmp/crucible-release-pointer.json
RELEASE_MANIFEST=$(python3 -c '@@{release_pointer_digest}' /tmp/crucible-release-pointer.json '@@{release_pointer_uri}')
if [ -n "$RELEASE_MANIFEST" ]; then export CRUCIBLE_RELEASE_MANIFEST=$RELEASE_MANIFEST; echo "release manifest $RELEASE_MANIFEST"; else echo "no readable release pointer at @@{release_pointer_uri}; CRUCIBLE_RELEASE_MANIFEST left unset"; fi
@@{candidate_confirmed}
# libgomp: LightGBM's Linux wheel links it.
dnf install -y python3.12 python3.12-pip libgomp
python3.12 -m venv /opt/crucible
/opt/crucible/bin/python --version | grep -q "^Python 3\.12\." || { echo "venv built with the wrong interpreter" >&2; false; }
/opt/crucible/bin/pip install --quiet --no-index --find-links /tmp/crucible-wheelhouse --require-hashes -r /tmp/crucible-wheelhouse/requirements.lock.txt -r /tmp/crucible-wheelhouse.requirements.txt
/opt/crucible/bin/pip check
@@{trader_wheel}
# LLM calls refuse to run without the secret scan: its binary, checked by hash, and its rule files,
# copied unchanged because one extends the other by relative path.
GLURL=https://github.com/gitleaks/gitleaks/releases/download/v@@{gitleaks_version}/gitleaks_@@{gitleaks_version}_linux_x64.tar.gz
curl -fsSL "$GLURL" -o /tmp/gitleaks.tar.gz
echo "@@{gitleaks_sha256}  /tmp/gitleaks.tar.gz" | sha256sum -c -
tar -xzf /tmp/gitleaks.tar.gz -C /tmp gitleaks
install -o root -g root -m 755 /tmp/gitleaks /usr/local/bin/gitleaks
mkdir -p /opt/llm-routing
aws s3 cp s3://@@{store_bucket}/crucible/llm-routing/gitleaks-egress.toml /opt/llm-routing/gitleaks-egress.toml
aws s3 cp s3://@@{store_bucket}/crucible/llm-routing/gitleaks-custom.toml /opt/llm-routing/gitleaks-custom.toml
export KREPIS_GITLEAKS_DIR=/opt/llm-routing
aws s3 cp @@{model_registry_uri} /opt/llm-routing/LLM_MODEL_REGISTRY.yaml
export LLM_MODEL_REGISTRY_PATH=/opt/llm-routing/LLM_MODEL_REGISTRY.yaml
# Both or neither: the cost sink refuses half a configuration.
export KREPIS_COST_SINK_BUCKET=@@{cost_sink_bucket}
export KREPIS_COST_SINK_PREFIX=@@{cost_sink_prefix}
export KREPIS_ROUTER_CREDENTIAL_SECRET=@@{router_consumer_secret_name}
export KREPIS_EXEC_CONTEXT=ec2
export KREPIS_LITELLM_PROXY_URL=@@{router_edge_url}
# Proves the scan, the cost sink and the model registry load before the job starts. Makes no model call.
/opt/crucible/bin/python -c "import shutil,sys;import krepis.session_dlp as d;import krepis.cost_sink as c;e=d._verify_gitleaks_config_chain();sys.exit('DLP preflight: '+e) if e else None;sys.exit('DLP preflight: scanning is disabled') if not d.dlp_enabled() else None;sys.exit('DLP preflight: gitleaks binary not on PATH') if not shutil.which('gitleaks') else None;sys.exit('cost sink preflight: default_sink_from_env() returned None') if c.default_sink_from_env() is None else None;import crucible.llm as l;print(l.registry_preflight())"
# From here a non-zero exit is the job's, not the boot's: _finish pages it under its own name.
trap - ERR
set +e
@@{job_command} @@{job} @@{args} &
CRUCIBLE_JOB_PID=$!
# The watcher runs in a subshell and cannot see the variable.
echo "$CRUCIBLE_JOB_PID" > "$CRUCIBLE_STATE_DIR/job.pid"
JOB_STARTED=1
wait "$CRUCIBLE_JOB_PID"
CRUCIBLE_EXIT=$?
kill "$SPOT_WATCHER_PID" 2>/dev/null || true
set -e
echo "crucible @@{job} exited $CRUCIBLE_EXIT"
exit 0
