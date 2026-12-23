#!/bin/bash
# The instance's user data: fetch the real bootstrap, check its hash, run it. EC2 limits user data to
# 16,384 bytes, so only this small script goes there, whatever the job.
set -Eeuo pipefail
export CRUCIBLE_PAGES_TOPIC_ARN=@@{pages_topic_arn}
export AWS_DEFAULT_REGION=@@{job_region}
export AWS_REGION=$AWS_DEFAULT_REGION
INSTANCE_ID=$(@@{imds_get}/instance-id || echo unknown)
# Armed before anything that can fail: the bootstrap's own traps do not exist yet.
trap 'timeout 60 aws sns publish --topic-arn "$CRUCIBLE_PAGES_TOPIC_ARN" --subject "crucible-v2 bootstrap FAILED: @@{job} (fetch)" --message "$INSTANCE_ID @@{job} @@{args} could not fetch or verify its own bootstrap from @@{bootstrap_uri}; @@{after_failed_fetch}; line $LINENO: $BASH_COMMAND" || true; shutdown -h now' ERR
# Fetch and check retry as one unit. Short CLI timeouts let a stalled connection fail and be retried.
_fetch() {
  timeout 40 aws s3 cp --cli-connect-timeout 10 --cli-read-timeout 20 @@{bootstrap_uri} /tmp/crucible-bootstrap.sh &&
    echo "@@{bootstrap_sha256}  /tmp/crucible-bootstrap.sh" | sha256sum -c --strict --quiet -
}
# The last attempt is unguarded, so its failure reaches the trap.
_fetch || { sleep 5; _fetch; } || { sleep 15; _fetch; }
chmod +x /tmp/crucible-bootstrap.sh
trap - ERR
exec /tmp/crucible-bootstrap.sh
