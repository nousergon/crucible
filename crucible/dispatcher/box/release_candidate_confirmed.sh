# Refuses when the pointer moved during the boot, and reads production's history for the days before
# this environment had its own.
[ "$RELEASE_MANIFEST" = "$CANDIDATE" ] || { echo "staging refuses: the release pointer moved during bootstrap ($CANDIDATE then ${RELEASE_MANIFEST:-unset})" >&2; false; }
export CRUCIBLE_READ_THROUGH_URI=@@{release_store} CRUCIBLE_READ_THROUGH_BEFORE=@@{read_through_before}
