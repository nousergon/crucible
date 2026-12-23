# Outside production the box installs the crucible that the candidate manifest names: the current-release
# pointer moves on every push, so a run bound to a manifest would otherwise run other code.
rm -f /tmp/crucible-candidate-pointer.json; timeout 60 aws s3 cp --only-show-errors '@@{release_pointer_uri}' /tmp/crucible-candidate-pointer.json; CANDIDATE=$(python3 -c '@@{release_pointer_digest}' /tmp/crucible-candidate-pointer.json '@@{release_pointer_uri}')
[ -n "$CANDIDATE" ] || { echo "staging refuses: no readable release pointer, so no candidate crucible to install" >&2; false; }
timeout 60 aws s3 cp --only-show-errors @@{release_store}/releases/manifests/$CANDIDATE.json /tmp/crucible-candidate-manifest.json && echo "$CANDIDATE  /tmp/crucible-candidate-manifest.json" | sha256sum --check --strict --quiet -
SHA=$(python3 -c 'import json,re,sys
d=json.load(open(sys.argv[1]));s=(d.get("repos") or {}).get("crucible")
if d.get("schema")!="release_manifest.v1" or not isinstance(s,str) or not re.fullmatch("[0-9a-f]{40}",s): sys.exit("staging refuses: the release manifest names no valid repos.crucible sha")
print(s)
' /tmp/crucible-candidate-manifest.json)
