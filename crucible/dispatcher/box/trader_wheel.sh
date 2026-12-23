# A trader job runs from the wheel the release manifest names, checked against that manifest's hash and
# installed offline. No manifest, no valid field or a wrong hash refuses the boot. There is no fallback.
[ -n "${RELEASE_MANIFEST:-}" ] || { echo "trader.* refuses: no release manifest digest, so no crucible_trader wheel to install" >&2; false; }
timeout 60 aws s3 cp --only-show-errors @@{release_store}/releases/manifests/$RELEASE_MANIFEST.json /tmp/crucible-release-manifest.json
echo "$RELEASE_MANIFEST  /tmp/crucible-release-manifest.json" | sha256sum --check --strict --quiet -
TRADER_WHEEL_SHA256=$(python3 -c 'import json,re,sys
d=json.load(open(sys.argv[1]));w=d.get("crucible_trader_wheel_sha256")
if d.get("schema")!="release_manifest.v1" or not isinstance(w,str) or not re.fullmatch("[0-9a-f]{64}",w): sys.exit("trader.* refuses: the release manifest names no valid crucible_trader_wheel_sha256")
print(w)
' /tmp/crucible-release-manifest.json)
mkdir -p /tmp/crucible-trader-wheel; timeout 60 aws s3 cp --only-show-errors @@{release_store}/trader-wheels/$TRADER_WHEEL_SHA256/SHA256SUMS /tmp/crucible-trader-wheel/SHA256SUMS
TRADER_WHEEL=$(python3 -c 'import re,sys
l=open(sys.argv[1]).read().splitlines();m=re.fullmatch("([0-9a-f]{64})  (crucible_trader-[0-9][0-9A-Za-z.+]*-py3-none-any[.]whl)",l[0]) if len(l)==1 else None
if not m or m[1]!=sys.argv[2]: sys.exit("trader.* refuses: SHA256SUMS does not name exactly one crucible_trader wheel at the manifest sha256")
print(m[2])
' /tmp/crucible-trader-wheel/SHA256SUMS "$TRADER_WHEEL_SHA256")
timeout 120 aws s3 cp --only-show-errors "@@{release_store}/trader-wheels/$TRADER_WHEEL_SHA256/$TRADER_WHEEL" "/tmp/crucible-trader-wheel/$TRADER_WHEEL"
echo "$TRADER_WHEEL_SHA256  /tmp/crucible-trader-wheel/$TRADER_WHEEL" | sha256sum --check --strict --quiet -
/opt/crucible/bin/pip install --quiet --no-index --no-deps "/tmp/crucible-trader-wheel/$TRADER_WHEEL"
/opt/crucible/bin/pip check
export CRUCIBLE_TRADER_STORE_URI=s3://@@{store_bucket}/crucible
echo "crucible_trader wheel $TRADER_WHEEL_SHA256 installed"
