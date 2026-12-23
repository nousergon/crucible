# Production runs the crucible release the store currently points to.
SHA=$(aws s3 cp s3://@@{store_bucket}/crucible/releases/current - | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
