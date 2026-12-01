#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
tag=deepseek-v4.1-flash-1017-a100-deepinfer:20261201-r10
mkdir -p "$ROOT/validation" "$ROOT/manifests"
base_id=$(docker image inspect --format '{{.Id}}' deepseek-v4.1-flash-1017-a100-deepinfer:20261115-r9)
case "$base_id" in
  "$BASE_IMAGE_ID"|sha256:455b64ede2ce8c3ff7b53b4e0cc717fb2c152e2a7b0d52fdbe17a50c144d5b73|sha256:54faaf3d42e5e0b01ac29e3dcee8dabc57244420548a56b2a52e198afb3baa8c) ;;
  *) fail 'R10 build needs the frozen R9 build image' ;;
esac
docker build --network none --pull=false --progress plain -f "$ROOT/Dockerfile.r10" -t "$tag" "$ROOT" 2>&1 | tee "$ROOT/validation/image-build.log"
actual=$(docker image inspect --format '{{.Id}}' "$tag")
printf 'IMAGE_TAG=%s\nIMAGE_ID=%s\n' "$tag" "$actual" > "$ROOT/manifests/runtime.env"
