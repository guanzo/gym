#!/usr/bin/env bash
# pack.sh <group>...: stream each group's paths to R2 as one zstd tarball, replacing the old one.
set -euo pipefail
source /opt/remote/env.sh
mkdir -p $SEG/remote && cp -r /opt/remote/. $SEG/remote/
for g in "$@"; do
  t=$SECONDS
  # shellcheck disable=SC2086
  tar -c -P ${GROUP_PATHS[$g]} | zstd -3 -T0 | rclone rcat --s3-chunk-size 200M "$BUCKET/env/$g.tar.zst"
  echo "packed $g in $((SECONDS - t)) s: $(rclone size "$BUCKET/env/$g.tar.zst" | tail -1)"
done
