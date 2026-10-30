#!/usr/bin/env bash
# Runs on a fresh pod: install rclone and zstd, then stream each group's tarball from R2 into /opt/seg.
# PULL="base seg" limits the pull; default is every group R2 has.
set -euo pipefail
source /opt/remote/env.sh

# libOpenGL: pymeshlab's plugins need it. The X libs: headless Blender (tools group).
if ! command -v zstd >/dev/null || [ ! -e /usr/lib/x86_64-linux-gnu/libXrender.so.1 ]; then
  apt-get -qq update && apt-get -qq install -y zstd unzip libopengl0 libgl1 libxi6 libxkbcommon0 libsm6 libxrender1     libxext6 libxfixes3 libegl1 libusb-1.0-0 >/dev/null
fi
# The image's /usr/bin/rclone (1.58) predates the Cloudflare provider.
if [ ! -x /usr/local/bin/rclone ]; then
  curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip
  unzip -qjo /tmp/rclone.zip '*/rclone' -d /usr/local/bin && rm /tmp/rclone.zip
fi

# pipeline.py starts model servers through their justfiles; build_paint.sh's copy isn't in any tarball.
command -v just >/dev/null || python3 -m pip install -q rust-just

groups=${PULL-$({ rclone lsf "$BUCKET/env/" 2>/dev/null || true; } | sed -n 's/\.tar\.zst$//p' | tr '\n' ' ')}
start=$SECONDS
for g in $groups; do
  t=$SECONDS
  rclone cat --multi-thread-streams 16 "$BUCKET/env/$g.tar.zst" | zstd -d -T0 | tar -x -C /
  echo "pulled $g in $((SECONDS - t)) s"
done
ln -sfn $SEG/hf-seg/sonata /root/sonata  # P3-SAM hardcodes this download root
# build_paint.sh's links in $SEG/bin aren't packed; animation_tools looks for blender there.
b=$SEG/cache/blender/blender-4.5.15-linux-x64/blender
[ -x $b ] && ln -sfn $b $SEG/bin/blender
mkdir -p /opt/seg/remote && cp -r /opt/remote/. /opt/seg/remote/
echo "bootstrap done in $((SECONDS - start)) s"
