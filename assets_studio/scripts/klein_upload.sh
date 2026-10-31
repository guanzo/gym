#!/usr/bin/env bash
# One-off: packs the gated FLUX Klein weights (no prompt upsampler) as R2 env group `klein`, so pods need no HF login.
set -eu
d=$(ls -d ~/.cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein/snapshots/* | head -1)
rm -rf /tmp/kp; mkdir -p /tmp/kp/opt/seg
ln -s "$d" /tmp/kp/opt/seg/hf-klein-src
mkdir -p /tmp/kp/opt/seg/hf-klein
for p in "$d"/*; do ln -s "$p" /tmp/kp/opt/seg/hf-klein/; done
rm /tmp/kp/opt/seg/hf-klein-src
tar -C /tmp/kp -chf - opt/seg/hf-klein | zstd -1 -T0 > /tmp/klein.tar.zst
ls -la /tmp/klein.tar.zst
k() { grep "^$1=" /mnt/c/Users/Eric/workspace/mule/.env | cut -d= -f2- | tr -d "\"'\r"; }
export R2_ACCESS_KEY_ID=$(k R2_ACCESS_KEY_ID) R2_SECRET_ACCESS_KEY=$(k R2_SECRET_ACCESS_KEY)
timeout 5400 ~/.local/bin/uv run -q --no-project --with boto3 python - <<'PY'
import boto3, os
from boto3.s3.transfer import TransferConfig
s3 = boto3.client("s3", endpoint_url="https://65a97664959c6fec29dca9f3ef328983.r2.cloudflarestorage.com", region_name="auto",
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])
s3.upload_file("/tmp/klein.tar.zst", "guanzo", "runpod/env/klein.tar.zst", Config=TransferConfig(multipart_chunksize=128*2**20, max_concurrency=8))
print("uploaded", flush=True)
PY
rm -f /tmp/klein.tar.zst
