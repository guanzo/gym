#!/usr/bin/env bash
# Dressed figure on a rented pod: shape, reduce, four-view paint (scripts/pipeline.py). usage: garment_pod.sh <run_name> <views_dir with ref_{front,left,back,right}.png> [faces]
# Outputs land in ~/asset-runs/<run_name>/. Pod shuts down on exit; every step has a time limit.
set -u
NAME=$1; VIEWS=$2; FACES=${3:-5000}
OUT=~/asset-runs/$NAME; mkdir -p "$OUT"
for v in front left back right; do [ -f "$VIEWS/ref_$v.png" ] || { echo "missing ref_$v.png"; exit 1; }; done
cd ~/workspace/gym/assets_studio
k() { grep "^$1=" /mnt/c/Users/Eric/workspace/mule/.env | cut -d= -f2- | tr -d "\"'\r"; }
K="export R2_ACCESS_KEY_ID=$(k R2_ACCESS_KEY_ID) R2_SECRET_ACCESS_KEY=$(k R2_SECRET_ACCESS_KEY)"
export R2_ACCESS_KEY_ID=$(k R2_ACCESS_KEY_ID) R2_SECRET_ACCESS_KEY=$(k R2_SECRET_ACCESS_KEY) SHAPE_NAME=$NAME
export SHAPE_VIEWS=$VIEWS SHAPE_OUT=$OUT
cat > /tmp/garment_r2.py <<'PY'
import boto3, os, sys, glob
s3 = boto3.client("s3", endpoint_url="https://65a97664959c6fec29dca9f3ef328983.r2.cloudflarestorage.com", region_name="auto",
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])
B = "guanzo"; IN = "runpod/tmp/garmentin/"; OUT = "runpod/tmp/garmentout/"
if sys.argv[1] == "up":
    for p in (IN, OUT):
        for o in s3.list_objects_v2(Bucket=B, Prefix=p).get("Contents", []): s3.delete_object(Bucket=B, Key=o["Key"])
    for f in sorted(glob.glob(os.environ["SHAPE_VIEWS"] + "/ref_*.png")): s3.upload_file(f, B, IN + os.path.basename(f)); print("up", f, flush=True)
else:
    for o in s3.list_objects_v2(Bucket=B, Prefix=OUT).get("Contents", []):
        p = os.environ["SHAPE_OUT"] + "/" + o["Key"][len(OUT):]; os.makedirs(os.path.dirname(p), exist_ok=True)
        s3.download_file(B, o["Key"], p); print("got", p, flush=True)
PY
timeout 300 ~/.local/bin/uv run -q --no-project --with boto3 python /tmp/garment_r2.py up || { echo "r2 up failed"; exit 1; }
trap 'python3 runpod/pod.py down 2>&1 | tail -1' EXIT
ok=0
for sec in "" "--secure"; do
  echo "$(date +%T) up $sec"
  timeout 420 python3 runpod/pod.py up --bare --gpu "NVIDIA L40S,NVIDIA A40,NVIDIA RTX A6000,NVIDIA GeForce RTX 3090,NVIDIA GeForce RTX 4090,NVIDIA RTX 6000 Ada Generation,NVIDIA L40,NVIDIA RTX A5000" $sec > /tmp/garment_up.log 2>&1
  tail -3 /tmp/garment_up.log
  # A pod with a dead GPU otherwise costs the whole pull before it fails.
  grep -q '^ready:' /tmp/garment_up.log && timeout 60 python3 runpod/pod.py ssh 'nvidia-smi -L | grep -q GPU' && { ok=1; break; }
  python3 runpod/pod.py down 2>&1 | tail -1
done
[ $ok = 1 ] || { echo "no pod"; exit 1; }
echo "$(date +%T) pulling base gen paint tools"
timeout 1500 python3 runpod/pod.py ssh "PULL='base gen paint tools' bash /opt/remote/bootstrap.sh 2>&1 | grep -E 'pulled|bootstrap done'; ls /opt/seg/cache/venvs/hunyuan3d21/bin/python" || { echo "pull failed"; exit 1; }
timeout 120 python3 runpod/pod.py ssh "/opt/seg/cache/venvs/hunyuan3d21/bin/python -c 'import torch; torch.zeros(1).cuda()'" || { echo "gpu failed"; exit 1; }
echo "$(date +%T) fetching inputs"
timeout 180 python3 runpod/pod.py ssh "$K; source /opt/remote/env.sh; mkdir -p /root/in; rclone copy r2:guanzo/runpod/tmp/garmentin /root/in && ls /root/in" || { echo "fetch failed"; exit 1; }
echo "$(date +%T) pipeline"
timeout 1500 python3 runpod/pod.py ssh "source /opt/remote/env.sh; export ASSETS_STUDIO_GPU_SHELL=env U2NET_HOME=/opt/seg/cache/u2net HF_HUB_OFFLINE=1; cd /root/workspace/gym/assets_studio && timeout 1400 python3 scripts/pipeline.py /root/in /root/out --faces $FACES --paint --paint-views average 2>&1 | tail -30" || echo "pipeline failed"
echo "$(date +%T) uploading"
timeout 300 python3 runpod/pod.py ssh "$K; source /opt/remote/env.sh; rclone copy /root/out r2:guanzo/runpod/tmp/garmentout && rclone lsf -R r2:guanzo/runpod/tmp/garmentout" || echo "upload failed"
python3 runpod/pod.py down 2>&1 | tail -1
timeout 300 ~/.local/bin/uv run -q --no-project --with boto3 python /tmp/garment_r2.py down
python3 runpod/pod.py status
echo "$(date +%T) done"
