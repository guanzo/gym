#!/usr/bin/env bash
# Image edits with FLUX Klein on a pod. usage: klein_pod.sh <run_name> <views_dir with front,left,back,right.png> <prompt.txt> [seed...]
# One reference per view: with the smooth front as a second reference, the output turns into the front view.
# Outputs: ~/asset-runs/<run_name>/s<seed>/<view>.png. Pod shuts down on exit; every step has a time limit.
set -u
NAME=$1; VIEWS=$2; PROMPT=$3; shift 3; SEEDS=${*:-7}
export SHAPE_VIEWS=/tmp/kleinin SHAPE_OUT=~/asset-runs/$NAME; mkdir -p "$SHAPE_OUT"
rm -rf /tmp/kleinin; mkdir -p /tmp/kleinin; cp "$VIEWS"/{front,left,back,right}.png "$PROMPT" /tmp/kleinin/
cp "$(dirname "$0")/try_flux3_klein.py" /tmp/kleinin/
[ -f /tmp/klein_freeze.txt ] || ~/.local/bin/uv pip freeze --python ~/.cache/assets-studio/venvs/flux3_klein/bin/python > /tmp/klein_freeze.txt
cp /tmp/klein_freeze.txt /tmp/kleinin/freeze.txt
P=$(basename "$PROMPT")
cd ~/workspace/gym/assets_studio
k() { grep "^$1=" /mnt/c/Users/Eric/workspace/mule/.env | cut -d= -f2- | tr -d "\"'\r"; }
export R2_ACCESS_KEY_ID=$(k R2_ACCESS_KEY_ID) R2_SECRET_ACCESS_KEY=$(k R2_SECRET_ACCESS_KEY)
K="export R2_ACCESS_KEY_ID=$R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY=$R2_SECRET_ACCESS_KEY"
cat > /tmp/klein_r2.py <<'PY'
import boto3, os, sys, glob
s3 = boto3.client("s3", endpoint_url="https://65a97664959c6fec29dca9f3ef328983.r2.cloudflarestorage.com", region_name="auto",
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])
B = "guanzo"; IN = "runpod/tmp/kleinin/"; OUT = "runpod/tmp/kleinout/"
if sys.argv[1] == "up":
    for p in (IN, OUT):
        for o in s3.list_objects_v2(Bucket=B, Prefix=p).get("Contents", []): s3.delete_object(Bucket=B, Key=o["Key"])
    for f in sorted(glob.glob("/tmp/kleinin/*")): s3.upload_file(f, B, IN + os.path.basename(f)); print("up", f, flush=True)
else:
    for o in s3.list_objects_v2(Bucket=B, Prefix=OUT).get("Contents", []):
        p = os.environ["SHAPE_OUT"] + "/" + o["Key"][len(OUT):]; os.makedirs(os.path.dirname(p), exist_ok=True)
        s3.download_file(B, o["Key"], p); print("got", p, flush=True)
PY
timeout 300 ~/.local/bin/uv run -q --no-project --with boto3 python /tmp/klein_r2.py up || { echo "r2 up failed"; exit 1; }
trap 'python3 runpod/pod.py down 2>&1 | tail -1' EXIT
ok=0
for sec in "" "--secure"; do
  echo "$(date +%T) up $sec"
  timeout 420 python3 runpod/pod.py up --bare --disk 80 --gpu "NVIDIA L40S,NVIDIA GeForce RTX 4090,NVIDIA RTX 6000 Ada Generation,NVIDIA L40,NVIDIA A40,NVIDIA RTX A6000,NVIDIA GeForce RTX 3090" $sec > /tmp/klein_up.log 2>&1
  tail -2 /tmp/klein_up.log
  # A pod with a dead GPU otherwise costs the whole pull before it fails.
  grep -q '^ready:' /tmp/klein_up.log && timeout 60 python3 runpod/pod.py ssh 'nvidia-smi -L | grep -q GPU' && { ok=1; break; }
  python3 runpod/pod.py down 2>&1 | tail -1
done
[ $ok = 1 ] || { echo "no pod"; exit 1; }
echo "$(date +%T) pulling base klein"
timeout 2400 python3 runpod/pod.py ssh "PULL='base klein' bash /opt/remote/bootstrap.sh 2>&1 | grep -E 'pulled|bootstrap done'; ls /opt/seg/hf-klein" || { echo "pull failed"; exit 1; }
echo "$(date +%T) fetching inputs"
timeout 180 python3 runpod/pod.py ssh "$K; source /opt/remote/env.sh; mkdir -p /root/in; rclone copy r2:guanzo/runpod/tmp/kleinin /root/in && ls /root/in" || { echo "fetch failed"; exit 1; }
echo "$(date +%T) installing packages"
timeout 900 python3 runpod/pod.py ssh "pip install -q uv; uv venv -q --python 3.11 /root/k && uv pip install -q --python /root/k/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 -r /root/in/freeze.txt && /root/k/bin/python -c 'import diffusers,torch;print(diffusers.__version__,torch.cuda.is_available())'" || { echo "install failed"; exit 1; }
for s in $SEEDS; do
  for v in ${KLEIN_VIEWS:-front left back right}; do
    r="/root/in/$v.png"
    echo "$(date +%T) seed $s $v"
    timeout 420 python3 runpod/pod.py ssh "cd /root/in && export KLEIN_WEIGHTS=/opt/seg/hf-klein HF_HUB_OFFLINE=1; mkdir -p /root/out/s$s; timeout 390 /root/k/bin/python -u try_flux3_klein.py $P /root/w $r --seeds $s 2>&1 | tail -2; mv /root/w/klein_seed$s.png /root/out/s$s/$v.png" || echo "seed $s $v failed"
  done
done
echo "$(date +%T) uploading"
timeout 300 python3 runpod/pod.py ssh "$K; source /opt/remote/env.sh; rclone copy /root/out r2:guanzo/runpod/tmp/kleinout && rclone lsf -R r2:guanzo/runpod/tmp/kleinout" || echo "upload failed"
python3 runpod/pod.py down 2>&1 | tail -1
timeout 300 ~/.local/bin/uv run -q --no-project --with boto3 python /tmp/klein_r2.py down
python3 runpod/pod.py status
echo "$(date +%T) done"
