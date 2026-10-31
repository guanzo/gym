# segvigen_pod.sh <head>...: three SegviGen seeds per head on a rented pod -> ~/asset-runs/hair_split/<head>/raw/.
# Inputs per head: <head>/1_shape.glb and $TESTSET/<head>/labels_front.png. Inputs and outputs go through R2; the pod
# always goes down (trap), and every step has a timeout. Then: py.sh import_sv.py <head>.
HEADS="$*"; [ -n "$HEADS" ] || { echo "usage: segvigen_pod.sh <head>..."; exit 1; }
# BENCH=cloth takes outfits from ~/asset-runs/cloth_split/ and each one's front label image.
if [ "$BENCH" = cloth ]; then T=${TESTSET:-/mnt/e/workspace/mule/worktrees/new-npc/.local/cloth_look/testset}; R=~/asset-runs/cloth_split; L=label_front.png
else T=${TESTSET:-/mnt/e/workspace/mule/worktrees/new-npc/.local/hair_look/testset}; R=~/asset-runs/hair_split; L=labels_front.png; fi
export SV_ROOT=$R
for h in $HEADS; do [ -f $R/$h/1_shape.glb ] && [ -f $T/$h/$L ] || { echo "missing inputs for $h"; exit 1; }; done
set -a; . ~/.config/secrets.env; set +a
rm -rf /tmp/svin; mkdir -p /tmp/svin; for h in $HEADS; do cp $R/$h/1_shape.glb /tmp/svin/$h.glb; cp $T/$h/$L /tmp/svin/$h.png; done
cp ~/workspace/gym/assets_studio/runpod/remote/segvigen_run.py /tmp/svin/
cat > /tmp/r2.py <<'PY'
import boto3, os, sys, glob
s3 = boto3.client("s3", endpoint_url="https://65a97664959c6fec29dca9f3ef328983.r2.cloudflarestorage.com", region_name="auto",
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])
B = "guanzo"; R = os.environ["SV_ROOT"]
if sys.argv[1] == "up":
    for p in ("runpod/tmp/svin/", "runpod/tmp/svout/"):
        for o in s3.list_objects_v2(Bucket=B, Prefix=p).get("Contents", []): s3.delete_object(Bucket=B, Key=o["Key"])
    for f in sorted(glob.glob("/tmp/svin/*")): s3.upload_file(f, B, "runpod/tmp/svin/" + os.path.basename(f)); print("up", os.path.basename(f), flush=True)
else:
    for o in s3.list_objects_v2(Bucket=B, Prefix="runpod/tmp/svout/").get("Contents", []):
        n = os.path.basename(o["Key"]); h = n[3:].rsplit("_s", 1)[0]
        os.makedirs(f"{R}/{h}/raw", exist_ok=True); s3.download_file(B, o["Key"], f"{R}/{h}/raw/{n}"); print("got", n, flush=True)
PY
timeout 600 ~/.local/bin/uv run -q --no-project --with boto3 python /tmp/r2.py up || { echo "r2 up failed"; exit 1; }
cd ~/workspace/gym/assets_studio
# SSH sessions don't inherit pod env: hand the R2 keys to each command
k() { grep "^$1=" /mnt/c/Users/Eric/workspace/mule/.env | cut -d= -f2- | tr -d "\"'\r"; }
K="export R2_ACCESS_KEY_ID=$(k R2_ACCESS_KEY_ID) R2_SECRET_ACCESS_KEY=$(k R2_SECRET_ACCESS_KEY)"
trap 'python3 runpod/pod.py down 2>&1 | tail -1' EXIT
ok=0
for g in "NVIDIA L40S,NVIDIA A40,NVIDIA RTX A6000,NVIDIA GeForce RTX 3090,NVIDIA GeForce RTX 4090,NVIDIA RTX 6000 Ada Generation,NVIDIA L40" "NVIDIA A40,NVIDIA RTX A6000,NVIDIA GeForce RTX 3090,NVIDIA GeForce RTX 4090,NVIDIA L40S,NVIDIA L40,NVIDIA A100 80GB PCIe"; do
  for sec in "" "--secure"; do
    echo "$(date +%T) up $sec"
    timeout 600 python3 runpod/pod.py up --bare --gpu "$g" $sec > /tmp/svup.log 2>&1; tail -3 /tmp/svup.log
    grep -q '^ready:' /tmp/svup.log && { ok=1; break 2; }
    python3 runpod/pod.py down 2>&1 | tail -1
  done
done
[ $ok = 1 ] || { echo "no pod"; exit 1; }
echo "$(date +%T) pulling base paint segvigen"
timeout 1500 python3 runpod/pod.py ssh "PULL='base paint segvigen' bash /opt/remote/bootstrap.sh 2>&1 | grep pulled; ls /opt/seg/cache/venvs/trellis2_paint/bin/python /opt/seg/src/SegviGen >/dev/null" || { echo "pull failed"; exit 1; }
echo "$(date +%T) fetching inputs"
timeout 300 python3 runpod/pod.py ssh "$K; source /opt/remote/env.sh; rclone copy r2:guanzo/runpod/tmp/svin /root/ && ls /root/*.glb" || { echo "fetch failed"; exit 1; }
timeout 3000 python3 runpod/pod.py ssh "$K; cd /root; for s in 1 2 3; do for h in $HEADS; do t=\$SECONDS; SEED=\$s timeout 600 /opt/seg/cache/venvs/trellis2_paint/bin/python /root/segvigen_run.py /root/\$h.glb /root/\$h.png /root/sv_\${h}_s\$s.glb /root/w_\${h}_\$s > /root/\${h}_\$s.log 2>&1; rc=\$?; echo \$(date +%T) \$h seed \$s exit \$rc \$((SECONDS-t)) s; done; done"
echo "$(date +%T) uploading results"
timeout 600 python3 runpod/pod.py ssh "source /opt/remote/env.sh; mkdir -p /root/svout; cp /root/sv_*.glb /root/svout/; rclone copy /root/svout r2:guanzo/runpod/tmp/svout && rclone lsf r2:guanzo/runpod/tmp/svout" || echo "upload failed"
python3 runpod/pod.py down 2>&1 | tail -1
timeout 600 ~/.local/bin/uv run -q --no-project --with boto3 python /tmp/r2.py down
python3 runpod/pod.py status
