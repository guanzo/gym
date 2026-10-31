# Sourced by every remote script. Everything we build lives under /opt/seg so one tarball per group restores it.
# SSH sessions don't inherit pod env (/etc/rp_environment only carries RUNPOD_*); read it from PID 1.
# Values already exported in the session win, so a running pod can be handed new keys.
while IFS= read -r -d '' kv; do case $kv in R2_*=*|B2_*=*) k=${kv%%=*}; [ -n "${!k:-}" ] || export "$kv";; esac; done < /proc/1/environ
export SEG=/opt/seg
export UV_PYTHON_INSTALL_DIR=$SEG/python
export UV_CACHE_DIR=/tmp/uv-cache
export PATH=$SEG/bin:$PATH
# Ampere (A40, A6000, 3090), A100, Ada (4090, L40S), Hopper. Blackwell needs torch >= 2.7, which these envs predate.
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
export MAX_JOBS=${MAX_JOBS:-$(nproc)}
# R2: free egress, so every pod start's pull costs nothing.
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare RCLONE_CONFIG_R2_REGION=auto   RCLONE_CONFIG_R2_ENDPOINT=https://65a97664959c6fec29dca9f3ef328983.r2.cloudflarestorage.com   RCLONE_CONFIG_R2_ACCESS_KEY_ID="${R2_ACCESS_KEY_ID:-}" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="${R2_SECRET_ACCESS_KEY:-}"   RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
export BUCKET=r2:guanzo/runpod

# Paths each group owns; pack.sh tars exactly these.
declare -A GROUP_PATHS=(
  [base]="$SEG/bin $SEG/python $SEG/remote"
  [seg]="$SEG/venvs/seg $SEG/src/Hunyuan3D-Part $SEG/src/PartField $SEG/hf-seg"
  [gen]="$SEG/cache/venvs/hunyuan3d21 $SEG/cache/hunyuan3d-source $SEG/cache/u2net $SEG/hf-gen"
  [paint]="$SEG/cache/venvs/trellis2_paint $SEG/cache/trellis2-source $SEG/cache/trellis2-paint $SEG/cache/trellis2-paint-native"
  [tools]="$SEG/cache/venvs/animation_tools $SEG/cache/blender"
  [segvigen]="$SEG/src/SegviGen $SEG/hf-trellis2"  # runs in the paint venv; needs the paint group
  [klein]="$SEG/hf-klein"  # gated weights; pods have no HF token, so packed by scripts/klein_upload.sh
)

venv() { source "$SEG/venvs/$1/bin/activate"; export HF_HOME=$SEG/hf-$2; }

# Local pipeline layout: ~/.cache/assets-studio, and the fork's code at ~/workspace/gym/assets_studio (pod.py up
# copies it fresh each start), so scripts/pipeline.py and the justfiles run unchanged.
mkdir -p $SEG/cache /root/.cache && ln -sfn $SEG/cache /root/.cache/assets-studio
export STUDIO=/root/workspace/gym/assets_studio BLENDER=$SEG/bin/blender
export HF_HOME=${HF_HOME:-$SEG/hf-gen}
