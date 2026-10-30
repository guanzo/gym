#!/usr/bin/env bash
# Builds the `paint` and `tools` groups from the fork's own justfiles, so they match local: trellis2_paint
# (texturing, also SegviGen's base) and animation_tools (reduce, normal bake; Blender backend).
# Needs a host driver >= CUDA 12.8 (the locks pin torch 2.8/cu129); pod.py up filters for it.
set -euxo pipefail
source /opt/remote/env.sh
command -v just >/dev/null || curl -fsSL https://just.systems/install.sh | bash -s -- --to $SEG/bin
uv python install 3.11
export ASSETS_STUDIO_GPU_SHELL=env MAX_JOBS=${MAX_JOBS:-8}

cd $STUDIO/model_servers/trellis2_paint
just setup
just download

cd $STUDIO/model_servers/animation_tools
just setup
b=$SEG/cache/blender/blender-4.5.15-linux-x64
[ -x $b/blender ] || { mkdir -p $SEG/cache/blender
  curl -fsSL https://download.blender.org/release/Blender4.5/blender-4.5.15-linux-x64.tar.xz | tar -xJ -C $SEG/cache/blender; }
ln -sfn $b/blender $SEG/bin/blender
apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxext6 libxfixes3 >/dev/null  # Blender headless libs
blender -b --version | head -1
$SEG/cache/venvs/trellis2_paint/bin/python -c "import torch, flex_gemm, cumesh, o_voxel, nvdiffrast; print('paint ok', torch.__version__, torch.cuda.is_available())"
