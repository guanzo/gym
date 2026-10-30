#!/usr/bin/env bash
# Builds the `gen` group: the local pipeline's four-view shape step (Hunyuan3D-2mv) in the same layout as WSL's
# ~/.cache/assets-studio, so scripts/shape_mv.py runs unchanged. Push rembg's isnet weights from local into $SEG/cache/u2net first.
set -euxo pipefail
source /opt/remote/env.sh

CACHE=$SEG/cache
mkdir -p $CACHE/venvs $CACHE/u2net
[ -x $SEG/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$SEG/bin UV_NO_MODIFY_PATH=1 sh
uv python install 3.11

src=$CACHE/hunyuan3d-source
[ -d $src/.git ] || git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git $src
git -C $src checkout --quiet --detach f8db63096c8282cb27354314d896feba5ba6ff8a  # local pin

[ -d $CACHE/venvs/hunyuan3d21 ] || uv venv -p 3.11 $CACHE/venvs/hunyuan3d21
venv_py=$CACHE/venvs/hunyuan3d21/bin/python
uv pip install --python $venv_py torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# Pins copied from the local venv. Local torch is 2.8/cu129, but RunPod hosts can run 12.4 drivers; 2.6 is the
# oldest torch these diffusers accept (torch.accelerator).
grep -v -i -E '^(torch|torchvision|bpy|gradio)\b' $src/requirements.txt > /tmp/hy_req.txt
uv pip install --python $venv_py -r /tmp/hy_req.txt diffusers==0.35.2 transformers==4.57.6 accelerate==1.15.0 huggingface_hub==0.36.2 \
    rembg==2.0.57 onnxruntime==1.20.1 trimesh==5.1.1 pymeshlab==2025.7.post1 numpy==1.26.4 omegaconf==2.4.0

HF_HOME=$SEG/hf-gen $venv_py -c "from huggingface_hub import snapshot_download as d; print(d('tencent/Hunyuan3D-2mv', allow_patterns=['hunyuan3d-dit-v2-mv/*']))"
$venv_py -c "import sys; sys.path.insert(0, '$src'); import torch, rembg; from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('gen ok', torch.__version__, torch.cuda.is_available())"
