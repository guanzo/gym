#!/usr/bin/env bash
# Builds the `seg` group: P3-SAM (Hunyuan3D-Part, with X-Part's deps) and PartField in one torch 2.4 / cu124 venv.
set -euxo pipefail
source /opt/remote/env.sh

mkdir -p $SEG/bin $SEG/src $SEG/venvs
[ -x $SEG/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$SEG/bin UV_NO_MODIFY_PATH=1 sh
uv python install 3.10
[ -d $SEG/venvs/seg ] || uv venv --seed -p 3.10 $SEG/venvs/seg
venv seg seg
pip() { uv pip install "$@"; }

pip torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
pip torch-scatter torch-cluster -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
pip spconv-cu124 huggingface_hub timm addict scikit-learn fpsample easydict "pymeshlab==2023.12.post3" \
    viser trimesh numba gradio open3d fast_pytorch_kmeans psutil safetensors "numpy<2"
# Prebuilt flash-attn for torch 2.4 / cu12 / cp310; Sonata runs without it but slower.
pip "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" || true
pip "setuptools<81" "lightning==2.2" h5py yacs scikit-image loguru boto3 mesh2sdf tetgen plyfile einops libigl polyscope \
    potpourri3d simple_parsing arrgh vtk omegaconf diffusers transformers accelerate  # last four: XPart utils P3-SAM imports

cd $SEG/src
[ -d Hunyuan3D-Part ] || git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-Part.git
[ -d PartField ] || git clone --depth 1 https://github.com/nv-tlabs/PartField.git
(cd Hunyuan3D-Part/P3-SAM/utils/chamfer3D && pip . --no-build-isolation)

mkdir -p $SEG/hf-seg/sonata PartField/model
hf download tencent/Hunyuan3D-Part p3sam/p3sam.safetensors --local-dir $SEG/hf-seg/p3sam
hf download facebook/sonata --local-dir $SEG/hf-seg/sonata
ln -sfn $SEG/hf-seg/sonata /root/sonata
hf download mikaelaangel/partfield-ckpt model_objaverse.ckpt --local-dir PartField/model
python -c "import torch, spconv, torch_scatter; print('seg ok', torch.__version__, torch.cuda.is_available())"
