# Source before running model-server recipes without Nix (WSL2, RTX 50-series / sm_120).
# glibc 2.41+ declares cospi/sinpi/rsqrt noexcept and CUDA 12.9's headers clash with it.
# This user copy of /usr/local/cuda-12.9 adds noexcept to those six declarations.
export CUDA_HOME="$HOME/.cache/assets-studio/cuda-12.9-glibc243"
[ -d "$CUDA_HOME" ] || export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
# nvcc 12.9 rejects gcc 15.
export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14 NVCC_CCBIN=g++-14
export TORCH_CUDA_ARCH_LIST="12.0"
# Each nvcc job can take 2-3 GB; 8 jobs hung WSL at a 10 GB cap.
export MAX_JOBS="${MAX_JOBS:-4}"
export BLENDER="$HOME/.cache/assets-studio/blender/blender"
