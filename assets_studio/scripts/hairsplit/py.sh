# py.sh <script> args: run a bench script with its pinned deps, from this folder
cd "$(dirname "$(readlink -f "$0")")"
UV=$(command -v uv || echo ~/.local/bin/uv)
$UV run -q --no-project --with trimesh==4.5.3 --with numpy --with scipy --with pillow --with rtree --with fast-simplification python "$@"
