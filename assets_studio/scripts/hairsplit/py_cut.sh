# py_cut.sh <script> args: py.sh with a graph-cut library, on a Python that has prebuilt wheels for it
cd "$(dirname "$(readlink -f "$0")")"
UV=$(command -v uv || echo ~/.local/bin/uv)
$UV run -q --no-project --python 3.12 --with trimesh==4.5.3 --with numpy --with scipy --with pillow --with rtree --with PyMaxflow python "$@"
