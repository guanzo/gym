# cloth_prep.sh <outfit> <run_dir>: a dressed-figure run -> the cloth bench's mesh.obj, ortho id maps and labels.png sheet
H="$(dirname "$(readlink -f "$0")")"; n=$1; src=$2
export BENCH=cloth; D=~/asset-runs/cloth_split/$n; mkdir -p $D
cp -n $src/1_shape.glb $src/final_5000.glb $D/
bash $H/py.sh prep.py $n
BL=~/.cache/assets-studio/blender/blender-4.5.15-linux-x64/blender
[ -f $D/proj/oid270.png ] || $BL -b -P $H/ortho_ids.py -- $D/mesh.obj $D/proj 2>&1 | grep -iE "^error|traceback"
bash $H/py.sh cloth_sheet.py $n
