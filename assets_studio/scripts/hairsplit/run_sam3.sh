# run_sam3.sh head...: views + face ids, SAM 3 masks, vote -> out/sam3.npy
export HF_HOME=~/.cache/huggingface
H="$(dirname "$(readlink -f "$0")")"
BL=~/.cache/assets-studio/blender/blender-4.5.15-linux-x64/blender; V=~/.cache/assets-studio/venvs/sam3
for h in "$@"; do D=~/asset-runs/hair_split/$h/sam3
  [ -f $D/v14.png ] || $BL -b -P $H/mv_render.py -- ~/asset-runs/hair_split/$h/mesh.obj $D > /dev/null 2>&1
  $V/bin/python $H/sam3_run.py $D "hair,hairstyle,beard,mustache,eyebrow,lips,hat,turban,headscarf" 2>&1 | grep -v "Loading weights\|deprecat" | awk '{print $1, $3}' | sort | uniq -c | head -20
  bash $H/py.sh sam3_vote.py $h; echo "$h sam3 done"
done
