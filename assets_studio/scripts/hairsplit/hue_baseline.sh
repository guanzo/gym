# hue_baseline.sh <name>:<outfit>:<body>:<views>...: Mule's own skin cut (place_garment.py: hue + body region) on the
# bench's painted mesh, run by Windows Blender in the new-npc worktree; hue_import.py maps the kept cloth to out/hue.npy.
H="$(dirname "$(readlink -f "$0")")"; export BENCH=cloth
W=E:/workspace/mule/worktrees/new-npc; WM=/mnt/e/workspace/mule/worktrees/new-npc
BL="/mnt/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
for spec in "$@"; do
  IFS=: read n outfit body views <<< "$spec"
  T=$WM/.local/cloth_look/testset/$n; mkdir -p $T/hue
  cp ~/asset-runs/cloth_split/$n/final_5000.glb $T/hue/mesh.glb
  cfg=$WM/entities/npcs/assets/outfits/$outfit/$outfit.json
  args=$(python3 -c "import json;c=json.load(open('$cfg'));print('--zones='+','.join(z['name']+'='+z['color'] for z in c['zones']), '--covered='+','.join(c['covered_regions']))")
  "$BL" -b --factory-startup --python-exit-code 1 --python $W/entities/npcs/scripts/garment_local/place_garment.py -- \
    $W/.local/cloth_look/testset/$n/hue/mesh.glb $W/entities/npcs/design/outfits/$views $body $W/.local/cloth_look/testset/$n/hue/placed.glb $args > $T/hue/place.log 2>&1 \
    && bash $H/py.sh hue_import.py $n || { echo "$n failed"; tail -5 $T/hue/place.log; }
done
