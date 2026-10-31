# rend.sh <head> <method>...: clay renders coloured by labels -> $TESTSET/<head>/r/<head>__<method>_<view>.png
H="$(dirname "$(readlink -f "$0")")"; h=$1; shift; [ "$BENCH" = cloth ] && R=cloth_split || R=hair_split; G=~/asset-runs/$R/$h/glb; mkdir -p $G
[ "$BENCH" = cloth ] && L=cloth_look || L=hair_look; TESTSET=${TESTSET:-/mnt/e/workspace/mule/worktrees/new-npc/.local/$L/testset}
bash $H/py.sh export.py $h $G "$@"
args=""; for n in "$@"; do args="$args vc:${h}__$n=$G/${h}__$n.glb"; done
if [ "$BENCH" = cloth ]; then export CLOSEUP_VIEWS="${CLOSEUP_VIEWS:-front:0,5 side:90,5 back:180,5 lside:-90,5}" CLOSEUP_AIM=${CLOSEUP_AIM:-0.5} CLOSEUP_DIST=${CLOSEUP_DIST:-5}
else export CLOSEUP_VIEWS="${CLOSEUP_VIEWS:-front:0,5 front34:35,10 side:90,5 back34:150,15 back:180,10 lside:-90,5 top:0,70}"; fi
BL=~/.cache/assets-studio/blender/blender-4.5.15-linux-x64/blender; O=$TESTSET/$h/r; mkdir -p $O
$BL -b -P $H/../render_closeup.py -- $O $args 2>&1 | grep -iE "^error|traceback" | head
