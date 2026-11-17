# assets_studio (guanzo fork)

Local image-to-3D pipeline for Mule's assets, on an RTX 5070 Ti (16 GB, sm_120) under WSL2 Ubuntu 26.04. Read
`docs/fork-notes.md` first: porting changes, gaps, what's been tried. Server contract: `docs/adr/0001-model-server-contract.md`.

## Running

- `source assets_studio/gpu-env.sh` before any build or server run (CUDA 12.9 user copy, gcc-14, sm_120).
- No Nix here: `just` recipes need `--set gpu_shell env` (or `--set gpu env --set cuda env`).
- Venvs live in `~/.cache/assets-studio/venvs/<server>`; upstream sources in `~/.cache/assets-studio/*-source`.
  Never edit the upstream sources; patch behaviour from the fork's server code.
- One command makes an asset: `python3 scripts/pipeline.py <sheet.png | views_dir> <out_dir> [--faces 7100]`
  (after `gpu-env.sh`, system `python3`). Four-view shape, then reduce, then `final_<faces>.glb`. `--refine` adds the
  Hi3D detail pass, `--paint` texturing and a normal bake, `--single` takes one image instead of four views, `--paint-views stochastic|average` paints from all
  four views (untested). Finished
  steps in the out dir are reused; `--from <step>` (cut, shape, refine, reduce, paint, bake) redoes that step and
  everything after it.
- One model on the GPU at a time. Check `pgrep -af model-server` before starting a run and kill leftovers: a leftover
  server answers the next run's health polls with its old state.
- `pipeline.py` re-runs itself under `jobq run` (the machine's heavy-work gate) when `jobq` is on PATH, so it may wait
  before starting. Inside a queued job, on a pod, or with `ASSETS_STUDIO_NO_GATE=1` it runs bare. The first run of a
  new command books a small guess; if it dies out of memory, pass the real size to `jobq run`.
- WSL RAM is capped (`.wslconfig`); offloaded models wait in RAM. Don't run two heavy jobs at once.

## Workflow

- Record anything useful for this workflow here or in `docs/fork-notes.md` as you go: trip-ups in this file,
  results and decisions in the notes. Save reusable scripts in `scripts/`, not a temp folder.
- Inputs: Mule concept views live in `C:\Users\Eric\workspace\mule\assets\models\<kind>\<asset>\design\ref_*.png`
  (`/mnt/c/...` from WSL). The matching Tripo model sits one folder up, for comparison. New assets get their views
  from one 2x2 turnaround sheet (Mule's `create-asset` skill), so views agree; ship 3's older views were four
  separate generations and disagree in detail.
- Outputs go in `~/asset-runs/<asset>_<experiment>/`, numbered by step (`1_shape`, `2_hi3d`, `3_low_<faces>`, ...).
  `timings.md` there holds time, GPU, VRAM and RAM per step; report those for every run.
- Hard-surface assets (ships, props) are shape only; Mule textures them with its own zones and tiled detail.
  Generated texturing is for organic and background assets.
- To compare meshes: `scripts/render_clay.py` renders grey clay from seven angles with headless Blender
  (`blender -b -P scripts/render_clay.py -- <out_dir> name=path.glb ...`). Tile them into one grid and show it in
  Mule's media viewer.
- `scripts/shape_mv.py <sheet.png | views_dir> <out_dir>`: the pipeline's four-view shape step, runnable alone. Cuts
  a 2x2 sheet into `cut_*.png`, frames them at one shared scale, writes `1_shape.glb`. `hunyuan3d21` venv,
  `U2NET_HOME` set.
- Experiments:
  - `scripts/try_hi3d_mv.py <coarse.glb> <views_dir> <out.glb> --mode stochastic|average`: Hi3D refine conditioned
    on all four cut-outs. `hi3d` venv with the env from its justfile.
  - `scripts/try_trellis2_shape.py <cutout.png> <out_dir>`: TRELLIS.2 shape only; `trellis2_paint` venv with
    `ATTN_BACKEND=flash_attn SPARSE_ATTN_BACKEND=flash_attn`.
- Model weights: Hugging Face cache plus `~/.cache/assets-studio/<model>/`. TRELLIS.2 shape weights share
  `~/.cache/assets-studio/trellis2-paint/weights` with the paint server, and its DINOv3 comes from the ungated mirror
  in `trellis2-paint/dino`.

## Things that trip agents up

- From Windows: run WSL scripts as `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash /mnt/c/.../script.sh`; inline quoting
  through `wsl.exe bash -c` breaks easily. Edit files via `\\wsl$\Ubuntu\home\guanzo\...`.
- Never run `uv run` from Windows on a `\\wsl$` path: it builds a Windows `.venv` inside the repo. Use a WSL
  `python3` or the server's venv.
- Hunyuan3D and Hi3D build transformers with random init before loading weights; that cost minutes per load. The
  servers skip it (`dit_without_init`, `no_random_init`). Hi3D can't use the meta device: its RoPE buffers are
  computed at construction and aren't in the checkpoint.
- TRELLIS.2 builds each 1.3B model in fp32 with random init, then copies bf16 weights in; holding all shape models at
  once took 18 GB RSS and paged WSL and Windows to disk. Load each stage's model just before it and free it after
  (`scripts/try_trellis2_shape.py`). Watch `free -g` and swap during any first run of a new model.
- Hi3D refine output varies slightly run to run even with identical weights; compare meshes by distance, not equality.
- Hunyuan3D-2mv (four-view) crops and scales every view on its own; views of different aspect then disagree on object
  size. Frame all views at one shared scale before passing them in.
- Mule always has four concept views (front, left, back, right). Single-view shape can't place hidden parts; multiview
  is the target, not an optional extra. That includes the refine step: upstream Hi3D sees one image and invents the
  sides it doesn't show.
- Meshes from different generators come out in different orientations; render from all six axes before judging.
- Media viewer can't open `\\wsl$` paths; copy outputs to a Windows folder first.
- Blender for headless renders: `~/.cache/assets-studio/blender/blender-4.5.15-linux-x64/blender -b -P ...`; the
  EGL/ZINK errors it prints are harmless with the Workbench engine.
- Pixal3D lives in its own `pixal3d` venv (a copy of `trellis2_paint` plus its requirements and natten built for
  sm_120, ~12 min). Its pinned flex_gemm git build replaces the known-good local wheel; reinstall
  `trellis2-paint-native/wheels/flex_gemm-*.whl` after any requirements install. Its config names gated DINOv3 and
  RMBG-2.0: the runner points DINOv3 at the ungated mirror and stubs matting, so views must carry alpha.
- Pixal3D's raw mesh imports into Blender lying on its back, facing away: rotate X 90°, Z 180°.

## Pixal3D texture pass
- Shape and texture run as separate processes (`try_pixal3d_mv.py`, then `--tex`); `--tex` caches `tex_mesh.pt`.
- Bake the GLB with `scripts/pixal3d_export_tex.py <run_dir>` in its own process: the GPU simplifier runs out of memory
  on 15M faces, so it pre-cuts on the CPU (fast-simplification; the venv has no pip, so install it with
  `uv pip install --python <venv python>`).
- Orientation: the raw shape GLB imports upright with no rotation; the baked GLB needs an extra X +90, now applied.

## RunPod
- `runpod/pod.py up|ssh|push|pull|code|status|down` rents a community pod (first free of A40, A6000, A5000, 3090) from
  stock `runpod/pytorch` 2.4/cu124 devel, and copies this fork's code to `~/workspace/gym/assets_studio` on the pod,
  so `scripts/pipeline.py` and the justfiles run unchanged (`ASSETS_STUDIO_GPU_SHELL=env`). `pod.py code` re-pushes.
- Keys: `RUNPOD_API_KEY` and `R2_ACCESS_KEY_ID/SECRET` (Mule `.env`, read before `~/.config/secrets.env`). R2 keys go to
  the pod as env vars; `remote/env.sh` reads them from PID 1 because SSH sessions don't inherit pod env.
- Built envs live in Cloudflare R2, bucket `guanzo`, as one zstd tarball per group (`runpod/env/<group>.tar.zst`;
  groups and their paths in `remote/env.sh`), streamed into `/opt/seg` at start by `remote/bootstrap.sh` (`PULL="base
  seg"` limits it); `remote/pack.sh <group>...` uploads. R2 because egress is free; no RunPod volume (monthly fee).
- Build a group on a pod, then pack it: `build_seg.sh` (P3-SAM, PartField; cu124), `build_gen.sh` (Hunyuan3D-2mv shape;
  push `~/.cache/assets-studio/u2net/isnet-general-use.onnx` to `/opt/seg/cache/u2net/` first), `build_paint.sh`
  (trellis2_paint and animation_tools from their own justfiles, plus Blender 4.5). `build_segvigen.sh` is not written.
- No CUDA-version filter on pods: every filter left no community stock. The paint lock's torch cu129 relies on CUDA 12
  minor-version compatibility on older host drivers.
- P3-SAM: `cd /opt/seg/src/Hunyuan3D-Part/P3-SAM/demo && python /opt/remote/p3sam_run.py <mesh> <out>` (`venv seg seg`);
  upstream `auto_mask.py` drops `--prompt_bs` and runs out of memory on 24 GB.
- Dressed figure on a pod: `scripts/garment_pod.sh <run_name> <views_dir> [faces]` runs `pipeline.py --paint --paint-views average` (4.8 min on an L40). The `gen` pull is most of the pod's time: 813 s, against 99 s for `paint`.
- Four-view shape on a pod: `scripts/shape_pod.sh <run_name> <views_dir> [seed...]` (about 80 s per seed, 5.7 GB VRAM). The
  `gen` group took 10 minutes to pull on a community pod, so judge the early check by that. Output: `~/asset-runs/<run_name>/`.
- Turnaround restyle on a pod: `scripts/klein_pod.sh <run_name> <views_dir> <prompt.txt> [seed...]` runs FLUX 3 Klein on each view
  with that view as its only reference; a second reference pulls every output to that image's angle. Klein is gated and pods have no HF token, so its
  weights live in the R2 `klein` group, packed once by `scripts/klein_upload.sh`.
- Always `pod.py down` when finished; `pod.py status` shows spend.
- Paid pod scripts: `timeout` on every step, `trap 'python3 runpod/pod.py down' EXIT`, and check progress a few minutes
  in. Use `up --bare` plus `PULL='<groups>' bash /opt/remote/bootstrap.sh` to pull only the groups needed. Move inputs
  and outputs through R2 (`runpod/tmp/`), never scp: scp to overseas pods crawls. Never `pkill -f` inside
  `pod.py ssh`: it kills the SSH session itself. Template: `scripts/hairsplit/segvigen_pod.sh`.
- SegviGen runs in the paint venv with the `segvigen` group (`PULL='base paint segvigen'`); about 70 s per head on an
  L40S. Community stock often runs dry; fall back to `--secure`.

## Hair split bench
- `scripts/hairsplit/`: splits a head mesh into skin, hair, beard, moustache, brow, lips and hat, and scores each
  method against user-approved answer keys. Data per head in `~/asset-runs/hair_split/<head>/` (`mesh.obj`, `key.npy`,
  `out/<method>.npy`); render sheets go to Mule's `new-npc` worktree, `.local/hair_look/testset/` (`TESTSET`).
- Run scripts with `bash py.sh <script> args`; render with `rend.sh <head> <method>...`; score with `py.sh score2.py`
  (worst head per method is the ranking). New head: `prep.py`, `project.py`, `run_sam3.sh`, `segvigen_pod.sh`,
  `import_sv.py`, `combo.py`, then a draft key with `mkkey.py` for the user to approve.
- `combo.py` is the best method. Rule changes must be generic and checked on every head; approved heads should not move.
  Draft keys come from combo, so combo scores 1.00 on unedited keys: say so when reporting.
- `rekey.py` overwrites a key; back it up first.
- `BENCH=cloth` runs the skin-vs-clothes set in `~/asset-runs/cloth_split/`. Keys are approved. Best method is
  `cloth_combo.py` (run with `py_cut.sh`, after `segvigen_pod.sh` and `import_sv.py`): the SegviGen seeds replace the
  projection as the prior of the colour cut. Judge by bare skin as well as cloth, because cloth area hides errors.
  Keys and combo share the same paint, so its scores run high. `wrap_top_f`'s key has a hand-restored midriff gap:
  never rerun `cloth_key.py` on it.
