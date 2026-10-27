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
  through `wsl.exe bash -c` breaks easily. Edit files via `\\wsl.localhost\Ubuntu\home\guanzo\...`.
- Never run `uv run` from Windows on a `\\wsl.localhost` path: it builds a Windows `.venv` inside the repo. Use a WSL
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
- Media viewer can't open `\\wsl.localhost` paths; copy outputs to a Windows folder first.
- Blender for headless renders: `~/.cache/assets-studio/blender/blender-4.5.15-linux-x64/blender -b -P ...`; the
  EGL/ZINK errors it prints are harmless with the Workbench engine.
