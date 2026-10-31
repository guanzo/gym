# Fork notes (guanzo/gym)

Working notes for running the 3D pipeline on an RTX 5070 Ti (16 GB, Blackwell, sm_120) under WSL2 Ubuntu 26.04,
for game assets in Mule (stylized sci-fi, Godot 4). Upstream targets an 8 GB RTX 3070 Laptop on NixOS.

Pipeline under test: Hunyuan3D-2.1 shape → Hi3D refine → simplify → TRELLIS.2 paint → normal bake from the Hi3D mesh.

## Porting changes

- No Nix on this machine: run recipes with `just --set gpu env --set cuda env` (or `--set gpu_shell env`), after
  `source assets_studio/gpu-env.sh` (CUDA 12.9, gcc-14 host compiler, `TORCH_CUDA_ARCH_LIST=12.0`).
- Ubuntu's CUDA 12.4 has no sm_120; CUDA 12.9 comes from NVIDIA's `wsl-ubuntu` apt repo. gcc 15 is too new for nvcc
  12.9, hence gcc-14.
- Torch 2.5 (cu124) has no Blackwell kernels. Servers pinned to it move to torch 2.8 / cu129: `hunyuan3d21`, `hi3d`.
- `trellis2_paint`: xformers 0.0.32 picks its bundled Hopper FA3 kernel on sm_120 and fails with "invalid argument"
  in texture sampling. The server now uses flash-attn 2.8.3 (same prebuilt wheel as Hi3D) for dense and sparse
  attention; `ATTN_BACKEND` / `SPARSE_ATTN_BACKEND` override it.
- `trellis2_paint` native build reads `TORCH_CUDA_ARCH_LIST` / `MAX_JOBS` from the environment (was fixed 8.6 / 2).
- WSL memory cap raised to 20 GB of 31 GB: offloaded components wait in RAM, and 8 parallel nvcc jobs hung WSL at
  10 GB. `gpu-env.sh` defaults `MAX_JOBS` to 4.
- glibc 2.43 (Ubuntu 26.04) declares `cospi`/`sinpi`/`rsqrt` (and `f` variants) `noexcept`; CUDA 12.9's
  `crt/math_functions.h` doesn't, so every `.cu` file fails. `gpu-env.sh` points `CUDA_HOME` at a user copy of the
  toolkit (`~/.cache/assets-studio/cuda-12.9-glibc243`) with `noexcept (true)` added to those six declarations.

## Gaps for general game-asset work

Open, in priority order:

- **Clean low-poly topology.** The main reason ships and props still lose to Tripo, whose low-poly mode gives flat
  panels and tidy triangles. Decimating a dense generated mesh leaves soft, lumpy panels. Next idea: an automatic
  Blender step that finds near-flat regions, flattens each onto its best-fit plane, then dissolves them into
  panels, leaving curved parts to decimate. Risk: small features (window frames) flatten with their panel.
- **Four-view painting.** Paint conditions on the front view only, so sides and back are guessed. Built, not yet
  run: the paint server takes optional `image_left/back/right` and cycles (`stochastic`) or averages (`average`)
  the views across sampling steps, like TRELLIS v1's multi-image mode; `pipeline.py --paint-views
  stochastic|average` (use `--from paint` to redo an existing paint). Unknown: the model gets no camera poses, so
  it may paint a view onto the wrong side. Test on the boulder, then on something with distinct sides.
- **Part segmentation.** No way to split a fused mesh into parts (moving pieces, per-part materials, rigid rigs),
  or hair from head; Tripo's segment step (40 credits) does it today. Garment skin is cut by hue and body region in Mule
  (see the garments section); try a segmentation model if that stops working. Research 2026-10-30, none
  tested on garments or hair: P3-SAM (Hunyuan3D-Part) labels faces on our own mesh, seconds per mesh, click
  correction, small model, licence unread (Hunyuan licences have excluded EU/UK/KR); first to test. Fallback: render
  the four views, mask with SAM 2 (Apache) or SAM 3 by text ("hair", "sleeve", "skin"), vote onto faces. PartField:
  hierarchical parts, licence likely NVIDIA non-commercial. SegviGen: 2D-guided, needs 24 GB. X-Part, PartCrafter,
  OmniPart regenerate parts instead of labelling ours. Hair idea, untested: generate hair on a fixed bald grey head
  in all four views, keep faces outside the known head surface; risk at fades and flat-lying hair.
- **Over-16 GB candidates** (research 2026-10-30): none need a rented GPU yet. TRELLIS.2-class 1536 detail already
  runs here through Pixal3D (7.6 GiB); Hunyuan3D-2.1 PBR paint (21 GB official) has an upstream `hunyuan_paint21`
  server built for 8 GB. SAM 2, UniRig and SkinTokens servers also exist upstream, untested here. No open model fixes
  clean low-poly panels or quads yet (QuadGPT unreleased; BPT, MeshAnything V2 fit 16 GB but cap faces low).
- **Rigging.** Make-It-Animatable vs Tripo's Mixamo rig on a Mule NPC: untested.
- **Batch mode.** One list of assets in, all made overnight, one summary out; ideally each model loads once per batch.
- **Progress while running.** Post each finished step to Mule's media viewer; later, consider upstream's own web
  studio (`studio/`, `web/`: job queue, library, 3D preview), never set up here.
- **Finer four-view shape** (`--octree 512`): cheap test for sharper ship detail.
- **Quad output for deforming meshes.** Nothing produces quads; characters rely on triangle meshes.
- **Edit a model by instruction** (Tripo's prompt edit): mesh + marked region + text or an edited render in, that
  region regenerated. Best candidate VoxHammer (github.com/Nelipot-Lee/VoxHammer, training-free on TRELLIS, 3DV 2026).
  Code unconfirmed: Nano3D (edited front view, no mask), Vinedresser3D (agentic text), EditFlow3D (TRELLIS.2),
  Easy3E, 3DMorph. Catches: the edited region is regenerated, so hand work there (eyes, lips) is lost, and it comes
  from TRELLIS shape, which we rejected for quality. Small exact edits are cheaper done in Blender by instruction.
- **Pixal3D** (Tencent ARC, MIT, github + weights, ComfyUI-native): pixel-aligned image-to-3D, optionally on the
  TRELLIS.2 backbone, with a low-VRAM mode; multi-view input reportedly added Sep 2026 (unverified). Its paper beats
  Hunyuan3D-2.1 on its own benchmarks; independent reviews (ComfyUI blog, 3D AI Studio) call it experimental, with
  occasional artifacts, and rate Hunyuan more consistent. Test against `shape_mv.py` on ship 3 and the boulder before
  believing either. https://arxiv.org/html/2605.10922v1, https://blog.comfy.org/p/trellis2-and-pixal3d-are-now-native,
  https://www.3daistudio.com/blog/pixal3d-vs-trellis-2-vs-hunyuan-3d-comparison
- **StableGen** (Blender addon, GPL-3.0, https://github.com/Zaws77/StableGen): textures an existing mesh in Blender
  through a ComfyUI backend (SDXL, FLUX.1-dev, Qwen Image Edit). Candidate for painted textures if Mule moves off
  flat region colours. Use SDXL or other commercially licensed models; FLUX.1-dev weights are non-commercial.
- **Smooth-skin heads** (Mule may move humanoid faces from faceted to smooth skin with faceted hair): test four-view
  shape on Dez's existing sheet (`entities/npcs/dez_calloway/design/head/tripo_v1/`) at 10k-20k faces, skin smooth,
  hair and beard flat. Started once, stopped by the user before it finished.

Covered: multiview shape input (`scripts/shape_mv.py`).

## Improvements to try (16 GB)

Clear wins, applied:
- Higher quality settings than the 8 GB limits: finer Hi3D passes (1024³ / 1536³), larger paint grid and 4K textures.
- Keep whole models on the GPU instead of phase offload where they fit, for speed.

- Skip random initialisation on load: Hunyuan3D-2.1 and Hi3D build each transformer with random weights and then
  copy the checkpoint over them. Hunyuan3D-2.1 shape load went from 350 s to 21 s, with identical output. Hi3D load
  went from 266 s to 16 s; its weights load bit-identical (refine output still varies slightly run to run).
- Shape only by default in the driver: generated textures smear crisp lines, so hard-surface assets take their look
  from Mule's zones and tiled detail; painting is opt-in for organic or background assets.

To do:
- Batch runs: for several assets, run each step for all of them before the next step, so each model loads once
  per batch instead of once per asset.
- Paint's time is mostly post-processing (UV layout and texture bake), not sampling; look there if paint matters.

Need testing first:
- TRELLIS.2's own shape generator vs Hunyuan3D-2.1 shape (newer, MIT, untested upstream because >8 GB). First
  ship 3 run (single view, 1024 cascade): 6 min, 9.8M faces, 15.9 GB RAM peak; it misread the ship as a pod on
  legs with no engine boom. The 1536 cascade ran out of VRAM in hole filling with Godot open. Single view only;
  retry only if it gains a multiview path.
- Smarter reducers vs plain decimation: on the clean four-view ship 3 shape at 7100 faces, the existing Blender
  decimate holds window frames and nozzle rings as well as anything tried; MeshLab quadric with planar weighting
  came out rough, and Taubin smoothing before it didn't help (`scripts/try_reducers.py`). The lumpy panels came from
  decimating Hi3D's fine surface noise, not from the reducer. Keep decimate; revisit only for UV-preserving cases.
- Four-view input is required: one view can't place the parts it doesn't show. Hunyuan3D-2mv's preprocessor crops
  and scales each view on its own, so a tall front view and a long side view disagree on size; the first run came
  out blobby. Scaling the views together barely changed it. On ship 3, 2mv gets the hidden sides right (engine
  nozzle, both flanks) where single-view 2.1 invents a wrong back, but it has less surface detail (no window
  frames). Left/right mapping makes little difference. Hi3D refine on the 2mv shape (7.3 min, 11.4 GB VRAM, 15 GB RAM) adds
  hull panel lines but not window frames. A 2×2 turnaround sheet
  (one image generation, cut by `scripts/shape_mv.py`) fixed most of the loss: window frames, landing pads, both
  hatches and the nozzle face now come through, because the views agree. Shape 102 s, 5.7 GiB VRAM, 14.7 GB RAM.
  Hi3D on the sheet shape (7.0 min, 14.1 GB VRAM) adds hull panel lines but flattens the engine nozzle face into a
  disc; 7100-face decimation turns the panels lumpy. Conditioning Hi3D on all four views (`scripts/try_hi3d_mv.py`;
  stochastic 254 s, average 492 s, 2.5 GiB VRAM, 14.8 GB RAM) didn't bring the nozzle back, and every Hi3D variant
  softens the window frames the sheet shape had: it rebuilds the surface from a 64³ voxel outline, so fine coarse-mesh
  detail is lost. For hard-surface assets the four-view shape beats it; skip Hi3D there.
- Organic test, a boulder from a 2×2 sheet at 3000 faces (`~/asset-runs/boulder_sheet/`): plain, painted, and
  Hi3D then painted. Hi3D adds pitting and sharper cracks to the high mesh; the reduced shapes look alike, so the gain
  comes through the normal bake. The user judged Hi3D + paint about 10–15% better than paint alone. Cost: +15 min and
  13 GB VRAM (the GPU was shared with another app during this run). Use `--refine` for organic assets seen up close;
  skip it for bulk background scatter.
- Character head, Riko (Mule `entities/player/design/head/tripo_v5/ref_*.png`, `~/asset-runs/riko_head_v5/`): four-view
  shape 192 s, 15.3 GB VRAM peak, 13.2 GB RAM; reduced to 2500 and 3000 faces. Face, ears, fade line and curl cap
  all come through and match the Tripo P1 head at the same budget; the neck bottom comes back capped, not open.
- Make-It-Animatable rig vs Tripo's Mixamo rig on a Mule NPC.

## Open questions

- TRELLIS.2 paint downloads an ungated DINOv3 mirror; switch to the official repo once its terms are accepted.
- Hunyuan3D licence excludes the EU, UK and South Korea; Make-It-Animatable reuses a Hunyuan VAE.
- Hi3D: flash-attn 2.8.3 and spconv-cu126 prebuilt wheels import on sm_120 (doctor passes); a real run is pending.

- 2026-10-27, Riko smooth-skin head (`~/asset-runs/riko_head_smooth_v6`, four-view shape + decimate 7100/20000): the
  user judged it far worse than Tripo's P-series head: messy triangle surface, broken eyes, asymmetric face. Decimated
  triangle soup doesn't hold up under smooth shading; a smooth-skin head needs clean, even topology.

- 2026-10-27, Pixal3D four-view (`scripts/pixal3d_views.py` + `scripts/try_pixal3d_mv.py`, `~/asset-runs/riko_head_smooth_v6_pixal3d/`):
  same Riko v6 sheet. Low-VRAM 1024 cascade, shape only: 63 s sampling, 8.4 GiB VRAM, 22 GB RAM, 6.5M faces. Clearly
  better than 2mv: crisp faceted curl masses, cleaner eyes, more symmetric face. Texture stage ran out of VRAM (15.9 GB
  total with Windows) when started straight after shape; untried as a separate pass.

### Pixal3D 1536 + texture (2026-10-27)
- Shape at 1536 fits in 7.6 GiB once view features are projected only onto occupied cells (upstream builds the dense
  R^3 grid: ~7 GiB per view at 1536, which caused the "device not ready" crashes). 114 s, 14.7M faces.
- Eyelids: 1536 removes the broken shelves of 1024, but lids stay stacked ridges over a flat eye; the model copies the
  clay sheet's grooves. Resolution is not the fix; the input or a base mesh is.
- Texture from a clay sheet is clay: grey with baked shading and dark under-brow shadows. Feed a colour sheet for colour.

## 2026-10-28/29: Mule garments, dressed views (decided)

- Garments are generated from the outfit's four dressed concept views, figure included, painted
  (`pipeline.py <views> <out> --faces 5000 --paint --paint-views average`, about 3 min). Mule then cuts the skin away by
  hue and body region (`entities/npcs/scripts/local_garment.py`, branch `new-npc`). Canon:
  Mule `docs/superpowers/specs/2026-10-28-smooth-character-workflow.md`, "Garments".
- Tried and rejected: clothes-only views (body edited out, ghost-mannequin style). The first shirt looked clean, but
  the generator always closes the shell, and no lid-removal rule picked the right openings: it left a neck tube or cut
  the tee's back.
- Texture: projecting the four views onto the mesh left jagged colour edges (views and shape disagree by a few cm);
  TRELLIS.2 paint gave clean zone edges, close to Tripo's.

## 2026-10-29/30: RunPod on R2, hair splitting

- Envs live in Cloudflare R2 (`guanzo/runpod/env/`: base, seg, gen, paint, tools), not B2: egress is free. Restoring
  base + seg takes about 100 s. Builds on a community 3090: gen 83 s, paint + tools 805 s.
- No CUDA-version filter on `pod.py up`: every filter left no community instances. torch cu129 ran fine without it.
- Hair by subtraction (bald turnaround, edited haired turnaround, two four-view meshes, distance between them): rejected.
  The edit redraws the face and neck, and the two meshes differ beyond the hair, so nose, lips, jaw and half a face
  read as hair, while thin beard and crown hair fall under the threshold. A head-only refit made it worse.
- Hair by colour clustering on the painted head: rejected as the main split. Baked highlights read as skin, eye and
  ear shadows read as hair, and the painted beard is patchy.
- Lit vs flat-lit sheet for paint: near identical on the bearded head; the flat sheet's hair is slightly warmer with
  fewer baked highlights. Strand detail comes from the shape, not the texture.

### 2026-10-30: hair split bake-off (haired heads, 50k faces, L40S pod)

- **SegviGen (2D-map guided, `full_seg_w_2d_map.ckpt`) wins.** Fed the front view of the label sheet (hair red, beard
  blue, brows green); ~90 s per head. Clean hair, full beard including moustache, female brows. Runs in the
  trellis2_paint venv unchanged (no TRELLIS.2 build): `runpod/remote/segvigen_run.py <mesh.glb> <label_front.png>
  <out.glb> <workdir>`. Its own mesh must be textured (the runner swaps in flat grey), it skips bpy and BiRefNet
  (label sheets key on white), and loads DINOv3 from the paint cache. Output is a Z-up remesh in a unit box; rotate
  +90° about X, fit bounds and copy colours to the original faces by nearest surface point.
- **Label paint (TRELLIS.2 paint of the label sheet)**: second. Hair and beard right, moustache and thin brows lost.
- **P3-SAM**: two parts, skin vs hair+beard together, clean on these meshes; no moustache, no hair/beard split.
- **PartField** (agglo, 4-12 clusters): splits the body, never hair from skin. Drop it for hair.
- **SAM 3**: gated, Meta review pending.
- Pod fixes: open3d needs `libegl1` and `libusb-1.0-0` (bootstrap apt line), PartField clustering needs
  `setuptools<81` (pkg_resources); seg group repacked with it.

### 2026-10-30: hair split test bench (13 heads, approved keys)

- Bench in `scripts/hairsplit/` (see AGENTS.md). 11 scored heads, four with headwear (turban, headscarf, cap, sun hat).
- Worst-head scores: combo (SegviGen three-seed vote + label-sheet projection + cleanup rules) 0.70, best single
  SegviGen seed 0.69, projection 0.27, SAM 3 0.08. Seeds vary a lot: one seed called a whole sun hat beard.
- Weakest case for every method: short hair under a cap (temple strip, hair seen through the strap hole).
- Face parsing (`jonathandinu/face-parsing`): skipped. Non-commercial licence (CelebAMask-HQ data), no beard class,
  front-view only.
- Tried and rejected: requiring all seeds to agree before protecting hat (side panels paint over the brim); any-seed
  hair without the ear check; always-on projection offset search; a convex-hull depth rule for hat openings (missed
  most of the hole, mislabelled brims and scarves).

## Clothes split bench (skin vs. garment)
- Ten dressed figures, user-approved keys. Worst-outfit overlap with the key:

| Method | Skin | Cloth | Shoes |
|---|---|---|---|
| combo (three SegviGen seeds + colour cut + ankle rule) | 0.80 | 0.97 | 0.89 |
| seed vote | 0.66 | 0.82 | 0.00 |
| game's hue cut (skin column unfair: it has no hair class) | 0.44 | 0.87 | 0.00 |
| label projection | 0.42 | 0.84 | 0.30 |

- Keys and combo both use the mesh's paint, so combo's lead is partly built in; every seed-only result is independent.
- Single seeds are unreliable: `denim_f` shorts ran down the thigh on two of three seeds, and one seed called
  `flight_f`'s face hair. Combo fixes both. Its worst case is `wrap_top_f`: the midriff gap closes, because cream
  trousers sit too close to pale skin for colour.
- Shoes come out as skin, cloth or hair depending on colour, so everything below the ankle is called shoes. Trouser
  hems that reach below it become shoes too.
- Thirty SegviGen runs took about 50 minutes at 90 seconds each after the first; the 3000 s limit nearly hit.
- SAM 3 not run here: it renders clay, so it can't see paint, and it was far the worst on hair.

