"""Pixal3D four-view: a views dir from scripts/pixal3d_views.py -> 1_shape_raw.glb + shape_latent.pt, then with
--tex, a second process -> 2_textured.glb. Shape and texture don't fit in one process on 16 GB.

`pixal3d` venv, run from ~/.cache/assets-studio/pixal3d-source. Weights go in ~/.cache/assets-studio/pixal3d with a
pipeline_mv.json whose DINOv3 points at the ungated mirror. Views must carry alpha: the gated RMBG-2.0 matting model is
replaced by a stub that refuses to run.
  python try_pixal3d_mv.py <views_dir> <out_dir> [--seed N] [--resolution 1024|1536] [--low_vram] [--download]
  python try_pixal3d_mv.py <views_dir> <out_dir> --tex [--seed N] [--low_vram] [--texture_size 2048]
"""
import argparse, json, os, sys, time
from types import SimpleNamespace
from pathlib import Path

ROOT = Path.home() / ".cache/assets-studio/pixal3d"
SRC = Path.home() / ".cache/assets-studio/pixal3d-source"
DINO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"

ap = argparse.ArgumentParser()
ap.add_argument("views"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--resolution", type=int, default=-1)
ap.add_argument("--low_vram", action="store_true")
ap.add_argument("--download", action="store_true", help="fetch weights and exit")
ap.add_argument("--tex", action="store_true", help="texture <out>/shape_latent.pt from an earlier shape run")
ap.add_argument("--texture_size", type=int, default=2048)
a = ap.parse_args()


def fetch():
    from huggingface_hub import hf_hub_download
    cfg = json.loads(Path(hf_hub_download("TencentARC/Pixal3D", "pipeline_mv.json")).read_text())
    for m in cfg["args"]["models"].values():
        for ext in ("json", "safetensors"):
            hf_hub_download("TencentARC/Pixal3D", f"{m}.{ext}", local_dir=ROOT)
    cfg["args"]["image_cond_model"]["args"]["model_name"] = DINO
    (ROOT / "pipeline_mv.json").write_text(json.dumps(cfg, indent=4))


if a.download or not (ROOT / "pipeline_mv.json").exists():
    fetch()
    if a.download: sys.exit()

os.chdir(SRC); sys.path.insert(0, str(SRC))
import numpy as np, torch, trimesh
import pixal3d.pipelines.rembg as rembg_mod


class NoMatting:
    def __init__(self, *_, **__): pass
    def to(self, *_): return self
    def cpu(self): return self
    def __call__(self, _): raise RuntimeError("views need an alpha mask; matting model is gated")


rembg_mod.BiRefNet = NoMatting
sys.argv = [sys.argv[0]]
import inference_mv as mv

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
from pixal3d.modules.sparse import SparseTensor
pipe = mv.init_pipeline(str(ROOT), mv.CONFIG_FILE, low_vram=a.low_vram)



@torch.no_grad()
def sparse_cond(model, image, coords, camera_angle_x=None, distance=None, mesh_scale=1.0,
                grid_resolution_override=None):
    """Upstream projects every view onto the dense R^3 grid (7 GiB a view at 1536) and then keeps only the occupied
    cells. Project just those cells instead: same features, a few percent of the memory."""
    views = pipe._views_of(image)
    dev = pipe.device
    if pipe.low_vram: model.to(dev)
    r = grid_resolution_override or model.grid_resolution
    full = model.proj_grid
    grid = full.__class__(grid_resolution=r, image_resolution=full.image_resolution).to(dev)
    c = coords.long()
    grid.grid_points = grid.grid_points[c[:, 1] * r * r + c[:, 2] * r + c[:, 3]]
    model.proj_grid = grid
    try:
        z_global, z_proj = pipe._run_extractor(model, views, camera_angle_x, distance, mesh_scale)
    finally:
        model.proj_grid = full
        if pipe.low_vram: model.cpu()
    feats = z_proj[0]
    return {
        "cond": {"global": z_global, "proj": SparseTensor(feats=feats, coords=coords)},
        "neg_cond": {"global": torch.zeros_like(z_global),
                     "proj": SparseTensor(feats=torch.zeros_like(feats), coords=coords)},
    }


pipe.get_proj_cond_shape = sparse_cond

# The decoded frame is already glTF Y-up facing +Z; upstream's export rotation lays the head on its back.
rot = np.eye(4)

if a.tex:
    import o_voxel
    lat = torch.load(out / "shape_latent.pt")
    dev = pipe.device
    layout = pipe.pbr_attr_layout
    shape_slat = SparseTensor(feats=lat["feats"].to(dev), coords=lat["coords"].to(dev))
    res = lat["res"]
    cache = out / "tex_mesh.pt"
    t = time.time()
    if not cache.exists():
        views = mv.load_views(a.views, rembg=mv.make_rembg(pipe))
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(a.seed)
        cond = pipe.get_proj_cond_shape(
            pipe.image_cond_model_tex_1024, [views], shape_slat.coords,
            camera_angle_x=views["camera_angle_x"], distance=views["camera_distance"],
            mesh_scale=views["mesh_scale"], grid_resolution_override=res // 16)
        tex_slat = pipe.sample_tex_slat(cond, pipe.models["tex_slat_flow_model_1024"], shape_slat, {})
        del cond; torch.cuda.empty_cache()
        m = pipe.decode_latent(shape_slat, tex_slat, res)[0]
        torch.save({k: getattr(m, k).cpu() for k in ("vertices", "faces", "attrs", "coords")}, cache)
        print(f"[timing] tex sampled+decoded {time.time() - t:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    # The GLB bake simplifies a 10M+ face mesh on the GPU; it only fits once every model and latent is gone.
    for k in ("pipe", "shape_slat", "tex_slat", "m"): globals().pop(k, None)
    import gc; gc.collect(); torch.cuda.empty_cache()
    mesh = SimpleNamespace(**{k: v.cuda() for k, v in torch.load(cache).items()})
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=layout, grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1000000, texture_size=a.texture_size,
        remesh=True, remesh_band=1, remesh_project=0, use_tqdm=True)
    glb.apply_transform(rot)
    glb.export(out / "2_textured.glb")
    print(f"[timing] {time.time() - t:.0f} s total -> {out / '2_textured.glb'}")
    sys.exit()

# Shape pass: skip the texture stage, which runs in its own process (--tex).
orig_cond = pipe.get_proj_cond_shape
pipe.get_proj_cond_shape = lambda model, *x, **k: {} if model is pipe.image_cond_model_tex_1024 else orig_cond(model, *x, **k)
pipe.sample_tex_slat = lambda *x, **k: None
def decode_shape(shape_slat, tex_slat, res):
    meshes, _ = pipe.decode_shape_slat(shape_slat, res)
    for m in meshes: m.fill_holes()
    return meshes
pipe.decode_latent = decode_shape

views = mv.load_views(a.views, rembg=mv.make_rembg(pipe))
mv.check_main_view(views)
torch.cuda.reset_peak_memory_stats()
t = time.time()
res = a.resolution if a.resolution > 0 else (1024 if a.low_vram else 1536)
meshes, (shape_slat, _, res) = pipe.run_mv(views, seed=a.seed, pipeline_type=f"{res}_cascade", return_latent=True)
mesh = meshes[0]
torch.save({"coords": shape_slat.coords.cpu(), "feats": shape_slat.feats.cpu(), "res": res}, out / "shape_latent.pt")
tm = trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(), process=False)
tm.apply_transform(rot)
tm.export(out / "1_shape_raw.glb")
print(f"[timing] {time.time() - t:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
      f"{len(tm.faces)} faces -> {out / '1_shape_raw.glb'}")
