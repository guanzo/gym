"""Bake a cached textured Pixal3D mesh (tex_mesh.pt) to GLB in a process that loads no models.
A 1536 run decodes ~15M faces, too many for the GPU simplifier on 16 GB, so it is first cut on the CPU.
  python export_tex.py <run_dir> [--pre 3000000] [--target 1000000] [--texture_size 2048] [--remesh]"""
import argparse, time
from pathlib import Path
import numpy as np, torch, o_voxel, fast_simplification

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--remesh", action="store_true")
ap.add_argument("--pre", type=int, default=3000000)
ap.add_argument("--target", type=int, default=1000000); ap.add_argument("--texture_size", type=int, default=2048)
a = ap.parse_args()
run = Path(a.run)
m = torch.load(run / "tex_mesh.pt")
res = torch.load(run / "shape_latent.pt")["res"]
layout = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
t = time.time()
v, f = m["vertices"].float().numpy(), m["faces"].numpy()
if len(f) > a.pre:
    v, f = fast_simplification.simplify(v, f, target_reduction=1 - a.pre / len(f))
    print(f"[cpu] {len(m['faces'])} -> {len(f)} faces in {time.time() - t:.0f} s")
glb = o_voxel.postprocess.to_glb(
    vertices=torch.from_numpy(v.astype(np.float32)).cuda(), faces=torch.from_numpy(f.astype(np.int32)).cuda(),
    attr_volume=m["attrs"].cuda(), coords=m["coords"].cuda(),
    attr_layout=layout, grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=a.target, texture_size=a.texture_size,
    remesh=a.remesh, remesh_band=1, remesh_project=0, use_tqdm=True)
# The baked GLB comes out lying on its back (unlike the raw decode); stand it up facing glTF +Z.
glb.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64))
glb.export(run / "2_textured.glb")
print(f"[timing] {time.time() - t:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB -> {run / '2_textured.glb'}")
