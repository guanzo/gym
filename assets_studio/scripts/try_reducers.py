"""Compare polygon reducers on one high mesh. Writes <out_dir>/<variant>.glb for each.

Usage (hunyuan3d21 venv, has pymeshlab): python try_reducers.py <high.glb> <out_dir> [--faces 7100]
"""
import argparse, time
from pathlib import Path

import pymeshlab, trimesh

ap = argparse.ArgumentParser()
ap.add_argument("high", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--faces", type=int, default=7100)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
src = trimesh.load(a.high, force="mesh")


def quadric(ms, faces, planar):
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, qualitythr=0.5, preservenormal=True,
        preservetopology=True, optimalplacement=True, planarquadric=planar, planarweight=0.002, autoclean=True)


def plain(ms): quadric(ms, a.faces, False)
def planar(ms): quadric(ms, a.faces, True)
def smooth_planar(ms):
    ms.apply_coord_taubin_smoothing(stepsmoothnum=10)
    quadric(ms, a.faces, True)
def staged(ms):
    ms.apply_coord_taubin_smoothing(stepsmoothnum=10)
    quadric(ms, 60000, True)
    ms.apply_coord_taubin_smoothing(stepsmoothnum=3)
    quadric(ms, a.faces, True)


for fn in (plain, planar, smooth_planar, staged):
    t = time.time()
    ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(src.vertices, src.faces))
    ms.meshing_remove_duplicate_vertices(); ms.meshing_merge_close_vertices()
    fn(ms)
    m = ms.current_mesh()
    trimesh.Trimesh(m.vertex_matrix(), m.face_matrix()).export(a.out / f"{fn.__name__}.glb")
    print(f"{fn.__name__}: {m.face_number()} faces, {time.time()-t:.1f}s", flush=True)
