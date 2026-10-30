"""P3-SAM automatic parts on one mesh: p3sam_run.py <mesh> <out_dir> [--prompt-bs 8] [--points 100000] [--prompts 400]

The upstream demo drops --prompt_bs, so a 24 GB card runs out of memory; this passes it through. Run from
P3-SAM/demo (its imports are relative to that folder). Writes the upstream outputs plus faces.npy (part id per face).
"""
import argparse, sys
from pathlib import Path

import numpy as np, trimesh

sys.path.insert(0, ".")
from auto_mask import AutoMask, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("mesh"); ap.add_argument("out", type=Path)
ap.add_argument("--prompt-bs", type=int, default=8)
ap.add_argument("--points", type=int, default=100000)
ap.add_argument("--prompts", type=int, default=400)
ap.add_argument("--threshold", type=float, default=0.95)
ap.add_argument("--post-process", type=int, default=0)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

model = AutoMask("/opt/seg/hf-seg/p3sam/p3sam/p3sam.safetensors")
mesh = trimesh.load(a.mesh, force="mesh")
set_seed(a.seed)
aabb, face_ids, mesh = model.predict_aabb(
    mesh, save_path=str(a.out), point_num=a.points, prompt_num=a.prompts, threshold=a.threshold,
    post_process=a.post_process, save_mid_res=True, show_info=True, seed=a.seed, is_parallel=False,
    prompt_bs=a.prompt_bs,
)
np.save(a.out / "faces.npy", np.asarray(face_ids))
mesh.export(a.out / "mesh.glb")
print("parts", len(np.unique(face_ids)), "faces", len(face_ids))
