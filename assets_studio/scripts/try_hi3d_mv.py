"""Hi3D refine conditioned on four views instead of one.

Upstream Hi3D sees one image, so it invents surfaces that image doesn't show (ship 3's engine face came out a flat
disc). Here every view is encoded and the sampler uses all of them, like TRELLIS's multi-image modes:
- stochastic: each denoising step uses the next view in turn (same cost as one view)
- average: each step averages the velocity over all views (one forward pass per view per step)

Usage (hi3d venv, env from the server's justfile):
    python try_hi3d_mv.py <coarse.glb> <views_dir with cut_{front,left,back,right}.png> <out.glb>
        [--mode stochastic|average] [--resolution 1024] [--seed 42] [--extra img.png ...]
"""
import argparse, itertools, sys, time
from pathlib import Path

import torch
from PIL import Image

from hi3d_model_server.server import Hi3DServer, Params, read_mesh

ap = argparse.ArgumentParser()
ap.add_argument("coarse", type=Path); ap.add_argument("views", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--mode", choices=("stochastic", "average"), default="stochastic")
ap.add_argument("--resolution", type=int, default=1024); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--extra", type=Path, nargs="*", default=[])
a = ap.parse_args()

t = time.time()
server = Hi3DServer(); server.load()
print(f"load {time.time()-t:.1f}s", flush=True)

from sparc3d.pipelines import sparc3d_pipeline
from sparc3d.utils import image as image_utils

prepare_one = image_utils.prepare_image
image_utils.prepare_image = lambda img: [prepare_one(i) for i in img] if isinstance(img, list) else prepare_one(img)

pipe = server._pipeline
encode_one = pipe.conditioner
pipe.conditioner = lambda img: torch.cat([encode_one(i) for i in img]) if isinstance(img, list) else encode_one(img)

guided_one = sparc3d_pipeline.Sparc3DPipeline._guided_velocity
turn = itertools.count()


def guided_views(transformer, sample, timestep, condition, negative_condition):
    views = condition.shape[0]
    negative = negative_condition[:1]
    if views == 1:
        return guided_one(transformer, sample, timestep, condition, negative)
    if a.mode == "stochastic":
        i = next(turn) % views
        return guided_one(transformer, sample, timestep, condition[i:i + 1], negative)
    return sum(guided_one(transformer, sample, timestep, condition[i:i + 1], negative) for i in range(views)) / views


pipe._guided_velocity = guided_views

images = [Image.open(a.views / f"cut_{v}.png") for v in ("front", "left", "back", "right")]
images += [Image.open(p) for p in a.extra]
params = Params(resolution=a.resolution)
coarse = read_mesh(a.coarse.read_bytes())
t = time.time(); torch.cuda.reset_peak_memory_stats()
out = server._one(images, coarse, a.seed, params)
a.out.write_bytes(out.data)
print(f"refine {a.mode} x{len(images)}: {time.time()-t:.1f}s vram {torch.cuda.max_memory_allocated()/2**30:.1f} GiB "
      f"{out.meta}", flush=True)
