"""Hunyuan3D-2mv shape from four views, framed at one shared scale.

Usage (hunyuan3d21 venv, U2NET_HOME set):
    python shape_mv.py <sheet.png | views_dir> <out_dir> [--seed N] [--octree 384]

pipeline.py runs this as its four-view shape step.

A sheet is a 2x2 turnaround: front top-left, left top-right, back bottom-left, right bottom-right. A views dir holds
ref_{front,left,back,right}.png. Cut-outs land in out_dir as cut_*.png and are reused when present.
"""
import argparse, contextlib, os, sys, time
from pathlib import Path

import numpy as np, rembg, torch
from PIL import Image
sys.path.insert(0, os.path.expanduser("~/.cache/assets-studio/hunyuan3d-source"))
from hy3dgen.shapegen import preprocessors as P
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover
from huggingface_hub import snapshot_download

torch.set_grad_enabled(False)
VIEWS = ("front", "left", "back", "right")
SIZE, BORDER = 1024, 0.15


def gaps(occupied):
    """(start, end) runs of empty rows/columns."""
    runs, start = [], None
    for i, o in enumerate(list(occupied) + [True]):
        if not o and start is None: start = i
        elif o and start is not None: runs.append((start, i)); start = None
    return runs


def split_at_widest_gap(alpha, axis):
    occ = (alpha > 32).sum(axis=axis) > 2  # a few stray pixels from panel divider lines don't count as content
    inner = [g for g in gaps(occ) if g[0] > 0 and g[1] < len(occ)]
    if not inner: raise SystemExit("sheet: no gap between panels")
    s, e = max(inner, key=lambda g: g[1] - g[0])
    return (s + e) // 2


def cut_sheet(sheet, out, sess):
    cut = rembg.remove(sheet.convert("RGB"), session=sess)
    a = np.asarray(cut)[..., 3]
    y = split_at_widest_gap(a, 1)
    for row, (y0, y1), names in ((0, (0, y), VIEWS[:2]), (1, (y, a.shape[0]), VIEWS[2:])):
        x = split_at_widest_gap(a[y0:y1], 0)
        for (x0, x1), n in zip(((0, x), (x, a.shape[1])), names):
            cut.crop((x0, y0, x1, y1)).save(out / f"cut_{n}.png")


def shared_scale(views):
    # Ship height is the same in every view; scale each view so its height matches, then fit the largest extent.
    boxes = {k: Image.fromarray((np.asarray(v)[..., 3] > 32).astype(np.uint8) * 255).getbbox() for k, v in views.items()}
    ext = {k: (b[2] - b[0]) / (b[3] - b[1]) for k, b in boxes.items()}
    unit = SIZE * (1 - BORDER) / max(1.0, *ext.values())
    res = {}
    for k, v in views.items():
        b = boxes[k]; s = unit / (b[3] - b[1])
        crop = v.crop(b).resize((max(1, round((b[2] - b[0]) * s)), max(1, round((b[3] - b[1]) * s))), Image.LANCZOS)
        canvas = Image.new("RGBA", (SIZE, SIZE)); canvas.paste(crop, ((SIZE - crop.width) // 2, (SIZE - crop.height) // 2))
        res[k] = canvas
    return res


def no_recenter(image, border_ratio=0.2):
    # Views arrive framed by shared_scale; only composite onto white.
    mask = image[..., 3:].astype(np.float32) / 255
    return (image[..., :3] * mask + 255 * (1 - mask)).clip(0, 255).astype(np.uint8), (mask[..., 0] * 255).astype(np.uint8)
P.ImageProcessorV2.recenter = staticmethod(no_recenter)


@contextlib.contextmanager
def no_random_init():
    # Upstream builds the DiT with random init, then overwrites it with the checkpoint.
    names = [n for n in dir(torch.nn.init) if n.endswith("_") and not n.startswith("_")]
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names: setattr(torch.nn.init, n, lambda tensor, *_, **__: tensor)
    try: yield
    finally:
        for n, f in saved.items(): setattr(torch.nn.init, n, f)


ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--octree", type=int, default=384)
a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
if not all((out / f"cut_{v}.png").exists() for v in VIEWS):
    sess = rembg.new_session("isnet-general-use")
    if a.src.is_file(): cut_sheet(Image.open(a.src), out, sess)
    else:
        for v in VIEWS: rembg.remove(Image.open(a.src / f"ref_{v}.png").convert("RGB"), session=sess).save(out / f"cut_{v}.png")

views = shared_scale({v: Image.open(out / f"cut_{v}.png").convert("RGBA") for v in VIEWS})
strip = Image.new("RGB", (SIZE * 4, SIZE), "white")
for i, v in enumerate(VIEWS): strip.paste(views[v], (SIZE * i, 0), views[v])
strip.save(out / "framed_views.png")

w = snapshot_download("tencent/Hunyuan3D-2mv", allow_patterns=["hunyuan3d-dit-v2-mv/*"])
t = time.time()
with no_random_init():
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(w, subfolder="hunyuan3d-dit-v2-mv", use_safetensors=True,
                                                            variant="fp16", device="cuda")
print(f"load {time.time()-t:.1f}s", flush=True)
t = time.time(); torch.cuda.reset_peak_memory_stats()
mesh = pipe(image=views, num_inference_steps=50, octree_resolution=a.octree, num_chunks=20000,
            generator=torch.manual_seed(a.seed), output_type="trimesh")[0]
for f in (FloaterRemover(), DegenerateFaceRemover()): mesh = f(mesh)
mesh.export(out / "1_shape.glb")
print(f"shape: {time.time()-t:.1f}s faces {len(mesh.faces)} vram {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
