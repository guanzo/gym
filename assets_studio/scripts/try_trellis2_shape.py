"""TRELLIS.2 shape only (no texture) on one cut-out image, 1024 and 1536 cascades.

Each model is loaded just before its stage and freed after it: holding all of them at once took 18 GB of RAM,
and upstream builds each 1.3B model in fp32 with random init before copying the bf16 weights over it.

Usage (trellis2_paint venv, ATTN_BACKEND=flash_attn SPARSE_ATTN_BACKEND=flash_attn):
    python try_trellis2_shape.py <cutout.png> <out_dir>
"""
import contextlib, gc, json, os, sys, time
from pathlib import Path

import torch, trimesh
from PIL import Image
from huggingface_hub import snapshot_download

src = Path(os.path.expanduser("~/.cache/assets-studio/trellis2-source")); sys.path.insert(0, str(src))
root = Path(os.path.expanduser("~/.cache/assets-studio/trellis2-paint"))
torch.set_grad_enabled(False)
NAMES = {
    "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16",
    "shape_slat_decoder": "ckpts/shape_dec_next_dc_f16c32_fp16",
    "shape_slat_flow_model_512": "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
    "shape_slat_flow_model_1024": "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16",
}
snapshot_download("microsoft/TRELLIS.2-4B", local_dir=root / "weights",
                  allow_patterns=["pipeline.json"] + [f"{v}.*" for v in NAMES.values()])
ssd = snapshot_download("microsoft/TRELLIS-image-large", allow_patterns=["ckpts/ss_dec_conv3d_16l8_fp16.*"])
PATHS = {k: str(root / "weights" / v) for k, v in NAMES.items()}
PATHS["sparse_structure_decoder"] = f"{ssd}/ckpts/ss_dec_conv3d_16l8_fp16"

from trellis2 import models
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
from trellis2.pipelines import samplers
from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline


@contextlib.contextmanager
def no_random_init():
    names = [n for n in dir(torch.nn.init) if n.endswith("_") and not n.startswith("_")]
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names:
        setattr(torch.nn.init, n, lambda tensor, *_, **__: tensor)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(torch.nn.init, n, f)


class Lazy(dict):
    """Loads a model on first access; drop() frees it."""
    def __missing__(self, key):
        t = time.time()
        with no_random_init():
            m = models.from_pretrained(PATHS[key]).eval()
        print(f"  load {key}: {time.time()-t:.1f}s", flush=True)
        self[key] = m
        return m

    def drop(self, *keys):
        for k in keys:
            self.pop(k, None)
        gc.collect(); torch.cuda.empty_cache()


args = json.loads((root / "weights/pipeline.json").read_text())["args"]
sp = lambda k: getattr(samplers, args[k]["name"])(**args[k]["args"])
parts = Lazy()
p = Trellis2ImageTo3DPipeline(
    models={"_": torch.nn.Identity()}, sparse_structure_sampler=sp("sparse_structure_sampler"),
    shape_slat_sampler=sp("shape_slat_sampler"),
    sparse_structure_sampler_params=args["sparse_structure_sampler"]["params"],
    shape_slat_sampler_params=args["shape_slat_sampler"]["params"],
    shape_slat_normalization=args["shape_slat_normalization"],
    image_cond_model=DinoV3FeatureExtractor(str(root / "dino")), rembg_model=None, low_vram=True)
p.models = parts
p.cuda()

image, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
img = p.preprocess_image(Image.open(image))
for hr in (1024, 1536):
    t = time.time(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(42)
    c512, c1024 = p.get_cond([img], 512), p.get_cond([img], 1024)
    coords = p.sample_sparse_structure(c512, 32, 1, {})
    parts.drop("sparse_structure_flow_model", "sparse_structure_decoder")
    slat, res = p.sample_shape_slat_cascade(c512, c1024, parts["shape_slat_flow_model_512"],
        parts["shape_slat_flow_model_1024"], 512, hr, coords, {}, 49152)
    parts.drop("shape_slat_flow_model_512", "shape_slat_flow_model_1024")
    m = p.decode_shape_slat(slat, res)[0][0]; m.fill_holes()
    parts.drop("shape_slat_decoder")
    tm = trimesh.Trimesh(m.vertices.cpu().numpy(), m.faces.cpu().numpy(), process=False)
    tm.export(out / f"1_shape_trellis_{hr}.glb")
    print(f"{hr} (res {res}): {time.time()-t:.1f}s faces {len(tm.faces)} "
          f"vram {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
