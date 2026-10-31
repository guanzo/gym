"""FLUX 3 Image Klein edit test: one or more reference images and a prompt, FP8 transformer.

Run with the flux3_klein venv (~/.cache/assets-studio/venvs/flux3_klein) after `source gpu-env.sh`:
    try_flux3_klein.py <prompt.txt> <out_dir> <ref.png> [<ref.png> ...] [--seeds 7,8] [--steps 16]

No prompt upsampler (18.8 GB): the prompt is used as written. Components move to the GPU only while they run, so the
text encoder (8.9 GB) and the transformer (6.3 GB) never sit there together.
"""

import argparse
import os
import time
from pathlib import Path

import torch
from diffusers import BFLQuantizationConfig, ComponentsManager, Flux3Transformer2DModel
from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import Flux3DistilledAutoBlocks
from huggingface_hub import snapshot_download
from PIL import Image

REPO = "black-forest-labs/flux-3-image-klein"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("refs", type=Path, nargs="+")
    ap.add_argument("--seeds", default="7,8")
    ap.add_argument("--steps", type=int, default=16)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt.read_text().strip()
    refs = [Image.open(p).convert("RGB") for p in args.refs]

    started = time.perf_counter()
    weights = Path(os.environ.get("KLEIN_WEIGHTS") or snapshot_download(REPO, allow_patterns=["*.json", "text_encoder/*", "vae/*", "variants/fp8r/*"]))
    transformer = Flux3Transformer2DModel.from_single_file(
        str(weights / "variants/fp8r/model.safetensors"),
        quantization_config=BFLQuantizationConfig(compute_dtype=torch.bfloat16),
        config=str(weights),
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
    )
    components = ComponentsManager()
    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop("prompt_upsampler")
    pipe = blocks.init_pipeline(str(weights), components_manager=components)
    pipe.load_components(names=["text_encoder", "tokenizer", "vae"], dtype=torch.bfloat16)
    pipe.update_components(transformer=transformer)
    components.enable_auto_cpu_offload(device="cuda")
    # Untiled decode at 2K runs out of VRAM beside the user's Godot and Blender windows.
    pipe.vae.use_tiling = True
    print(f"load {time.perf_counter() - started:.1f} s", flush=True)

    for seed in (int(s) for s in args.seeds.split(",")):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        image = pipe(
            prompt=prompt,
            image=refs if len(refs) > 1 else refs[0],
            num_inference_steps=args.steps,
            generator=torch.Generator().manual_seed(seed),
            output="images",
        )[0]
        took = time.perf_counter() - t0
        out = args.out_dir / f"klein_seed{seed}.png"
        image.save(out)
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"seed {seed}: {took:.1f} s, {image.width}x{image.height}, peak VRAM {peak:.1f} GB -> {out}", flush=True)


if __name__ == "__main__":
    main()
