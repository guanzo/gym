"""Time Qwen-Image edits per transformer placement (disk, ram, gpu).

Run with the qwen_image venv's python after `source gpu-env.sh`:
    bench_qwen_image.py <image.png> <prompt.txt> <out_dir> [--placements ram,disk] [--steps 8]

Each placement loads the server fresh in a child process, so one's VRAM and
pinned RAM never overlap the next. Prints load time, encode time, seconds per
step and peak VRAM, and saves each result image for comparison.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_one(image: Path, prompt: str, out_dir: Path, steps: int, size: str) -> dict:
    import torch
    from PIL import Image
    from qwen_image_model_server.server import EDIT_SIZES, KV_CACHE_SIZES, QwenImageServer

    started = time.perf_counter()
    server = QwenImageServer()
    server.load()
    loaded = time.perf_counter() - started
    pipeline = server._pipeline
    torch.cuda.reset_peak_memory_stats()

    marks: list[float] = []

    def on_step(_pipe, _i, _t, kwargs):
        torch.cuda.synchronize()
        marks.append(time.perf_counter())
        return kwargs

    def edit():
        return pipeline(
            prompt=prompt,
            image=Image.open(image).convert("RGB"),
            output_resolution=EDIT_SIZES[size],
            use_kv_cache=size in KV_CACHE_SIZES,
            num_inference_steps=steps,
            generator=torch.Generator(device="cpu").manual_seed(7),
            callback_on_step_end=on_step,
        ).images[0]

    # The first request also pays for cold disk reads and pinning; the server
    # stays loaded, so the second one is what every later job costs.
    t0 = time.perf_counter()
    edit()
    first_total = time.perf_counter() - t0
    marks.clear()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = edit()
    total = time.perf_counter() - t0
    placement = os.environ.get("QWEN_IMAGE_TRANSFORMER", "default")
    result.convert("RGB").save(out_dir / f"{placement}.png")
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    return {
        "placement": placement,
        "load_s": round(loaded, 1),
        "to_first_step_s": round(marks[0] - t0, 1),
        "step_s": round(sum(gaps) / len(gaps), 2) if gaps else None,
        "first_request_s": round(first_total, 1),
        "total_s": round(total, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--placements", default="ram,disk")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--size", default="1K")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt.read_text().strip()

    if args.child:
        print(json.dumps(run_one(args.image, prompt, args.out_dir, args.steps, args.size)))
        return

    for placement in args.placements.split(","):
        env = {**os.environ, "QWEN_IMAGE_TRANSFORMER": placement}
        command = [sys.executable, __file__, str(args.image), str(args.prompt), str(args.out_dir),
                   "--steps", str(args.steps), "--size", args.size, "--child"]
        done = subprocess.run(command, env=env, capture_output=True, text=True)
        if done.returncode:
            print(f"{placement}: failed\n{done.stderr[-2000:]}", flush=True)
        else:
            print(done.stdout.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
