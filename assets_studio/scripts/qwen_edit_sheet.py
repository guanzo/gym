# qwen venv: qwen_edit.py <image> <prompt.txt> <out_dir> [size]
import sys, time
from pathlib import Path
import torch
from PIL import Image
from qwen_image_model_server.server import EDIT_SIZES, KV_CACHE_SIZES, QwenImageServer
image, prompt, out = Path(sys.argv[1]), Path(sys.argv[2]).read_text().strip(), Path(sys.argv[3])
size = sys.argv[4] if len(sys.argv) > 4 else "2K"
out.mkdir(parents=True, exist_ok=True)
server = QwenImageServer(); server.load()
for seed in (7, 8):
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    result = server._pipeline(prompt=prompt, image=Image.open(image).convert("RGB"),
        output_resolution=EDIT_SIZES[size], use_kv_cache=size in KV_CACHE_SIZES,
        num_inference_steps=8, generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
    path = out / f"qwen_seed{seed}.png"; result.save(path)
    print(f"seed {seed}: {time.perf_counter()-t0:.1f} s, {result.size}, peak VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
