# Union of SAM 3 text-prompt masks per view: writes <dir>/sam3.npz with one bool stack per prompt.
import sys, glob, numpy as np, torch
from PIL import Image
from transformers import Sam3Processor, Sam3Model
d = sys.argv[1]; prompts = sys.argv[2].split(",")
model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).cuda().eval()
proc = Sam3Processor.from_pretrained("facebook/sam3")
SMALL = {"lips", "eyebrow", "mustache"}
files = sorted(glob.glob(f"{d}/v*.png"))
# Reruns only add prompts missing from an earlier run.
try: res = dict(np.load(f"{d}/sam3.npz"))
except FileNotFoundError: res = {}
HAT = ["hat", "turban", "headscarf"]
for p in prompts:
    if p in res or p == "hairstyle" and "hair" in res: continue
    stack = []
    for f in files:
        im = Image.open(f).convert("RGB")
        inp = proc(images=im, text=p, return_tensors="pt").to("cuda")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.no_grad(): out = model(**inp)
        r = proc.post_process_instance_segmentation(out, threshold=0.4, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist())[0]
        m = r["masks"].cpu().numpy().astype(bool)
        if p in SMALL and len(m):
            fg = (np.array(im).max(-1) > 8).sum()
            m = m[m.reshape(len(m), -1).sum(1) < 0.04 * fg]
        stack.append(m.any(0) if len(m) else np.zeros(im.size[::-1], bool))
        print(p, f[-7:], len(m), [round(float(s), 2) for s in r["scores"]][:4])
    res[p] = np.stack(stack)
if "hairstyle" in res: res["hair"] = res["hair"] | res.pop("hairstyle")
if any(h in res for h in HAT): res["hat_all"] = np.any([res[h] for h in HAT if h in res], 0)
np.savez_compressed(f"{d}/sam3.npz", **res)
