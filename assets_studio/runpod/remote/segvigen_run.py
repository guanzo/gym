# SegviGen full segmentation guided by a 2D label map; stubs out bpy (unused with a map) and swaps background
# removal for a white-key alpha, since the label sheets sit on flat white.
import sys, types, os
sys.path.insert(0, "/opt/seg/src/SegviGen")
sys.modules["data_toolkit.bpy_render"] = types.SimpleNamespace(render_from_transforms=None)
import numpy as np, torch, json
from PIL import Image
import inference_full as F

glb, label, out, work = sys.argv[1:5]
os.makedirs(work, exist_ok=True)
os.chdir("/opt/seg/hf-trellis2")

def keyed(path):
    a = np.array(Image.open(path).convert("RGB"))
    alpha = np.where((a > 235).all(-1), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a, alpha]), "RGBA")

def preprocess(img):
    a = np.array(img); al = a[:, :, 3]
    ys, xs = np.argwhere(al > 204).T
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = max(xs.max() - xs.min(), ys.max() - ys.min())
    img = img.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((518, 518), Image.Resampling.LANCZOS)
    a = np.array(img).astype(np.float32) / 255
    return Image.fromarray((a[:, :, :3] * a[:, :, 3:4] * 255).astype(np.uint8))

cfg = json.load(open("microsoft/TRELLIS.2-4B/pipeline.json"))["args"]
gen = F.Gen3DSeg(F.models.from_pretrained("microsoft/TRELLIS.2-4B/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16"))
sd = torch.load("SegviGen/full_seg_w_2d_map.ckpt", map_location="cpu", weights_only=False)["state_dict"]
gen.load_state_dict({k.replace("gen3dseg.", ""): v for k, v in sd.items()})
gen.eval().cuda()
m = lambda n: F.models.from_pretrained(f"microsoft/TRELLIS.2-4B/ckpts/{n}_next_dc_f16c32_fp16").cuda().eval()
se, te, sdec, tdec = m("shape_enc"), m("tex_enc"), m("shape_dec"), m("tex_dec")
dino = F.DinoV3FeatureExtractor(model_name="/opt/seg/cache/trellis2-paint/dino"); dino.cuda()

import trimesh
mesh = trimesh.load(glb, force="mesh")
mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices), 2)), material=trimesh.visual.material.PBRMaterial(
    baseColorTexture=Image.new("RGB", (4, 4), (160, 160, 160)), metallicFactor=0.0, roughnessFactor=1.0))
grey = os.path.join(work, "grey.glb"); mesh.export(grey)
vxz = os.path.join(work, "input.vxz")
F.process_glb_to_vxz(grey, vxz)
shape_slat, meshes, subs, tex_slat = F.vxz_to_latent_slat(se, sdec, te, vxz)
img = preprocess(keyed(label)); img.save(os.path.join(work, "cond.png"))
cond = F.get_cond(dino, [img])
# SEED pins the sampling noise so runs with different label maps can be compared.
torch.manual_seed(int(os.environ.get("SEED", "0")))
o = F.tex_slat_sample_single(gen, F.Sampler(), cfg, shape_slat, tex_slat, cond)
with torch.no_grad():
    tv = tdec(o, guide_subs=subs) * 0.5 + 0.5
F.slat_to_glb(meshes, tv).export(out)
print("segvigen ok", out)
