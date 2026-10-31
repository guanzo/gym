"""Hair split test bench: shared labels, per head in ~/asset-runs/hair_split/<head>/.

mesh.obj is the shared input, key.npy the answer key, out/<method>.npy each method's labels; all hold one class per
face of mesh.obj.
"""
import colorsys, os
from pathlib import Path
import numpy as np, trimesh

# BENCH=cloth switches to the skin-vs-cloth set: dressed figures in ~/asset-runs/cloth_split/<outfit>/.
BENCH = os.environ.get("BENCH", "hair")
TESTSET = Path("/mnt/e/workspace/mule/worktrees/new-npc/.local") / ("cloth_look" if BENCH == "cloth" else "hair_look") / "testset"
SKIN, HAIR, BEARD, MOUS, BROW, LIPS, HAT = range(7)
CLOTH, SHOES = 7, 8
if BENCH == "cloth":
    ROOT = Path.home() / "asset-runs/cloth_split"
else:
    ROOT = Path.home() / "asset-runs/hair_split"
CLASSES = ["skin", "hair", "beard", "moustache", "brow", "lips", "hat", "cloth", "shoes"]
SHOW = np.array([(165, 165, 160), (205, 40, 40), (40, 60, 215), (150, 60, 220), (40, 190, 40), (240, 210, 20), (240, 140, 30),
                 (40, 150, 200), (90, 60, 40)], np.uint8)


def heads():
    return sorted(p.name for p in ROOT.iterdir() if (p / "mesh.obj").exists())


def mesh(head):
    return trimesh.load(ROOT / head / "mesh.obj", process=False, force="mesh")


def save(head, name, lab):
    p = ROOT / head / ("key.npy" if name == "key" else f"out/{name}.npy")
    p.parent.mkdir(exist_ok=True); np.save(p, np.asarray(lab, np.int8))


def load(head, name):
    return np.load(ROOT / head / ("key.npy" if name == "key" else f"out/{name}.npy"))


def export(m, lab, out):
    m = m.copy(); m.unmerge_vertices()
    c = np.repeat(SHOW[lab], 3, 0)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.c_[c, np.full(len(c), 255, np.uint8)])
    m.export(out)


def face_colors_from(m, colored):
    """Colour per face of m, read from a coloured mesh of the same surface by nearest point."""
    src = trimesh.load(colored, force="mesh")
    if not hasattr(src.visual, "vertex_colors") or src.visual.kind != "vertex":
        src.visual = src.visual.to_color()
    _, _, tri = trimesh.proximity.closest_point(src, m.triangles_center)
    vc = src.visual.vertex_colors[:, :3].astype(float)
    return vc[src.faces[tri]].mean(1)


def hue_classes(rgb, rules, sat_min=0.35):
    """rules: list of (hue_lo, hue_hi, class); grey (low saturation) is skin, dark grey is headwear."""
    hsv = np.array([colorsys.rgb_to_hsv(*c) for c in rgb / 255.0])
    h = hsv[:, 0] * 360
    lab = np.full(len(rgb), SKIN, np.int8)
    col = hsv[:, 1] > sat_min
    lab[~col & (hsv[:, 2] < 0.25)] = HAT
    for lo, hi, k in rules:
        lab[col & (((h >= lo) & (h < hi)) if lo < hi else ((h >= lo) | (h < hi)))] = k
    return lab


def id_to_face(head, d):
    """Blender polygon index -> face of mesh.obj, by nearest centre (the importer may drop or reorder faces)."""
    from scipy.spatial import cKDTree
    c = np.load(Path(d) / "centers.npy")
    _, f = cKDTree(mesh(head).triangles_center).query(c)
    return f


def read_ids(path, lut):
    from PIL import Image
    a = np.array(Image.open(path).convert("RGB")).astype(np.int64)
    i = a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536 - 1
    return np.where(i >= 0, lut[np.clip(i, 0, len(lut) - 1)], -1)
