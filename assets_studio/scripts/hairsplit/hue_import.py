"""Mule's placed garment (testset/<outfit>/hue/placed.glb) -> out/hue.npy: faces of mesh.obj the cut kept are cloth.

placed.json holds the scale and shift but not the quarter turn; the turn is the one that lands most of the figure on
the kept cloth. Body head and hand parts the cut adds are ignored (they're the body's, not this mesh's)."""
import json, sys
import numpy as np, trimesh
from scipy.spatial import cKDTree
import hs
TOL = 0.006
for n in sys.argv[1:]:
    d = hs.TESTSET / n / "hue"
    meta = json.loads((d / "placed.json").read_text())
    scene = trimesh.load(d / "placed.glb")
    skin = {"head", "hand_l", "hand_r"}
    cloth = trimesh.util.concatenate([g for k, g in scene.geometry.items() if k not in skin])
    # glTF is Y-up; Blender placed it Z-up and exported back to Y-up, so both sit in the same frame.
    c = hs.mesh(n).triangles_center
    tree = cKDTree(trimesh.sample.sample_surface_even(cloth, 200000)[0])
    best = None
    for k in range(4):
        a = k * np.pi / 2
        # Blender Z-up rotation about Z is a rotation about glTF Y (x, z plane).
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        s = np.array(meta["shift"]); shift = np.array([s[0], s[2], -s[1]])
        p = (c * meta["scale"]) @ R.T + shift
        dist, _ = tree.query(p)
        hit = dist < TOL * meta["scale"] / meta["scale"]
        if best is None or hit.mean() > best[0]: best = (hit.mean(), k, hit)
    print(n, "turn", best[1] * 90, "cloth share", round(best[0], 3), "geoms", list(scene.geometry))
    hs.save(n, "hue", np.where(best[2], hs.CLOTH, hs.SKIN))
