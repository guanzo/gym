# Copies SegviGen's texture colours onto the original mesh's faces. SegviGen returns a remeshed, Z-up copy normalised
# to a unit box, so rotate it Y-up and fit its box to the original's before the nearest-surface lookup.
import sys, numpy as np, trimesh
from PIL import Image
orig, seg, out = sys.argv[1:4]
o = trimesh.load(orig, force="mesh", process=False)
s = trimesh.load(seg, force="mesh", process=False)
for name, R in [("x-90", trimesh.transformations.rotation_matrix(-np.pi/2, [1,0,0])), ("x+90", trimesh.transformations.rotation_matrix(np.pi/2, [1,0,0])), ("id", np.eye(4))]:
    t = s.copy(); t.apply_transform(R)
    lo, hi = t.bounds; olo, ohi = o.bounds
    t.apply_scale((ohi - olo).max() / (hi - lo).max()); t.apply_translation((olo + ohi) / 2 - t.bounds.mean(0))
    c = o.triangles_center[::50]
    _, d, _ = trimesh.proximity.closest_point(t, c)
    print(name, "mean dist", d.mean() / (ohi - olo).max())
    if name == "x-90" or d.mean() < best[0] if 'best' in dir() else True:
        best = (d.mean(), t) if 'best' not in dir() or d.mean() < best[0] else best
t = best[1]
pts, _, tri = trimesh.proximity.closest_point(t, o.triangles_center)
bary = trimesh.triangles.points_to_barycentric(t.triangles[tri], pts)
uv = (t.visual.uv[t.faces[tri]] * bary[:, :, None]).sum(1)
tex = np.array(t.visual.material.baseColorTexture.convert("RGB"))
h, w = tex.shape[:2]
col = tex[((1 - uv[:, 1] % 1) * (h - 1)).astype(int), (uv[:, 0] % 1 * (w - 1)).astype(int)]
o.unmerge_vertices()
c = np.repeat(col, 3, axis=0)
o.visual = trimesh.visual.ColorVisuals(o, vertex_colors=np.c_[c, np.full(len(c), 255)])
o.export(out); print("ok", out)
