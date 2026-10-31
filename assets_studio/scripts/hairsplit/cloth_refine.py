"""Sharpen the projected labels with the painted mesh: a per-outfit colour model learnt from faces the projection is sure
of, then a graph cut that keeps edges on colour changes. Writes out/refine.npy. Usage: BENCH=cloth py.sh cloth_refine.py outfit..."""
import sys
import numpy as np, trimesh, maxflow
from PIL import Image
from scipy.spatial import cKDTree
import hs

USED = [hs.SKIN, hs.HAIR, hs.CLOTH, hs.SHOES]
COLOUR, SMOOTH, SIGMA = 0.75, 1.2, 14.0


def lab(rgb):
    c = rgb / 255.0; c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]) / [.9505, 1, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.c_[116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])]


def face_rgb(h, m):
    """Painted colour per face of mesh.obj, sampled from the texture of the painted mesh."""
    src = trimesh.load(hs.ROOT / h / "final_5000.glb", force="mesh")
    tex = np.array(src.visual.material.baseColorTexture.convert("RGB")).astype(float)
    pts, _, tri = trimesh.proximity.closest_point(src, m.triangles_center)
    bc = trimesh.triangles.points_to_barycentric(src.triangles[tri], pts)
    uv = (src.visual.uv[src.faces[tri]] * bc[..., None]).sum(1)
    H, W = tex.shape[:2]
    return tex[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1)]


def unaries(h, m, c, fr=None):
    """fr: per-face class shares for USED, default the projection's."""
    if fr is None: fr = np.load(hs.ROOT / h / "proj_fr.npz")["fr"][USED].T.astype(float)
    tot = fr.sum(1, keepdims=True); prior = np.where(tot > 0, fr / np.maximum(tot, 1e-9), 1 / len(USED))
    sure = prior.max(1) > 0.97
    like = np.zeros_like(prior); near = 1 / len(USED) * np.ones(len(USED))
    tree = cKDTree(c[sure]); k = prior[sure].argmax(1)
    d, i = tree.query(c, k=40)
    for j in range(len(USED)): like[:, j] = (np.exp(-(d / 8.0) ** 2) * (k[i] == j)).sum(1)
    s = like.sum(1, keepdims=True); like = np.where(s > 1e-6, like / np.maximum(s, 1e-6), near)
    return -np.log(COLOUR * like + (1 - COLOUR) * prior + 1e-3)


def cut(m, U, c):
    adj = m.face_adjacency; e = m.face_adjacency_edges; L = np.linalg.norm(m.vertices[e[:, 0]] - m.vertices[e[:, 1]], axis=1)
    d2 = ((c[adj[:, 0]] - c[adj[:, 1]]) ** 2).sum(1)
    w = SMOOTH * L / L.mean() * (0.05 + np.exp(-d2 / (2 * SIGMA ** 2)))
    x = U.argmin(1)
    n = len(x)
    for _ in range(3):
        for a in range(U.shape[1]):
            g = maxflow.Graph[float](n, len(adj)); nodes = g.add_nodes(n)
            g.add_grid_tedges(nodes, U[:, a], U[np.arange(n), x])
            for (p, q), v in zip(adj, w):
                xp, xq = x[p], x[q]
                # alpha expansion, Potts: only pairs that disagree after the move pay
                if xp == xq:
                    if xp != a: g.add_edge(p, q, v, v)
                else:
                    t = g.add_nodes(1)[0]
                    g.add_edge(p, t, v if xp != a else 0, v if xp != a else 0)
                    g.add_edge(q, t, v if xq != a else 0, v if xq != a else 0)
                    g.add_tedge(t, 0, v)
            g.maxflow()
            flip = np.array(g.get_grid_segments(nodes))
            x = np.where(flip, a, x)
    return x


if __name__ == "__main__":
    for h in sys.argv[1:]:
        m = hs.mesh(h); rgb = face_rgb(h, m); c = lab(rgb)
        x = cut(m, unaries(h, m, c), c)
        out = np.array(USED, np.int8)[x]
        hs.save(h, "refine", out)
        a = m.area_faces; p = hs.load(h, "proj")
        print(h, "changed", f"{a[out != p].sum() / a.sum():.3f}", flush=True)
