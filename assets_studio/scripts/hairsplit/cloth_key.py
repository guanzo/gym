"""Draft cloth key: the refined labels, feet closed up as shoes (pale shoes read as skin), flecks folded into their surroundings. Usage: BENCH=cloth py.sh cloth_key.py outfit..."""
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import hs

FLECK = 0.0015  # share of total area below which a same-class patch counts as projection noise
CLOTH_FLECK = 0.004  # cloth strays on arms run larger; the smallest real piece, a cap, is well above this


def clean(m, lab):
    lab = lab.copy(); adj = m.face_adjacency; area = m.area_faces; n = len(lab)
    for _ in range(6):
        same = lab[adj[:, 0]] == lab[adj[:, 1]]
        g = coo_matrix((np.ones(same.sum()), (adj[same, 0], adj[same, 1])), shape=(n, n))
        _, comp = connected_components(g, directed=False)
        size = np.bincount(comp, area)
        small = size[comp] < np.where(lab == hs.CLOTH, CLOTH_FLECK, FLECK) * area.sum()
        if not small.any(): break
        votes = np.zeros((n, len(hs.CLASSES)))
        for a, b in ((adj[:, 0], adj[:, 1]), (adj[:, 1], adj[:, 0])):
            np.add.at(votes, (a, lab[b]), ~small[b])
        fix = small & (votes.sum(1) > 0)
        lab[fix] = votes[fix].argmax(1)
    return lab


if __name__ == "__main__":
    for h in sys.argv[1:]:
        if (hs.ROOT / h / "key.npy").exists(): sys.exit(f"{h} already has a key")
        m = hs.mesh(h); p = hs.load(h, "refine"); y = m.triangles_center[:, 1]
        ankle = np.percentile(y[hs.load(h, "proj") == hs.SHOES], 90)
        k = clean(m, np.where((p == hs.SKIN) & (y < ankle), hs.SHOES, p).astype(np.int8))
        hs.save(h, "key", k)
        a = m.area_faces
        print(h, "changed", f"{a[k != p].sum() / a.sum():.3f}", {hs.CLASSES[c]: round(float(a[k == c].sum() / a.sum()), 3) for c in np.unique(k)})
