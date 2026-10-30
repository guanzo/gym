"""Label operations shared by answer-key building and post-processing methods."""
import numpy as np, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def compose(base, *layers):
    """Start from base labels; each (labels, classes) layer overwrites where it says one of its classes."""
    out = base.copy()
    for lab, ks in layers:
        out[np.isin(lab, ks)] = lab[np.isin(lab, ks)]
    return out


def adjacency(m):
    a = m.face_adjacency
    return coo_matrix((np.ones(len(a) * 2), (np.r_[a[:, 0], a[:, 1]], np.r_[a[:, 1], a[:, 0]])), shape=(len(m.faces),) * 2).tocsr()


def absorb_islands(m, lab, min_area_frac=0.002, adj=None):
    """Same-label patches smaller than min_area_frac of the mesh take the label most common on their border."""
    adj = adjacency(m) if adj is None else adj
    area = m.area_faces; total = area.sum(); lab = lab.copy()
    for _ in range(3):
        a = adj.tocoo(); same = lab[a.row] == lab[a.col]
        g = coo_matrix((np.ones(same.sum()), (a.row[same], a.col[same])), shape=adj.shape)
        n, comp = connected_components(g, directed=False)
        carea = np.bincount(comp, area, n)
        small = np.flatnonzero(carea < min_area_frac * total)
        if not len(small): break
        changed = False
        for c in small:
            f = np.flatnonzero(comp == c)
            nb = np.unique(adj[f].indices); nb = nb[comp[nb] != c]
            if len(nb):
                lab[f] = np.bincount(lab[nb], area[nb]).argmax(); changed = True
        if not changed: break
    return lab
