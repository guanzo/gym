"""Free combination: SegviGen seed vote + label-sheet projection where SegviGen was blind + feature fix + tidy.

SegviGen only sees the front panel, so faces hidden from the front take the projection when it is confident. Brow and
lip blobs keep SegviGen's shape but take their class from the projection (its colours drift: brows come out yellow,
eyes green). Usage: combo.py head... -> out/combo.npy"""
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import hs, ops

FEAT = [hs.BROW, hs.LIPS]
import os
SMOOTH_R = float(os.environ.get("SMOOTH_R", "0.04"))
BACK_R = float(os.environ.get("BACK_R", "0.1"))


def components(adj, mask):
    a = adj.tocoo(); k = mask[a.row] & mask[a.col]
    g = coo_matrix((np.ones(k.sum()), (a.row[k], a.col[k])), shape=adj.shape)
    _, comp = connected_components(g, directed=False)
    return np.where(mask, comp, -1)


def absorb(lab, adj, area, keep, min_area, protect=None):
    """Patches of one label smaller than min_area take their border's most common label; keep(cls) skips classes,
    protect skips patches mostly made of protected faces."""
    lab = lab.copy()
    for _ in range(4):
        a = adj.tocoo(); same = lab[a.row] == lab[a.col]
        g = coo_matrix((np.ones(same.sum()), (a.row[same], a.col[same])), shape=adj.shape)
        n, comp = connected_components(g, directed=False)
        carea = np.bincount(comp, area, n); changed = False
        for c in np.flatnonzero(carea < min_area):
            f = np.flatnonzero(comp == c)
            if keep(lab[f[0]]) or (protect is not None and protect[f].mean() > 0.5): continue
            nb = np.unique(adj[f].indices); nb = nb[comp[nb] != c]
            if len(nb): lab[f] = np.bincount(lab[nb], area[nb], len(hs.CLASSES)).argmax(); changed = True
        if not changed: break
    return lab


def smooth_hairline(m, lab, area, r, only=None):
    """Area-weighted hair share within radius r decides hair vs skin, so the hairline follows no triangle zigzag."""
    from scipy.spatial import cKDTree
    c = m.triangles_center; hs_ = np.isin(lab, [hs.SKIN, hs.HAIR])
    idx = np.flatnonzero(hs_); t = cKDTree(c[idx])
    hair = (lab[idx] == hs.HAIR) * area[idx]; out = lab.copy()
    todo = idx if only is None else np.flatnonzero(hs_ & only)
    for i, nb in zip(todo, t.query_ball_point(c[todo], r)):
        out[i] = hs.HAIR if hair[nb].sum() > 0.5 * area[idx][nb].sum() else hs.SKIN
    return out


def combo(head, seeds):
    m = hs.mesh(head); n = len(m.faces); adj = ops.adjacency(m); area = m.area_faces
    sv = np.array([hs.load(head, s) for s in seeds])
    votes = np.array([(sv == k).sum(0) for k in range(len(hs.CLASSES))])
    lab = votes.argmax(0).astype(np.int8)
    p = np.load(hs.ROOT / head / "proj_fr.npz"); fr, vis = p["fr"], p["vis"]
    proj = np.where(vis > 0, fr.argmax(0), hs.SKIN); conf = fr.max(0)
    z = m.triangles_center[:, 1]; top = z.max(); head_area = area[z > top - 0.38 * (top - z.min())].sum()
    # skin seen through gaps between strands in the side panels reads as hair; drop the projection's specks first
    proj = absorb(proj, adj, area, lambda k: k in FEAT, 0.01 * head_area)
    front = m.face_normals[:, 2] > 0.2
    # the side panels leave gaps at a beard's back edge; hair all three seeds agree on stands
    need = int(os.environ.get("HAIR_VOTES", str(len(seeds))))
    sure_hair = (votes.max(0) >= need) & np.isin(lab, [hs.HAIR, hs.BEARD, hs.MOUS, hs.HAT])
    # and skin they all agree on, so a misfit side panel can't paint a hat brim or collar as hair
    if os.environ.get("SURE_ALL", "1") == "1": sure_hair |= (votes.max(0) == len(seeds)) & (lab == hs.SKIN)
    # side panels paint hair hanging behind a brim onto it, and one seed sometimes relabels a whole hat; a majority holds
    if os.environ.get("HAT_MAJ", "1") == "1": sure_hair |= (lab == hs.HAT) & (votes[hs.HAT] * 2 > len(seeds))
    # behind the ears and at the nape one seed often finds hair the others and the side panels miss
    if os.environ.get("ANY_HAIR", "1") == "1":
        side = m.face_normals[:, 2] < float(os.environ.get("ANY_NZ", "0.2"))
        anyh = side & (votes[hs.HAIR] > 0) & (lab == hs.SKIN)
        # the back of an ear faces the scalp a few cm away; scalp hair faces open air
        i = np.flatnonzero(anyh); o = m.triangles_center[i] + m.face_normals[i] * 1e-4
        hit_i, hit_r = m.ray.intersects_id(o, m.face_normals[i], multiple_hits=False)[:2]
        near = np.zeros(len(i), bool)
        if len(hit_i):
            d = np.linalg.norm(m.triangles_center[hit_i] - o[hit_r], axis=1)
            # under a cap edge the normal hits the hat, which is not an ear
            if os.environ.get("EAR_SKIP_HAT", "1") == "1": d[lab[hit_i] == hs.HAT] = np.inf
            near[hit_r[d < 0.12]] = True
        anyh[i[near]] = False; lab[anyh] = hs.HAIR; sure_hair |= anyh
    # a split seed vote on the neck lets one seed's beard spill down; the side panels see bare skin there
    if os.environ.get("SKIN_SPLIT", "1") == "1":
        spill = (lab == hs.BEARD) & (votes.max(0) < len(seeds)) & (proj == hs.SKIN) & (conf > 0.9) & (vis > 0.3) & ~sure_hair
        lab[spill] = hs.SKIN
    blind = ~front & (vis > 0.3) & (conf > 0.8) & ~sure_hair
    lab[blind] = proj[blind]
    comp = components(adj, np.isin(lab, FEAT))
    for c in np.unique(comp[comp >= 0]):
        f = comp == c
        share = [np.dot(area[f], fr[k][f]) / area[f].sum() for k in FEAT]
        lab[f] = FEAT[int(np.argmax(share))] if max(share) > 0.2 else hs.SKIN
    add = front & (lab == hs.SKIN) & np.isin(proj, FEAT) & (conf > 0.6)
    lab[add] = proj[add]
    # brows sit above the lips; brow specks at the neck crease come from the top of the side panels
    y = m.triangles_center[:, 1]
    if (lab == hs.LIPS).any():
        lab[(lab == hs.BROW) & (y < np.median(y[lab == hs.LIPS]))] = hs.SKIN
    # a short-hair strip under a cap edge is a small island; all seeds agreeing keeps it
    uni = (votes[hs.HAIR] == len(seeds)) if os.environ.get("KEEP_UNI", "1") == "1" else None
    lab = absorb(lab, adj, area, lambda k: k in FEAT, 0.01 * head_area, uni)
    lab = smooth_hairline(m, lab, area, SMOOTH_R)
    # the label sheet draws wispy baby hairs at the nape; the back takes a wider pass
    lab = smooth_hairline(m, lab, area, BACK_R, m.face_normals[:, 2] < -0.2)
    lab = absorb(lab, adj, area, lambda k: k in FEAT, 0.01 * head_area, uni)
    lab = absorb(lab, adj, area, lambda k: k not in FEAT, 0.0005 * head_area)
    return lab


if __name__ == "__main__":
 for head in sys.argv[1:]:
    seeds = sorted(p.stem for p in (hs.ROOT / head / "out").glob("segvigen_s*.npy"))
    lab = combo(head, seeds); hs.save(head, "combo", lab)
    print(head, seeds, " ".join(f"{hs.CLASSES[k]}={(lab == k).mean()*100:.1f}%" for k in range(len(hs.CLASSES)) if (lab == k).any()))
