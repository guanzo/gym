"""SAM 3 masks from many views -> one label per face: the class covering the largest share of the face's visible
pixels, above a per-class threshold (hair 0.35, small parts 0.5). Usage: sam3_vote.py head [views_dir]"""
import glob, sys
import numpy as np
from PIL import Image
import hs

ORDER = [("hair", hs.HAIR, .35), ("beard", hs.BEARD, .5), ("lips", hs.LIPS, .5), ("mustache", hs.MOUS, .5), ("eyebrow", hs.BROW, .5), ("hat_all", hs.HAT, .35)]


def fractions(d, n):
    lut = hs.id_to_face(HEAD, d)
    ids = [hs.read_ids(f, lut) for f in sorted(glob.glob(f"{d}/id*.png"))]
    masks = np.load(f"{d}/sam3.npz")
    vis = np.zeros(n)
    for i in ids: vis += np.bincount(i[i >= 0], minlength=n)[:n]
    fr = []
    for p, _, _ in ORDER:
        hit = np.zeros(n)
        if p not in masks: fr.append(np.zeros(n)); continue
        for i, mk in zip(ids, masks[p]): hit += np.bincount(i[mk & (i >= 0)], minlength=n)[:n]
        fr.append(np.where(vis > 0, hit / np.maximum(vis, 1), 0))
    return np.array(fr), vis


def vote(fr):
    ok = fr > np.array([t for *_, t in ORDER])[:, None]
    best = np.where(ok, fr, -1).argmax(0)
    return np.where(ok.any(0), np.array([k for _, k, _ in ORDER])[best], hs.SKIN).astype(np.int8)


if __name__ == "__main__":
    head = HEAD = sys.argv[1]; d = sys.argv[2] if len(sys.argv) > 2 else hs.ROOT / head / "sam3"
    fr, vis = fractions(d, len(hs.mesh(head).faces))
    np.savez_compressed(hs.ROOT / head / "sam3_fr.npz", fr=fr, vis=vis)
    hs.save(head, "sam3", vote(fr))
