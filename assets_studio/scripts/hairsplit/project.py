"""Label sheet -> per-face labels by projecting its four panels onto the mesh along orthographic views.

Each panel is fitted to the mesh's silhouette from the matching view (height and bbox centre), the sheet's flat
colours are read per pixel, and each face takes the class most of its visible pixels show. Writes out/proj.npy,
proj_fr.npz (per-class pixel shares) and testset/<head>/proj_fit.png (panel outline over silhouette).
Usage: project.py head..."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import hs

T = hs.TESTSET
NC = len(hs.CLASSES)


def split(fg):
    def cut(occ):
        runs, s = [], None
        for i, o in enumerate(list(occ) + [True]):
            if not o and s is None: s = i
            elif o and s is not None: runs.append((s, i)); s = None
        inner = [g for g in runs if g[0] > 0 and g[1] < len(occ)]
        a, b = max(inner, key=lambda g: g[1] - g[0]); return (a + b) // 2
    y = cut(fg.sum(1) > 2)
    out = []
    for y0, y1 in ((0, y), (y, fg.shape[0])):
        x = cut(fg[y0:y1].sum(0) > 2)
        out += [(y0, y1, 0, x), (y0, y1, x, fg.shape[1])]
    return out  # TL, TR, BL, BR


def classes(rgb):
    r, g, b = [rgb[..., k].astype(float) / 255 for k in range(3)]
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    lab = np.full(r.shape, hs.SKIN, np.int8)
    col = sat > 0.35
    lab[~col & (mx < 0.25)] = hs.HAT
    lab[col & ((h >= 290) | (h < 25))] = hs.HAIR
    lab[col & (h >= 25) & (h < 75)] = hs.LIPS
    lab[col & (h >= 75) & (h < 170)] = hs.BROW
    lab[col & (h >= 170) & (h < 290)] = hs.BEARD
    if hs.BENCH == "cloth":  # cloth sheets: blue is cloth, dark grey shoes, red hair
        lab = np.select([lab == hs.BEARD, lab == hs.HAT, lab == hs.HAIR], [hs.CLOTH, hs.SHOES, hs.HAIR], hs.SKIN).astype(np.int8)
    return lab


def bbox(m):
    ys, xs = np.nonzero(m); return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def fit(panel_fg, sil, k=1.0, dx=0):
    """Pixel map: for each silhouette pixel, the panel pixel it reads (or -1). k rescales around the top centre."""
    px0, py0, px1, py1 = bbox(panel_fg); sx0, sy0, sx1, sy1 = bbox(sil)
    s = (py1 - py0) / (sy1 - sy0) * k
    ys, xs = np.nonzero(sil)
    u = ((xs - (sx0 + sx1) / 2 - dx) * s + (px0 + px1) / 2).round().astype(int)
    v = ((ys - sy0) * s + py0).round().astype(int)
    ok = (u >= 0) & (u < panel_fg.shape[1]) & (v >= 0) & (v < panel_fg.shape[0])
    return ys[ok], xs[ok], v[ok], u[ok]


def iou(panel_fg, sil, k=1.0, dx=0):
    ys, xs, v, u = fit(panel_fg, sil, k, dx)
    px0, py0, px1, py1 = bbox(panel_fg); sx0, sy0, sx1, sy1 = bbox(sil)
    s = (py1 - py0) / (sy1 - sy0) * k
    hit = panel_fg[v, u].sum()
    return hit / (sil.sum() + panel_fg.sum() / s ** 2 - hit)


for head in sys.argv[1:]:
    d = hs.ROOT / head; n = len(hs.mesh(head).faces)

    sheet = np.array(Image.open(T / head / "labels.png").convert("RGB"))
    fg = sheet.min(2) < 235
    panels = [(sheet[y0:y1, x0:x1], fg[y0:y1, x0:x1]) for y0, y1, x0, x1 in split(fg)]
    lut = hs.id_to_face(head, d / "proj")
    ids = {az: hs.read_ids(d / f"proj/oid{az:03d}.png", lut) for az in (0, 90, 180, 270)}
    sil = {az: i >= 0 for az, i in ids.items()}
    side = iou(panels[1][1], sil[90]) + iou(panels[3][1], sil[270]) >= iou(panels[1][1], sil[270]) + iou(panels[3][1], sil[90])
    views = {0: panels[0], 180: panels[2], **({90: panels[1], 270: panels[3]} if side else {90: panels[3], 270: panels[1]})}
    m = hs.mesh(head)
    votes = np.zeros((NC, n)); fits = []
    for az, (rgb, pfg) in views.items():
        # only for poor fits: a panel can crop the bust at another height than the render; height alone then misjudges its scale
        k, dx = (1.0, 0) if iou(pfg, sil[az]) >= 0.85 else max(((k, dx) for k in np.linspace(0.7, 1.0, 16) for dx in range(-160, 161, 10)), key=lambda p: iou(pfg, sil[az], *p))
        ys, xs, v, u = fit(pfg, sil[az], k, dx)
        lab = np.where(pfg[v, u], classes(rgb[v, u][None])[0], -1)
        f = ids[az][ys, xs]; keep = lab >= 0
        # grazing faces read the sheet unreliably; weight each pixel by how squarely its face points at the view
        r = np.radians(az); facing = np.clip(m.face_normals @ np.array([np.sin(r), 0, np.cos(r)]), 0, 1) ** 2
        np.add.at(votes, (lab[keep], f[keep]), facing[f[keep]])
        im = np.full(sil[az].shape + (3,), 255, np.uint8); im[sil[az]] = (200, 200, 200)
        im[ys[keep], xs[keep]] = hs.SHOW[lab[keep]]; im[ys[~keep], xs[~keep]] = (0, 0, 0)
        fits.append(Image.fromarray(im).resize((384, 384)))
        print(head, az, f"iou {iou(pfg, sil[az], k, dx):.3f} k {k:.2f} dx {dx}")
    tot = votes.sum(0); fr = votes / np.maximum(tot, 1)
    np.savez_compressed(d / "proj_fr.npz", fr=fr, vis=tot)
    hs.save(head, "proj", np.where(tot > 0, fr.argmax(0), hs.SKIN).astype(np.int8))
    g = Image.new("RGB", (384 * 4, 384), "white")
    for k, im in enumerate(fits): g.paste(im, (384 * k, 0))
    g.save(T / head / "proj_fit.png")
