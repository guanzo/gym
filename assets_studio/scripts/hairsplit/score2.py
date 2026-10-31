"""Hair and facial-hair overlap (area-weighted IoU) per method per head; beard and moustache count as one part."""
import numpy as np
from hs import ROOT, BENCH, HAIR, BEARD, MOUS, HAT, CLOTH, SHOES, heads, mesh, load
PARTS = {"cloth": [CLOTH]} if BENCH == "cloth" else {"hair": [HAIR], "facial": [BEARD, MOUS], "hat": [HAT]}
def iou(key, lab, area, ks):
    a, b = np.isin(key, ks), np.isin(lab, ks); u = area[a | b].sum()
    return area[a & b].sum() / u if u else None
H = [h for h in heads() if (ROOT / h / "key.npy").exists()]
rows = {}
for h in H:
    m = mesh(h); area = m.area_faces.copy(); key = load(h, "key")
    if BENCH == "cloth": area[key == SHOES] = 0  # shoes are neither skin nor garment here
    for f in sorted((ROOT / h / "out").glob("*.npy")):
        if "_v" in f.stem: continue
        lab = np.load(f)
        rows.setdefault(f.stem, {})[h] = min(v for p, ks in PARTS.items() if np.isin(key, ks).any() for v in [iou(key, lab, area, ks)])
print("method".ljust(20), " ".join(h[:12].rjust(12) for h in H), "  worst")
for n, r in sorted(rows.items(), key=lambda kv: -min(kv[1].values())):
    print(n.ljust(20), " ".join((f"{r[h]:.2f}" if h in r else "-").rjust(12) for h in H), f"  {min(r.values()):.2f}")
