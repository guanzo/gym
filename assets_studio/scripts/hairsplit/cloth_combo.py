"""SegviGen seeds + the mesh's own paint: the seeds' class shares replace the projection as the graph cut's prior.
Free once the seeds exist; out/combo.npy. Usage: BENCH=cloth py_cut.sh cloth_combo.py outfit..."""
import sys
import numpy as np
import hs
from cloth_key import clean
from cloth_refine import USED, cut, face_rgb, lab, unaries

for h in sys.argv[1:]:
    m = hs.mesh(h); c = lab(face_rgb(h, m))
    sv = np.array([hs.load(h, f.stem) for f in sorted((hs.ROOT / h / "out").glob("segvigen_s*.npy"))])
    fr = np.array([(sv == k).mean(0) for k in USED]).T
    out = np.array(USED, np.int8)[cut(m, unaries(h, m, c, fr), c)]
    # shoes get read as skin, cloth or even hair depending on their colour; the sheets know where the ankle is, and
    # almost nothing else reaches below it
    y = m.triangles_center[:, 1]
    out[y < np.percentile(y[hs.load(h, "proj") == hs.SHOES], 90)] = hs.SHOES
    out = clean(m, out)  # painted eyes land as cloth specks
    hs.save(h, "combo", out); print(h, "done", flush=True)
