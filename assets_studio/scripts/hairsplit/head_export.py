import sys, numpy as np, hs
out = sys.argv[1]
for h in sys.argv[2:]:
    m = hs.mesh(h); lab = hs.load(h, "combo")
    v = np.c_[m.vertices[:, 0], -m.vertices[:, 2], m.vertices[:, 1]]
    np.savez(f"{out}/{h}.npz", vertices=v, faces=m.faces, hair=lab == hs.HAIR, facial=np.isin(lab, [hs.BEARD, hs.MOUS]))
    print(h, (lab == hs.HAIR).sum(), np.isin(lab, [hs.BEARD, hs.MOUS]).sum())
