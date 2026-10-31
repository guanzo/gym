"""mesh.obj + combo labels -> the .npz place_garment.py --split reads, in Blender's Z-up frame."""
import sys, numpy as np, hs
h, out = sys.argv[1:3]
m = hs.mesh(h); lab = hs.load(h, "combo")
v = np.c_[m.vertices[:, 0], -m.vertices[:, 2], m.vertices[:, 1]]
np.savez(out, vertices=v, faces=m.faces, cut=np.isin(lab, [hs.SKIN, hs.HAIR]), shoes=lab == hs.SHOES)
print(len(m.faces), np.bincount(lab), v.min(0), v.max(0))
