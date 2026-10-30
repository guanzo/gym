"""Shape GLB -> the bench's shared 50k-face mesh.obj."""
import sys, trimesh
from hs import ROOT
for head in sys.argv[1:]:
    d = ROOT / head
    if (d / "mesh.obj").exists(): continue
    m = trimesh.load(d / "1_shape.glb", force="mesh")
    m = m.simplify_quadric_decimation(face_count=50000)
    m.export(d / "mesh.obj"); print(head, len(m.faces), m.bounds.round(2).tolist())
