import sys, hs
head, out = sys.argv[1], sys.argv[2]
for name in sys.argv[3:]:
    hs.export(hs.mesh(head), hs.load(head, name), f"{out}/{head}__{name}.glb")
