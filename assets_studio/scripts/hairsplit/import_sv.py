"""raw/sv_<head>_s<seed>.glb (SegviGen, Z-up unit box) -> out/segvigen_s<seed>.npy on mesh.obj."""
import subprocess, sys
import hs
ORIG = [(290, 25, hs.HAIR), (150, 270, hs.BEARD), (90, 150, hs.BROW), (25, 90, hs.LIPS)]
if hs.BENCH == "cloth": ORIG = [(290, 25, hs.HAIR), (170, 290, hs.CLOTH)]


def classes(rgb):
    lab = hs.hue_classes(rgb, ORIG)
    if hs.BENCH == "cloth": lab[lab == hs.HAT] = hs.SHOES  # the cloth sheets' dark grey
    return lab


for head in sys.argv[1:]:
    d = hs.ROOT / head; m = hs.mesh(head)
    for raw in sorted((d / "raw").glob("sv_*_s*.glb")):
        seed = raw.stem.rsplit("_s", 1)[1]; x = d / f"raw/x_s{seed}.glb"
        if not x.exists(): subprocess.run([sys.executable, __file__.replace("import_sv", "svxfer"), d / "mesh.obj", raw, x], check=True, stdout=subprocess.DEVNULL)
        hs.save(head, f"segvigen_s{seed}", classes(hs.face_colors_from(m, x))); print(head, seed)
