# blender -b -P render_closeup.py -- out_dir name=path.glb [flat:name=parts.glb] [vc:name=coloured.glb] ...
# Close-ups of a head's hair: front three-quarter, side, back three-quarter, upper half only.
# flat: takes a segmented mesh (one colour per part) and paints the highest part hair-brown, the rest skin,
# as a stand-in for Mule's flat hair shader.
import bpy, sys, math, os
from collections import defaultdict
from mathutils import Vector
args = sys.argv[sys.argv.index("--") + 1:]
out = args[0]; os.makedirs(out, exist_ok=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"; sc.display.shading.show_cavity = True
sc.render.resolution_x = sc.render.resolution_y = 900
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0.12, 0.12, 0.14)
HAIR, SKIN = (0.16, 0.10, 0.06, 1), (0.78, 0.58, 0.46, 1)
views = {"front34": (35, 10), "side": (90, 5), "back34": (150, 15)}
# CLOSEUP_VIEWS="name:az,el ..." overrides, e.g. to review labels from every side.
if os.environ.get("CLOSEUP_VIEWS"):
    views = {n: tuple(map(float, ae.split(","))) for n, ae in (v.split(":") for v in os.environ["CLOSEUP_VIEWS"].split())}

def flatten(meshes):
    for o in meshes:
        attr = o.data.color_attributes.active_color
        z = defaultdict(list)
        for i, d in enumerate(attr.data):
            v = o.data.loops[i].vertex_index if attr.domain == "CORNER" else i
            z[tuple(round(c, 3) for c in d.color)].append(o.data.vertices[v].co.z)
        top = max(z, key=lambda k: sum(z[k]) / len(z[k]))
        for d in attr.data:
            d.color = HAIR if tuple(round(c, 3) for c in d.color) == top else SKIN

for spec in args[1:]:
    flat = spec.startswith("flat:"); vc = spec.startswith("vc:")
    spec = spec.removeprefix("flat:").removeprefix("vc:")
    name, path = spec.split("=", 1)
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in sc.objects if o.type == "MESH"]
    if flat:
        bpy.context.view_layer.update(); flatten(meshes)
    sc.display.shading.color_type = "VERTEX" if flat or vc else "TEXTURE"
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
    size = (hi - lo).length / 2
    ctr = (lo + hi) / 2; ctr.z = lo.z + (hi.z - lo.z) * float(os.environ.get("CLOSEUP_AIM", 0.68))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.lens = 85
    for v, (az, el) in views.items():
        a, e = math.radians(az), math.radians(el)
        d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        cam.location = ctr + d * size * float(os.environ.get("CLOSEUP_DIST", 3.2))
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{out}/{name}_{v}.png"
        bpy.ops.render.render(write_still=True)
