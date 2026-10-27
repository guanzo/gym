# blender -b -P clay.py -- out_dir name=path ...
import bpy, sys, math, os
from mathutils import Vector
args = sys.argv[sys.argv.index("--") + 1:]
out = args[0]; os.makedirs(out, exist_ok=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "SINGLE"
sc.display.shading.single_color = (0.7, 0.7, 0.7); sc.display.shading.show_cavity = True
sc.render.resolution_x = sc.render.resolution_y = 640
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0.15, 0.15, 0.17)
# Six axis views plus a three-quarter: generators disagree on orientation, so judge from all sides.
views = {"q": (35, 25), "px": (90, 0), "nx": (-90, 0), "py": (180, 0), "ny": (0, 0), "pz": (0, 89), "nz": (0, -89)}
for spec in args[1:]:
    name, path = spec.split("=", 1)
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in sc.objects if o.type == "MESH"]
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
    ctr = (lo + hi) / 2; r = (hi - lo).length / 2
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"; cam.data.ortho_scale = r * 2.1
    for v, (az, el) in views.items():
        a, e = math.radians(az), math.radians(el)
        d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        cam.location = ctr + d * r * 4
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{out}/{name}_{v}.png"
        bpy.ops.render.render(write_still=True)
