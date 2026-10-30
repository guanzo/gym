# blender -b -P mv_render.py -- mesh.obj out_dir: clay renders plus exact face-id maps from a ring of views around the head.
import bpy, sys, math, os, mathutils, bmesh
mesh_path, out = sys.argv[sys.argv.index("--") + 1:]
os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=mesh_path, forward_axis="NEGATIVE_Z", up_axis="Y")
ob = bpy.context.selected_objects[0]
me = ob.data
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.split_edges(bm, edges=bm.edges); bm.to_mesh(me); bm.free()
# the OBJ importer can drop degenerate faces, shifting polygon indices; save centres so callers can map ids back
import numpy as np
np.save(os.path.join(out, "centers.npy"), np.array([(c.x, c.z, -c.y) for c in (ob.matrix_world @ p.center for p in me.polygons)]))
attr = me.color_attributes.new("fid", "FLOAT_COLOR", "CORNER")
for p in me.polygons:
    i = p.index + 1
    c = ((i & 255) / 255, ((i >> 8) & 255) / 255, ((i >> 16) & 255) / 255, 1)
    for li in p.loop_indices: attr.data[li].color = c
pts = [ob.matrix_world @ v.co for v in me.vertices]
zmax = max(p.z for p in pts); zmin = min(p.z for p in pts); h = zmax - zmin
head = [p for p in pts if p.z > zmax - 0.38 * h]
ctr = sum(head, mathutils.Vector()) / len(head); rad = max((p - ctr).length for p in head)
sc = bpy.context.scene; sc.render.resolution_x = sc.render.resolution_y = 1008
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 50; d = rad / math.tan(cam.data.angle / 2) * 1.05
sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.light = "STUDIO"; sc.view_settings.view_transform = "Raw"; sc.render.dither_intensity = 0
views = [(a, 10) for a in range(0, 360, 45)] + [(a, 40) for a in (0, 90, 180, 270)] + [(a, -20) for a in (0, 60, 300)]
for k, (az, el) in enumerate(views):
    a, e = math.radians(az), math.radians(el)
    cam.location = ctr + mathutils.Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * d
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    sh = sc.display.shading
    sh.light, sh.color_type, sc.display.render_aa = "STUDIO", "SINGLE", "8"; sh.single_color = (0.7, 0.7, 0.7)
    sc.view_settings.view_transform = "Standard"; sc.render.filepath = f"{out}/v{k:02d}.png"; bpy.ops.render.render(write_still=True); sc.view_settings.view_transform = "Raw"
    sh.light, sh.color_type, sc.display.render_aa = "FLAT", "VERTEX", "OFF"
    sc.render.filepath = f"{out}/id{k:02d}.png"; bpy.ops.render.render(write_still=True)
print("views", len(views))
