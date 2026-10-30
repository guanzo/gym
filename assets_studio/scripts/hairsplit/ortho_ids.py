# blender -b -P ortho_ids.py -- mesh.obj out_dir: face-id maps from orthographic front/right/back/left views of the whole mesh.
import bpy, sys, math, os, mathutils, bmesh
mesh_path, out = sys.argv[sys.argv.index("--") + 1:]
os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=mesh_path, forward_axis="NEGATIVE_Z", up_axis="Y")
ob = bpy.context.selected_objects[0]; me = ob.data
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
lo = mathutils.Vector([min(p[k] for p in pts) for k in range(3)]); hi = mathutils.Vector([max(p[k] for p in pts) for k in range(3)])
ctr = (lo + hi) / 2; ext = max(hi - lo)
sc = bpy.context.scene; sc.render.resolution_x = sc.render.resolution_y = 1024
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = "ORTHO"; cam.data.ortho_scale = ext * 1.1
sc.render.engine = "BLENDER_WORKBENCH"; sc.view_settings.view_transform = "Raw"; sc.render.dither_intensity = 0
sh = sc.display.shading; sh.light, sh.color_type, sc.display.render_aa = "FLAT", "VERTEX", "OFF"
for az in (0, 90, 180, 270):
    a = math.radians(az)
    cam.location = ctr + mathutils.Vector((math.sin(a), -math.cos(a), 0)) * ext * 3
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{out}/oid{az:03d}.png"; bpy.ops.render.render(write_still=True)
