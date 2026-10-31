# blender -b -P piece.py -- <dir> <head>
import bpy, bmesh, sys, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index("--")+1:]; T, h = a
bpy.ops.wm.read_factory_settings(use_empty=True)
d = np.load(f"{T}/{h}.npz"); V = d["vertices"]; F = d["faces"]
s = bpy.context.scene

def piece(name, mask, budget):
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F[mask].tolist()); me.update()
    o = bpy.data.objects.new(name, me); s.collection.objects.link(o)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.faces.ensure_lookup_table()
    left, isl = set(bm.faces), []
    while left:
        st, c = [left.pop()], []
        while st:
            f = st.pop(); c.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g in left: left.discard(g); st.append(g)
        isl.append(c)
    big = max(map(len, isl))
    drop = [f for c in isl if len(c) < 0.02 * big for f in c]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    # same rim clean-up as the garment cut
    for _ in range(3):
        t = [f for f in bm.faces if sum(e.is_boundary for e in f.edges) >= 2]
        if not t: break
        bmesh.ops.delete(bm, geom=t, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    surf = BVHTree.FromBMesh(bm); ring = {}
    for e in bm.edges:
        if e.is_boundary:
            p, q = e.verts; ring.setdefault(p, []).append(q); ring.setdefault(q, []).append(p)
    for k in range(20):
        w = 0.5 if k % 2 == 0 else -0.53
        st = {v: sum((n.co for n in ns), Vector())/len(ns) - v.co for v, ns in ring.items() if len(ns) == 2}
        for v, dv in st.items(): v.co = surf.find_nearest(v.co + w*dv)[0]
    bm.to_mesh(me); nis = len(isl) - len({id(c) for c in isl if len(c) < 0.02*big}); bm.free(); me.update()
    full = len(me.polygons)
    if full > budget:
        m = o.modifiers.new("d", "DECIMATE"); m.ratio = budget/full
        bpy.context.view_layer.objects.active = o; o.select_set(True)
        bpy.ops.object.modifier_apply(modifier="d"); o.select_set(False)
    print("piece", h, name, "full", full, "final", len(o.data.polygons), "islands", nis, "dropped", len(drop))
    return o

hair = piece("hair", d["hair"], 1400) if d["hair"].any() else None
fac = piece("facial", d["facial"], 700) if d["facial"].any() else None
rest = ~(d["hair"] | d["facial"])
me = bpy.data.meshes.new("rest"); me.from_pydata(V.tolist(), [], F[rest].tolist()); me.update()
ro = bpy.data.objects.new("rest", me); s.collection.objects.link(ro)
parts = [o for o in (hair, fac) if o]
for o in parts: o.select_set(True)
bpy.ops.export_scene.gltf(filepath=f"{T}/{h}_piece.glb", export_format="GLB", use_selection=True)
for o in parts: o.select_set(False)
if hair: hair.color = (.75,.2,.15,1)
if fac: fac.color = (.2,.35,.85,1)
ro.color = (.62,.6,.57,1)
s.render.engine = "BLENDER_WORKBENCH"; g = s.display.shading; g.light = "STUDIO"; g.color_type = "OBJECT"; g.show_backface_culling = False
s.render.resolution_x, s.render.resolution_y = 500, 560; s.world = bpy.data.worlds.new("w"); s.world.color = (.15,.15,.17)
pts = V; c = Vector((pts.min(0)+pts.max(0)).tolist())/2; ext = float(np.ptp(pts, 0).max())
cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = ext*1.15
co = bpy.data.objects.new("c", cam); s.collection.objects.link(co); s.camera = co
for tag, show in (("on", True), ("off", False)):
    ro.hide_render = not show
    for n, deg in (("f",0),("q",40),("s",90),("b",180)):
        r = math.radians(deg); dr = Vector((math.sin(r), -math.cos(r), 0))
        co.location = c + dr*3; co.rotation_euler = (-dr).to_track_quat('-Z','Y').to_euler()
        s.render.filepath = f"{T}/r/{h}_{tag}_{n}.png"; bpy.ops.render.render(write_still=True)
