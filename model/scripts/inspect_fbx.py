"""Stage 2.0 — inspect only. Imports the FBX copy into an empty scene, writes
report.md / report.json and preview renders. Never saves a .blend or modifies source.

Usage:
  blender.exe -b --factory-startup --python inspect_fbx.py -- <fbx> <out_dir> <source_root> [--front=+X|-X|+Y|-Y]
"""
import bpy, bmesh, sys, os, json, math, random, colorsys, time, glob, re
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
FBX, OUT, SRC_ROOT = argv[0], argv[1], argv[2]
FRONT_OVERRIDE = next((a.split("=", 1)[1] for a in argv if a.startswith("--front=")), None)
os.makedirs(OUT, exist_ok=True)
report = {"source_fbx": FBX, "blender_version": bpy.app.version_string}
md = []

# ---------------------------------------------------------------- licence
lic_files = [p for p in glob.glob(os.path.join(SRC_ROOT, "**", "*"), recursive=True)
             if os.path.isfile(p) and any(k in os.path.basename(p).lower() for k in ("licen", "readme", "credit", "attribution"))]
if lic_files:
    report["licence"] = {p: open(p, encoding="utf-8", errors="replace").read() for p in lic_files}
else:
    report["licence"] = "NOT FOUND"
report["source_files"] = sorted(os.path.relpath(p, SRC_ROOT) for p in glob.glob(os.path.join(SRC_ROOT, "**", "*"), recursive=True) if os.path.isfile(p))

# ---------------------------------------------------------------- import
bpy.ops.wm.read_factory_settings(use_empty=True)
t0 = time.time()
def op_defaults(op):
    rna = op.get_rna_type()
    return {p.identifier: (list(p.default_array) if getattr(p, "is_array", False) else getattr(p, "default", None))
            for p in rna.properties if p.identifier not in ("rna_type", "filepath", "directory", "files", "filter_glob")
            and not p.identifier.startswith("filter_")}
if hasattr(bpy.ops.wm, "fbx_import"):
    op = bpy.ops.wm.fbx_import; importer = "bpy.ops.wm.fbx_import (Blender 5.x built-in C++ FBX importer), all defaults"
else:
    op = bpy.ops.import_scene.fbx; importer = "bpy.ops.import_scene.fbx (Python add-on importer), all defaults"
import_settings = {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in op_defaults(op).items()}
res = op(filepath=FBX)
report["import"] = {"operator": importer, "result": list(res), "settings": import_settings,
                    "seconds": round(time.time() - t0, 1)}

scene = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
report["units"] = {"system": scene.unit_settings.system, "scale_length": scene.unit_settings.scale_length,
                   "length_unit": scene.unit_settings.length_unit}

objs = list(scene.objects)
meshes = [o for o in objs if o.type == "MESH"]

# ---------------------------------------------------------------- per-mesh geometry
def world_verts(o):
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]

info = {}
all_min, all_max = np.full(3, np.inf), np.full(3, -np.inf)
for o in meshes:
    me = o.data
    wv = world_verts(o) if len(me.vertices) else np.zeros((0, 3))
    tris = sum(len(p.vertices) - 2 for p in me.polygons)
    ngons = sum(1 for p in me.polygons if len(p.vertices) > 4)
    # signed volume in local space (negative on a closed mesh => normals likely inverted)
    me.calc_loop_triangles()
    lt = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", lt)
    lco = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", lco); lco = lco.reshape(-1, 3)
    vol = 0.0
    if len(lt):
        t = lt.reshape(-1, 3)
        vol = float(np.einsum("ij,ij->i", lco[t[:, 0]], np.cross(lco[t[:, 1]], lco[t[:, 2]])).sum() / 6.0)
    det = o.matrix_world.to_3x3().determinant()
    if len(wv):
        mn, mx = wv.min(0), wv.max(0)
        all_min, all_max = np.minimum(all_min, mn), np.maximum(all_max, mx)
    else:
        mn = mx = np.zeros(3)
    info[o.name] = dict(verts=len(me.vertices), tris=tris, ngons=ngons, signed_volume_local=vol,
                        world_det=det, bmin=mn.tolist(), bmax=mx.tolist(),
                        size=(mx - mn).tolist(), center=((mn + mx) / 2).tolist(),
                        materials=[s.material.name if s.material else None for s in o.material_slots],
                        mesh_data=me.name, users_of_mesh=me.users)

size = all_max - all_min
center = (all_max + all_min) / 2
horiz = [0, 1]
len_ax = max(horiz, key=lambda i: size[i])
wid_ax = 1 - len_ax
up_ax = 2
AX = "XYZ"
L, W, H = size[len_ax], size[wid_ax], size[up_ax]

# ---------------------------------------------------------------- front direction heuristics
def mat_names(o): return " ".join((m or "") for m in info[o.name]["materials"]).lower()
def axis_pos(o): return info[o.name]["center"][len_ax] - center[len_ax]
votes, evidence = 0.0, []
for o in meshes:
    nm = (o.name + " " + mat_names(o)).lower()
    sz = info[o.name]["size"]
    rel = axis_pos(o) / (L / 2)
    if abs(rel) < 0.55:
        continue
    if any(k in nm for k in ("head", "front", "depan", "grill", "headl")):
        votes += np.sign(rel); evidence.append(f"'{o.name}' (front-ish name) at rel {rel:+.2f}")
    if any(k in nm for k in ("tail", "rear", "belakang", "brake_l", "red2", "red3", "plate")):
        votes -= np.sign(rel); evidence.append(f"'{o.name}' (rear-ish name) at rel {rel:+.2f}")
# geometric: windscreen/glass greenhouse leans: front overhang is longer on most cars? not reliable.
# Fallback geometric: the hood is lower than the trunk/roof end -> compare max height in end slices.
def end_height(sign):
    hs = []
    for o in meshes:
        c = info[o.name]["center"][len_ax] - center[len_ax]
        if sign * c > 0.30 * L:
            hs.append(info[o.name]["bmax"][up_ax])
    return max(hs) if hs else 0
hp, hn = end_height(+1), end_height(-1)
evidence.append(f"max height of parts in +{AX[len_ax]} end slice = {hp:.3f}, -{AX[len_ax]} end = {hn:.3f}")
if FRONT_OVERRIDE:
    front_sign = 1 if FRONT_OVERRIDE[0] == "+" else -1
    front_method = f"override {FRONT_OVERRIDE} (confirmed visually from renders)"
elif votes != 0:
    front_sign = int(np.sign(votes)); front_method = "name heuristics"
else:
    front_sign = 1 if hp < hn else -1; front_method = "lower end = bonnet heuristic"
front_vec = Vector((0, 0, 0)); front_vec[len_ax] = front_sign
side_vec = Vector((0, 0, 0)); side_vec[wid_ax] = 1
up_vec = Vector((0, 0, 1))

report["axes"] = {
    "length_axis": AX[len_ax], "width_axis": AX[wid_ax], "up_axis": "Z (Blender, converted from FBX Y-up)",
    "front_faces": ("+" if front_sign > 0 else "-") + AX[len_ax], "front_method": front_method,
    "front_evidence": evidence[:30],
    "bbox_min": all_min.tolist(), "bbox_max": all_max.tolist(),
    "length": L, "width": W, "height": H, "lowest_z": float(all_min[2]),
    "bbox_center": center.tolist(),
}

def norm(o):
    """normalised coords: t along length (+0.5 = front), s lateral, h height 0..1"""
    c = info[o.name]["center"]
    return ((c[len_ax] - center[len_ax]) * front_sign / L,
            (c[wid_ax] - center[wid_ax]) / W,
            (c[2] - all_min[2]) / H)

# ---------------------------------------------------------------- hierarchy
def obj_row(o):
    r = dict(name=o.name, type=o.type, parent=o.parent.name if o.parent else None,
             location=[round(v, 5) for v in o.location],
             rotation_euler_deg=[round(math.degrees(v), 3) for v in o.rotation_euler],
             rotation_mode=o.rotation_mode, scale=[round(v, 5) for v in o.scale],
             animation=bool(o.animation_data and o.animation_data.action))
    if o.name in info:
        i = info[o.name]
        r.update(bbox_size_world=[round(v, 4) for v in i["size"]], bbox_center_world=[round(v, 4) for v in i["center"]],
                 tris=i["tris"], verts=i["verts"], ngons=i["ngons"], materials=i["materials"])
    return r
rows = {o.name: obj_row(o) for o in objs}
report["hierarchy"] = [rows[o.name] for o in objs]
tree_lines = []
def walk(o, d):
    r = rows[o.name]
    extra = f" tris={r['tris']} verts={r['verts']} size={r['bbox_size_world']} mats={r['materials']}" if "tris" in r else ""
    tree_lines.append("  " * d + f"- {o.name} [{o.type}] loc={r['location']} rot={r['rotation_euler_deg']} scale={r['scale']}{extra}")
    for c in sorted(o.children, key=lambda x: x.name):
        walk(c, d + 1)
for o in sorted([o for o in objs if o.parent is None], key=lambda x: x.name):
    walk(o, 0)

report["totals"] = dict(objects=len(objs), meshes=len(meshes),
                        by_type={t: sum(1 for o in objs if o.type == t) for t in sorted({o.type for o in objs})},
                        triangles=sum(i["tris"] for i in info.values()),
                        vertices=sum(i["verts"] for i in info.values()),
                        ngons=sum(i["ngons"] for i in info.values()),
                        unique_mesh_datablocks=len({i["mesh_data"] for i in info.values()}))

# ---------------------------------------------------------------- materials / textures
tex_dir = os.path.join(SRC_ROOT, "textures")
tex_index = {f.lower(): os.path.join(tex_dir, f) for f in os.listdir(tex_dir)} if os.path.isdir(tex_dir) else {}
mats = []
for m in bpy.data.materials:
    entry = dict(name=m.name, users=m.users, base_color=None, textures=[])
    if m.use_nodes and m.node_tree:
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bc = bsdf.inputs.get("Base Color") or bsdf.inputs[0]
            entry["base_color"] = [round(v, 4) for v in bc.default_value]
            a = bsdf.inputs.get("Alpha")
            entry["alpha"] = round(a.default_value, 3) if a else None
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                img = n.image
                ref = img.filepath
                exists = os.path.exists(bpy.path.abspath(ref))
                resolved = None
                if not exists and os.path.basename(ref).lower() in tex_index:
                    resolved = tex_index[os.path.basename(ref).lower()]
                    img.filepath = resolved  # in-memory relink for renders only
                    img.reload()
                linked_to = [l.to_socket.name for o_ in n.outputs for l in o_.links]
                entry["textures"].append(dict(image=img.name, referenced_path=ref, found_as_referenced=exists,
                                              resolved_from_textures_folder=resolved,
                                              resolution=list(img.size), linked_to=linked_to))
    mats.append(entry)
report["materials"] = mats
used_tex = {os.path.basename(t["resolved_from_textures_folder"] or t["referenced_path"]).lower()
            for m in mats for t in m["textures"]}
report["textures_on_disk"] = {}
for f, p in sorted(tex_index.items()):
    img = bpy.data.images.load(p, check_existing=True)
    report["textures_on_disk"][f] = dict(resolution=list(img.size), bytes=os.path.getsize(p), used_by_a_material=f in used_tex)
report["missing_textures"] = [t["referenced_path"] for m in mats for t in m["textures"]
                              if not t["found_as_referenced"] and not t["resolved_from_textures_folder"]]

# ---------------------------------------------------------------- part detection
KW = {
    "wheels": ["wheel", "tyre", "tire", "rim", "ban", "velg", "roda", "hub"],
    "brakes": ["brake", "caliper", "disc", "disk", "rotor", "rem", "cakram"],
    "body_shell": ["body", "bodi", "shell", "paint", "carpaint", "chassis"],
    "glass": ["glass", "window", "kaca", "tembus", "windshield", "windscreen"],
    "bonnet_frunk_lid": ["hood", "bonnet", "kap", "frunk"],
    "boot_trunk_lid": ["trunk", "boot", "bagasi", "tailgate", "deck"],
    "doors": ["door", "pintu"],
    "interior_seats": ["seat", "jok", "kursi", "interior", "dash", "steer", "leather", "belt", "lcd", "console"],
    "underside_floor": ["floor", "under", "bottom", "ground", "lantai", "internal_ground"],
    "lights": ["light", "lamp", "lampu", "head", "tail"],
    "mirrors": ["mirror", "spion"],
}
KW["number_plate"] = ["plate", "platnomor", "nomor", "license"]
def name_tokens(n): return [t for t in re.split(r"[^a-z0-9]+|(?<=[a-z])(?=[0-9])", n.lower()) if t]
def kw_hit(n, kws):
    toks = name_tokens(n); low = n.lower()
    return any(w in toks or (len(w) >= 5 and w in low) for w in kws)
parts, parts_by_material = {}, {}
for k, kws in KW.items():
    parts[k] = sorted({o.name for o in meshes if kw_hit(o.name, kws)})
    parts_by_material[k] = sorted({o.name for o in meshes if any(kw_hit(m or "", kws) for m in info[o.name]["materials"])} - set(parts[k]))
# geometric wheel finder: objects near ground at the 4 corners with roughly round side profile
geo_wheels = []
for o in meshes:
    i = info[o.name]; t, s, h = norm(o)
    sz = i["size"]
    round_side = abs(sz[len_ax] - sz[2]) < 0.06 * max(sz[len_ax], sz[2])
    if i["bmin"][2] - all_min[2] < 0.03 * H and round_side and 0.15 * H < sz[2] < 0.7 * H and abs(t) > 0.15:
        geo_wheels.append(dict(name=o.name, axle="front" if t > 0 else "rear", diameter=round(sz[2], 3),
                               spans_both_sides=sz[wid_ax] > 0.6 * W, width_extent=round(sz[wid_ax], 3), tris=i["tris"],
                               materials=i["materials"]))
parts["wheels_geometric_candidates"] = geo_wheels
report["part_detection_keyword"] = parts
report["part_detection_material_only"] = parts_by_material

# ---------------------------------------------------------------- brand check
_bc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".brandcheck")   # git-ignored list of brand names
BRAND_KW = ["logo", "badge", "emblem", "decal", "sticker", "brand", "lambang", "plate", "platnomor", "carp"] +     ([l.strip().lower() for l in open(_bc, encoding="utf-8") if l.strip()] if os.path.exists(_bc) else [])
def brand_hit(n):
    low = os.path.basename(n).lower()
    return any(k in low for k in BRAND_KW) or low.startswith("t_")
brand_names = []
for o in objs:
    if brand_hit(o.name): brand_names.append(("object", o.name))
for m in bpy.data.materials:
    if brand_hit(m.name): brand_names.append(("material", m.name))
for im in bpy.data.images:
    if brand_hit(im.name) or brand_hit(im.filepath): brand_names.append(("image", im.name + (" (MISSING: not on disk, not packed)" if not im.packed_file and not os.path.exists(bpy.path.abspath(im.filepath)) else "")))
for f in tex_index:
    if brand_hit(f): brand_names.append(("texture_file", f))
small = []
for o in meshes:
    i = info[o.name]
    if max(i["size"]) < 0.06 * L:
        t, s, h = norm(o)
        zone = None
        if t > 0.40 and abs(s) < 0.2 and 0.15 < h < 0.65: zone = "nose (bonnet/bumper front)"
        elif t < -0.40 and abs(s) < 0.25 and 0.2 < h < 0.85: zone = "tail (boot lid/rear bumper)"
        elif abs(s) > 0.38 and h < 0.45 and abs(t) > 0.18: zone = "wheel-centre region"
        elif 0.0 < t < 0.35 and 0.08 < abs(s) < 0.4 and 0.35 < h < 0.75: zone = "driver area (steering wheel?)"
        if zone:
            small.append(dict(name=o.name, zone=zone, t=round(t, 3), s=round(s, 3), h=round(h, 3),
                              size=[round(v, 4) for v in i["size"]], tris=i["tris"], materials=i["materials"]))
report["brand_check"] = {"name_matches": brand_names, "small_meshes_in_badge_zones": small}

# ---------------------------------------------------------------- underside ray-cast
bvh_objs = []
for o in meshes:
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    bvh_objs.append(BVHTree.FromBMesh(bm)); bm.free()
nx, ny = 60, 24
hits = down_facing = 0
z0 = all_min[2] - 0.05 * H
for a in range(nx):
    for b in range(ny):
        p = np.zeros(3)
        p[len_ax] = all_min[len_ax] + (a + 0.5) / nx * L
        p[wid_ax] = all_min[wid_ax] + (b + 0.5) / ny * W
        p[2] = z0
        best = None
        for bvh in bvh_objs:
            r = bvh.ray_cast(Vector(p), Vector((0, 0, 1)), 2 * H)
            if r[0] is not None and (best is None or r[3] < best[3]): best = r
        if best:
            hits += 1
            if best[1].z < 0: down_facing += 1
total = nx * ny
report["underside"] = dict(grid=f"{nx}x{ny} over full L x W footprint", rays=total,
                           hit_pct=round(100 * hits / total, 1),
                           first_hit_faces_down_pct=round(100 * down_facing / total, 1),
                           note="footprint includes corners outside the car outline, so ~85-92% means fully closed")

# ---------------------------------------------------------------- oddities
dups, seen = [], {}
for o in meshes:
    i = info[o.name]
    key = (i["verts"], tuple(round(v / (L * 1e-3)) for v in i["center"]), tuple(round(v / (L * 1e-3)) for v in i["size"]))
    seen.setdefault(key, []).append(o.name)
dups = [v for v in seen.values() if len(v) > 1]
far = [o.name for o in objs if (o.matrix_world.translation - Vector(center)).length > 2 * L]
unapplied = [o.name for o in objs if any(abs(v) > 1e-4 for v in o.rotation_euler) or any(abs(v - 1) > 1e-4 for v in o.scale)]
neg_scale = [n for n, i in info.items() if i["world_det"] < 0]
neg_vol = [n for n, i in info.items() if i["signed_volume_local"] < -1e-9]
report["oddities"] = dict(
    duplicate_overlapping_meshes=dups, objects_far_from_centre=far,
    unapplied_transforms=unapplied, negative_scale_objects=neg_scale,
    negative_signed_volume_meshes_possibly_inverted=neg_vol,
    ngon_objects={n: i["ngons"] for n, i in info.items() if i["ngons"]},
    animation_actions=[a.name for a in bpy.data.actions],
    objects_with_animation=[o.name for o in objs if o.animation_data and o.animation_data.action],
    shared_mesh_data={i["mesh_data"]: i["users_of_mesh"] for i in info.values() if i["users_of_mesh"] > 1},
)

# ---------------------------------------------------------------- renders
def srgb2lin(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
BG = tuple(srgb2lin(v / 255) for v in (0xF5, 0xF5, 0xF3))
scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
scene.render.resolution_percentage = 100
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try: scene.render.engine = eng; break
    except TypeError: pass
report["render_engine"] = scene.render.engine
try: scene.view_settings.view_transform = "Standard"
except TypeError: pass
world = bpy.data.worlds.new("inspect_world"); scene.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (*BG, 1); bg.inputs[1].default_value = 0.35
# camera-visible background exactly #F5F5F3, lighting from world at 0.6
lp = world.node_tree.nodes.new("ShaderNodeLightPath")
bg2 = world.node_tree.nodes.new("ShaderNodeBackground"); bg2.inputs[0].default_value = (*BG, 1); bg2.inputs[1].default_value = 1.0
mix = world.node_tree.nodes.new("ShaderNodeMixShader")
out = next(n for n in world.node_tree.nodes if n.type == "OUTPUT_WORLD")
world.node_tree.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
world.node_tree.links.new(bg.outputs[0], mix.inputs[1])
world.node_tree.links.new(bg2.outputs[0], mix.inputs[2])
world.node_tree.links.new(mix.outputs[0], out.inputs[0])

C = Vector(center); R = 0.5 * math.sqrt(L * L + W * W + H * H)
def add_area(name, direction, energy, size_):
    ld = bpy.data.lights.new(name, "AREA"); ld.energy = energy * R * R; ld.size = size_ * R
    ob = bpy.data.objects.new(name, ld); scene.collection.objects.link(ob)
    ob.location = C + direction.normalized() * 3 * R
    ob.rotation_euler = (C - ob.location).to_track_quat("-Z", "Y").to_euler()
add_area("key", front_vec * 0.6 + side_vec * 0.8 + up_vec * 1.2, 14, 2.0)
add_area("fill", -side_vec * 1.0 + front_vec * 0.4 + up_vec * 0.6, 5, 2.5)
add_area("rim", -front_vec * 1.0 + up_vec * 0.8, 7, 2.0)
add_area("top", up_vec, 6, 3.0)
add_area("under_fill", -up_vec + side_vec * 0.2, 3, 3.0)

camd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", camd)
scene.collection.objects.link(cam); scene.camera = cam
aspect = 1600 / 1000
def look(direction, up_hint):
    d = (-direction).normalized()          # camera forward
    z = -d; x = up_hint.cross(z).normalized(); y = z.cross(x)
    return Matrix((x, y, z)).transposed().to_4x4()
def corners():
    return [Vector((a, b, c)) for a in (all_min[0], all_max[0]) for b in (all_min[1], all_max[1]) for c in (all_min[2], all_max[2])]
def shoot(fname, direction, ortho=False, up_hint=None):
    up_hint = up_hint or up_vec
    M = look(direction, up_hint)
    rot = M.to_3x3()
    if ortho:
        camd.type = "ORTHO"
        inv = rot.transposed()
        pts = [inv @ (p - C) for p in corners()]
        ex = max(abs(p.x) for p in pts) * 2; ey = max(abs(p.y) for p in pts) * 2
        camd.ortho_scale = max(ex, ey * aspect) * 1.1
        cam.matrix_world = Matrix.Translation(C + direction.normalized() * 3 * R) @ M
    else:
        camd.type = "PERSP"; camd.lens = 50; camd.sensor_fit = "HORIZONTAL"; camd.sensor_width = 36
        tx = math.tan(camd.angle_x / 2) * 0.88; ty = tx / aspect
        inv = rot.transposed(); dist = 0.0
        for p in corners():
            q = inv @ (p - C)          # q.z > 0 = towards camera
            dist = max(dist, q.z + abs(q.x) / tx, q.z + abs(q.y) / ty)
        cam.matrix_world = Matrix.Translation(C + direction.normalized() * dist) @ M
    camd.clip_start = R * 0.01; camd.clip_end = R * 20
    scene.render.filepath = os.path.join(OUT, fname)
    bpy.ops.render.render(write_still=True)

shots_dir_34f = front_vec * 1.0 + side_vec * 0.85 + up_vec * 0.45
shots_dir_34r = -front_vec * 1.0 + side_vec * 0.85 + up_vec * 0.45
t_render = time.time()
shoot("01_front34.png", shots_dir_34f)
shoot("02_side.png", side_vec, ortho=True)
shoot("03_rear34.png", shots_dir_34r)
shoot("04_top.png", up_vec, ortho=True, up_hint=front_vec)
shoot("05_bottom.png", -up_vec, ortho=True, up_hint=front_vec)

# 07 wireframe: clay + dark wire overlay (in-memory only)
clay = bpy.data.materials.new("clay"); clay.use_nodes = True
cb = next(n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); cb.inputs[0].default_value = (0.75, 0.75, 0.75, 1)
wire = bpy.data.materials.new("wire"); wire.use_nodes = True
wb = next(n for n in wire.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); wb.inputs[0].default_value = (0.02, 0.02, 0.02, 1)
orig = {o.name: [s.material for s in o.material_slots] for o in meshes}
done_data = set()
for o in meshes:
    if o.data.name in done_data:
        continue
    done_data.add(o.data.name)
    o.data.materials.clear(); o.data.materials.append(clay); o.data.materials.append(wire)
for o in meshes:
    for s in o.material_slots: s.link = "DATA"
    mod = o.modifiers.new("wf", "WIREFRAME")
    mod.thickness = L * 0.0006; mod.use_replace = False; mod.material_offset = 1; mod.use_relative_offset = False
    mod.use_even_offset = False
shoot("07_wireframe.png", shots_dir_34f)
for o in meshes:
    o.modifiers.remove(o.modifiers["wf"])

# 06 parts id: flat emission colour per object
legend = []
random.seed(7)
n = len(meshes)
done_data = set()
for k, o in enumerate(sorted(meshes, key=lambda x: x.name)):
    hue = (k * 0.618033988749895) % 1.0
    sat = 0.55 + 0.4 * ((k * 7) % 3) / 2
    val = 0.65 + 0.35 * ((k * 5) % 2)
    rgb = colorsys.hsv_to_rgb(hue, sat, val)
    m = bpy.data.materials.new("id_" + o.name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (*[srgb2lin(c) for c in rgb], 1)
    outm = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(em.outputs[0], outm.inputs[0])
    for s in o.material_slots: s.link = "OBJECT"; s.material = m
    if not o.material_slots:
        o.data.materials.append(None); o.material_slots[0].link = "OBJECT"; o.material_slots[0].material = m
    hexc = "#%02X%02X%02X" % tuple(int(round(c * 255)) for c in rgb)
    legend.append(f"{hexc}  {o.name}  (tris={info[o.name]['tris']})")
shoot("06_parts_id.png", shots_dir_34f)
open(os.path.join(OUT, "parts_id_legend.txt"), "w", encoding="utf-8").write("\n".join(legend) + "\n")
report["render_seconds"] = round(time.time() - t_render, 1)

# ---------------------------------------------------------------- write reports
json.dump(report, open(os.path.join(OUT, "report.json"), "w", encoding="utf-8"), indent=2, default=str)

ax = report["axes"]; tot = report["totals"]
md += ["# Stage 2.0 — FBX inspection report", "",
       f"- Source: `{FBX}`", f"- Blender: {bpy.app.version_string}, render engine {report['render_engine']}", ""]
md += ["## Licence", ""]
if report["licence"] == "NOT FOUND":
    md += ["**NOT FOUND** — no licence/readme/credit file anywhere in the download.", ""]
else:
    for p, txt in report["licence"].items(): md += [f"`{p}`", "```", txt, "```", ""]
md += ["## Source files", ""] + [f"- {f}" for f in report["source_files"]] + [""]
md += ["## Import", "", f"- Operator: {importer}", f"- Settings: `{json.dumps(import_settings)}`",
       f"- Result: {report['import']['result']} in {report['import']['seconds']} s",
       "- Warnings/errors: see the 'Import log' section (appended from Blender stdout).", ""]
md += ["## Units & axes", "",
       f"- Scene units: {report['units']}",
       f"- Length axis: **{ax['length_axis']}**, width axis: {ax['width_axis']}, up: {ax['up_axis']}",
       f"- Front faces: **{ax['front_faces']}** ({ax['front_method']})",
       f"- Bounding box L x W x H: **{L:.4f} x {W:.4f} x {H:.4f}** (Blender units)",
       f"- bbox min {np.round(all_min, 4).tolist()}  max {np.round(all_max, 4).tolist()}  centre {np.round(center, 4).tolist()}",
       f"- Lowest Z: {all_min[2]:.4f} ({'on the ground' if abs(all_min[2]) < 0.01 * H else 'NOT on z=0'})",
       "- Front evidence:"] + [f"  - {e}" for e in ax["front_evidence"]] + [""]
md += ["## Totals", "", f"- Objects: {tot['objects']} {tot['by_type']}", f"- Meshes: {tot['meshes']} (unique mesh datablocks {tot['unique_mesh_datablocks']})",
       f"- Triangles: **{tot['triangles']:,}**", f"- Vertices: {tot['vertices']:,}", f"- N-gons (>4 sides): {tot['ngons']:,}", ""]
md += ["## Hierarchy", "", "```"] + tree_lines + ["```", ""]
md += ["## Materials", "", "| material | users | base colour | alpha | textures (resolution, found?) |", "|---|---|---|---|---|"]
for m in mats:
    tx = "; ".join(f"{os.path.basename(t['resolved_from_textures_folder'] or t['referenced_path'])} {t['resolution'][0]}x{t['resolution'][1]} "
                   f"{'ok' if t['found_as_referenced'] else ('relinked' if t['resolved_from_textures_folder'] else 'MISSING')} -> {','.join(t['linked_to'])}"
                   for t in m["textures"]) or "—"
    md.append(f"| {m['name']} | {m['users']} | {m['base_color']} | {m.get('alpha')} | {tx} |")
md += ["", "### Texture files on disk", "", "| file | resolution | KB | used by a material |", "|---|---|---|---|"]
for f, t in report["textures_on_disk"].items():
    md.append(f"| {f} | {t['resolution'][0]}x{t['resolution'][1]} | {t['bytes'] // 1024} | {t['used_by_a_material']} |")
md += ["", f"- Missing textures: {report['missing_textures'] or 'none'}", ""]
md += ["## Part detection (keyword + geometry; to be confirmed against 06_parts_id.png)", ""]
for k, v in parts.items():
    if k == "wheels_geometric_candidates":
        md.append(f"- **wheels (geometric: round side profile, touching ground)**: " + (", ".join(f"{w['name']} ({w['axle']} axle, dia {w['diameter']}, {'BOTH SIDES IN ONE MESH' if w['spans_both_sides'] else 'single wheel'}, tris={w['tris']})" for w in v) or "none"))
    else:
        md.append(f"- **{k}**: " + (", ".join(v) if v else "no separate mesh by name"))
md += ["", "Material-name-only hits (object name didn't match):"] + [f"- {k}: {', '.join(v)}" for k, v in parts_by_material.items() if v]
md += ["", "## Brand check", "", "- Name matches: " + (", ".join(f"{a}:{b}" for a, b in brand_names) or "none")]
md += ["- Small meshes in badge zones:"] + [f"  - {s['name']} — {s['zone']} size={s['size']} mats={s['materials']}" for s in small] + [""]
u = report["underside"]
md += ["## Underside", "", f"- {u['rays']} upward rays ({u['grid']}): **{u['hit_pct']}%** hit geometry; first hit faces down on {u['first_hit_faces_down_pct']}%.", f"- {u['note']}", ""]
od = report["oddities"]
md += ["## Oddities", "", "_negative_signed_volume is only meaningful for closed meshes; open shells (seats, carpets, panels) can show it without being inverted._", ""] + [f"- **{k}**: {v if v else 'none'}" for k, v in od.items()] + [""]
md += ["## Renders", "", "01_front34.png, 02_side.png, 03_rear34.png, 04_top.png, 05_bottom.png, 06_parts_id.png (+ parts_id_legend.txt), 07_wireframe.png", ""]
open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(md))
print("INSPECT_DONE", json.dumps({"tris": tot["triangles"], "L": L, "W": W, "H": H, "front": ax["front_faces"]}))
