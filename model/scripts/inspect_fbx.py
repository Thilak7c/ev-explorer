"""Inspect a downloaded model (read-only): .gltf / .glb / .fbx / .blend, whichever is given.
Stage 2.0 used it on the FBX; Stage 2.0b generalised it to any format and to one render per Blender process.

Never saves a .blend and never writes into the source folder. Everything goes to <out_dir>.

Usage (one Blender process per call, memory-safe):
  blender -b --factory-startup --python inspect_fbx.py -- <model> <out_dir> <source_root> [options]
    --mode=report            report.md + report.json (no renders)                      [default]
    --mode=render --shot=X   one render: 01_front34 02_side 03_rear34 04_top 05_bottom 06_parts_id
                             07_wireframe 08_nose 08_rear 08_wheel 08_steering 08_caliper 09_side
    --mode=compose           08_brand_closeups.png from the 08_* shots; 09_compare_ours.png from
                             09_side.png + --ours=<png>
    --front=+X|-X|+Y|-Y      override the front direction (after checking the renders)
    --samples=32 --res=1600x1000 --ortho_scale=<m>   (09_side: fixed scale so two models compare 1:1)
    --title="..."            report heading
"""
import bpy, bmesh, sys, os, json, math, colorsys, time, glob, re
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
MODEL, OUT, SRC_ROOT = argv[0], argv[1], argv[2]
OPT = {a[2:].split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv[3:] if a.startswith("--")}
MODE = OPT.get("mode", "report")
SHOT = OPT.get("shot")
FRONT_OVERRIDE = OPT.get("front")
SAMPLES = int(OPT.get("samples", 32))
RES = tuple(int(v) for v in OPT.get("res", "1600x1000").split("x"))
os.makedirs(OUT, exist_ok=True)
EXT = os.path.splitext(MODEL)[1].lower()
GARBLED = "�"


def safe(s):
    """names with lost (non-UTF-8) characters print as '?'"""
    return (s or "").replace(GARBLED, "?")


# ================================================================ compose (no model needed)
def load_px(path):
    im = bpy.data.images.load(path, check_existing=False)
    w_, h_ = im.size
    a = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, 4)
    bpy.data.images.remove(im)
    return a


def save_px(a, path):
    im = bpy.data.images.new("_c", a.shape[1], a.shape[0], alpha=True)
    im.pixels.foreach_set(a.ravel()); im.filepath_raw = path; im.file_format = "PNG"; im.save()
    bpy.data.images.remove(im)
    print("COMPOSED", os.path.basename(path))


if MODE == "compose":
    shots = [os.path.join(OUT, f"08_{k}.png") for k in ("nose", "rear", "wheel", "steering", "caliper")]
    shots = [p for p in shots if os.path.exists(p)]
    if shots:
        tiles = [load_px(p)[::2, ::2] for p in shots]
        th, tw = tiles[0].shape[:2]; cols = 3; rows = math.ceil(len(tiles) / cols); g = 6
        canvas = np.ones((rows * th + (rows - 1) * g, cols * tw + (cols - 1) * g, 4), dtype=np.float32); canvas[..., :3] = 0.2
        for k, t in enumerate(tiles):
            r_, c_ = divmod(k, cols)
            y0 = (rows - 1 - r_) * (th + g)                     # Blender pixel rows run bottom-up
            canvas[y0:y0 + th, c_ * (tw + g):c_ * (tw + g) + tw] = t
        save_px(canvas, os.path.join(OUT, "08_brand_closeups.png"))
    a_p, b_p = os.path.join(OUT, "09_side.png"), OPT.get("ours")
    if b_p and os.path.exists(a_p) and os.path.exists(b_p):
        A, B = load_px(a_p), load_px(b_p)
        canvas = np.ones((A.shape[0] + B.shape[0] + 8, A.shape[1], 4), dtype=np.float32); canvas[..., :3] = 0.2
        canvas[B.shape[0] + 8:] = A; canvas[:B.shape[0]] = B      # candidate on top, ours below
        save_px(canvas, os.path.join(OUT, "09_compare_ours.png"))
    sys.exit(0)

# ================================================================ load
report = {"source_model": os.path.basename(MODEL), "format": EXT, "blender_version": bpy.app.version_string}
md = []
bpy.ops.wm.read_factory_settings(use_empty=True)


def op_defaults(op):
    rna = op.get_rna_type()
    return {p.identifier: (list(p.default_array) if getattr(p, "is_array", False) else getattr(p, "default", None))
            for p in rna.properties if p.identifier not in ("rna_type", "filepath", "directory", "files", "filter_glob")
            and not p.identifier.startswith("filter_")}


t0 = time.time()
if EXT in (".gltf", ".glb"):
    op = bpy.ops.import_scene.gltf; importer = "bpy.ops.import_scene.gltf (Blender glTF importer), all defaults"
elif EXT == ".fbx":
    if hasattr(bpy.ops.wm, "fbx_import"):
        op = bpy.ops.wm.fbx_import; importer = "bpy.ops.wm.fbx_import (Blender 5.x built-in C++ FBX importer), all defaults"
    else:
        op = bpy.ops.import_scene.fbx; importer = "bpy.ops.import_scene.fbx (Python add-on importer), all defaults"
elif EXT == ".blend":
    op = None; importer = "bpy.ops.wm.open_mainfile (read only, never saved)"
else:
    raise SystemExit(f"unsupported format {EXT}")
if op is not None:
    import_settings = {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in op_defaults(op).items()}
    res = op(filepath=MODEL)
else:
    import_settings = {}
    res = bpy.ops.wm.open_mainfile(filepath=MODEL)
report["import"] = {"operator": importer, "result": list(res), "settings": import_settings, "seconds": round(time.time() - t0, 1)}

scene = bpy.context.scene
report["units"] = {"system": scene.unit_settings.system, "scale_length": scene.unit_settings.scale_length,
                   "length_unit": scene.unit_settings.length_unit}
objs = [o for o in scene.objects if o.type not in ("CAMERA", "LIGHT")]
meshes = [o for o in objs if o.type == "MESH"]


# ---------------------------------------------------------------- labels: glTF mesh nodes are "Object_N"; use the nearest named parent
def meaningful(n):
    return not re.fullmatch(r"Object_\d+", n) and GARBLED not in n


def label(o):
    p = o
    while p is not None and not meaningful(p.name):
        p = p.parent
    base = re.sub(r"_\d+$", "", p.name) if p else o.name
    return base if p is o else f"{base} > {safe(o.name)}"


def path(o):
    names = []
    while o is not None:
        names.append(safe(o.name)); o = o.parent
    return " / ".join(reversed(names))


LBL = {o.name: label(o) for o in objs}


# ---------------------------------------------------------------- per-mesh geometry
def world_verts(o):
    me = o.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


info = {}
for o in meshes:
    me = o.data
    wv = world_verts(o) if len(me.vertices) else np.zeros((0, 3))
    me.calc_loop_triangles()
    lt = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", lt)
    lco = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", lco); lco = lco.reshape(-1, 3)
    vol = 0.0
    if len(lt):
        t = lt.reshape(-1, 3)
        vol = float(np.einsum("ij,ij->i", lco[t[:, 0]], np.cross(lco[t[:, 1]], lco[t[:, 2]])).sum() / 6.0)
    mn, mx = (wv.min(0), wv.max(0)) if len(wv) else (np.zeros(3), np.zeros(3))
    info[o.name] = dict(verts=len(me.vertices), tris=len(me.loop_triangles), ngons=sum(1 for p in me.polygons if len(p.vertices) > 4),
                        quads=sum(1 for p in me.polygons if len(p.vertices) == 4), polys=len(me.polygons),
                        signed_volume_local=vol, world_det=o.matrix_world.to_3x3().determinant(),
                        bmin=mn.tolist(), bmax=mx.tolist(), size=(mx - mn).tolist(), center=((mn + mx) / 2).tolist(),
                        materials=[s.material.name if s.material else None for s in o.material_slots],
                        mesh_data=me.name, users_of_mesh=me.users, uv_layers=len(me.uv_layers),
                        color_attrs=[a.name for a in getattr(me, "color_attributes", [])], label=LBL[o.name])

ALL = np.array([[*i["bmin"], *i["bmax"]] for i in info.values()])
amin, amax = ALL[:, :3].min(0), ALL[:, 3:].max(0)
# flat ground planes (baked shadow cards): no thickness, big footprint, at the very bottom
fp = amax - amin
flat = [n for n, i in info.items() if i["size"][2] < 0.002 * fp.max() and i["size"][0] * i["size"][1] > 0.25 * fp[0] * fp[1]
        and i["bmax"][2] - amin[2] < 0.01 * fp[2]]
core = [n for n in info if n not in flat] or list(info)
CM = np.array([[*info[n]["bmin"], *info[n]["bmax"]] for n in core])
all_min, all_max = CM[:, :3].min(0), CM[:, 3:].max(0)
size = all_max - all_min
center = (all_max + all_min) / 2
len_ax = max([0, 1], key=lambda i: size[i]); wid_ax = 1 - len_ax
AX = "XYZ"
L, W, H = size[len_ax], size[wid_ax], size[2]

# ---------------------------------------------------------------- front direction
votes, evidence = 0.0, []
for o in meshes:
    if o.name in flat:
        continue
    nm = (LBL[o.name] + " " + " ".join(m or "" for m in info[o.name]["materials"])).lower()
    rel = (info[o.name]["center"][len_ax] - center[len_ax]) / (L / 2)
    if abs(rel) < 0.55:
        continue
    if any(k in nm for k in ("head", "front", "grill", "frunk", "headl")):
        votes += np.sign(rel); evidence.append(f"'{LBL[o.name]}' (front-ish name) at rel {rel:+.2f}")
    if any(k in nm for k in ("tail", "rear", "trunk", "boot")):
        votes -= np.sign(rel); evidence.append(f"'{LBL[o.name]}' (rear-ish name) at rel {rel:+.2f}")
if FRONT_OVERRIDE:
    front_sign = 1 if FRONT_OVERRIDE[0] == "+" else -1; front_method = f"override {FRONT_OVERRIDE} (confirmed visually)"
elif votes != 0:
    front_sign = int(np.sign(votes)); front_method = f"name heuristics (vote {votes:+.0f})"
else:
    front_sign = 1; front_method = "no evidence; assumed +"
front_vec = Vector((0, 0, 0)); front_vec[len_ax] = front_sign
side_vec = Vector((0, 0, 0)); side_vec[wid_ax] = 1
up_vec = Vector((0, 0, 1))
# car-left: with front and up known, left = up x front
left_vec = up_vec.cross(front_vec)


def norm(o):
    """t along length (+0.5 = front), s towards car-left (+0.5 = left side), h 0..1 height"""
    c = Vector(info[o.name]["center"]) - Vector(center)
    return c.dot(front_vec) / L, c.dot(left_vec) / W, (info[o.name]["center"][2] - all_min[2]) / H


# ================================================================ render mode
def srgb2lin(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


BG = tuple(srgb2lin(v / 255) for v in (0xF5, 0xF5, 0xF3))
C = Vector(center); R = 0.5 * math.sqrt(L * L + W * W + H * H)


def studio(ground=True):
    """the Stage 2.1c/2.2 review rig (EEVEE, #F5F5F3, key/fill/top/rim area lights, AO ground), scaled to this model"""
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try: scene.render.engine = eng; break
        except TypeError: pass
    scene.render.resolution_x, scene.render.resolution_y = RES
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    try: scene.view_settings.look = "None"
    except TypeError: pass
    try: scene.eevee.taa_render_samples = SAMPLES
    except Exception: pass
    for attr, val in (("use_shadows", True), ("use_raytracing", True), ("shadow_pool_size", "512")):
        try: setattr(scene.eevee, attr, val)
        except Exception: pass
    w = bpy.data.worlds.new("studio"); scene.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    b_env = nt.nodes.new("ShaderNodeBackground"); b_env.inputs[0].default_value = (*BG, 1); b_env.inputs[1].default_value = 0.22
    b_cam = nt.nodes.new("ShaderNodeBackground"); b_cam.inputs[0].default_value = (*BG, 1); b_cam.inputs[1].default_value = 1.0
    mix = nt.nodes.new("ShaderNodeMixShader"); outw = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(b_env.outputs[0], mix.inputs[1])
    nt.links.new(b_cam.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], outw.inputs[0])
    k = L / 4.0                                                  # rig was tuned for a 4 m car
    fr, lf = front_vec, left_vec
    for name, d, energy, sz in (("key", fr * -3 + lf * -4 + up_vec * 6, 120, 5), ("fill", fr * 2 + lf * 5 + up_vec * 4, 45, 6),
                                ("top", up_vec * 7, 60, 7), ("rim", fr * 6 + up_vec * 3, 35, 4)):
        Ld = bpy.data.lights.new(name, "AREA"); Ld.energy = energy * k * k; Ld.size = sz * k
        ob = bpy.data.objects.new(name, Ld); scene.collection.objects.link(ob)
        ob.location = C + d * k; ob.rotation_euler = (C - ob.location).to_track_quat("-Z", "Y").to_euler()
    if ground:
        gm = bpy.data.materials.new("ground_ao"); gm.use_nodes = True
        gnt = gm.node_tree; gnt.nodes.clear()
        ao = gnt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.5 * k; ao.samples = 16
        mr = gnt.nodes.new("ShaderNodeMapRange"); mr.inputs[3].default_value = 0.55; mr.inputs[4].default_value = 1.0
        mul = gnt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
        mul.inputs[6].default_value = (*BG, 1)
        em = gnt.nodes.new("ShaderNodeEmission"); go = gnt.nodes.new("ShaderNodeOutputMaterial")
        gnt.links.new(ao.outputs["AO"], mr.inputs[0]); gnt.links.new(mr.outputs[0], mul.inputs[7])
        gnt.links.new(mul.outputs[2], em.inputs[0]); gnt.links.new(em.outputs[0], go.inputs[0])
        me = bpy.data.meshes.new("ground"); s = 10 * L; z = float(all_min[2]) - 0.0005 * L
        me.from_pydata([(C.x - s, C.y - s, z), (C.x + s, C.y - s, z), (C.x + s, C.y + s, z), (C.x - s, C.y + s, z)], [], [(0, 1, 2, 3)])
        g = bpy.data.objects.new("ground", me); scene.collection.objects.link(g); me.materials.append(gm)


camd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", camd)
scene.collection.objects.link(cam); scene.camera = cam
aspect = RES[0] / RES[1]


def look(direction, up_hint):
    z = direction.normalized(); x = up_hint.cross(z).normalized(); y = z.cross(x)
    return Matrix((x, y, z)).transposed().to_4x4()


def box_corners(mn, mx):
    return [Vector((a, b, c)) for a in (mn[0], mx[0]) for b in (mn[1], mx[1]) for c in (mn[2], mx[2])]


def shoot(fname, direction, ortho=False, up_hint=None, target=None, box=None, lens=50, margin=0.88, ortho_scale=None):
    up_hint = up_hint or up_vec
    tgt = Vector(target) if target is not None else C
    pts = box_corners(*box) if box is not None else box_corners(all_min, all_max)
    M = look(direction, up_hint); rot = M.to_3x3(); inv = rot.transposed()
    if ortho:
        camd.type = "ORTHO"
        q = [inv @ (p - tgt) for p in pts]
        ex = max(abs(p.x) for p in q) * 2; ey = max(abs(p.y) for p in q) * 2
        camd.ortho_scale = float(ortho_scale) if ortho_scale else max(ex, ey * aspect) * 1.1
        cam.matrix_world = Matrix.Translation(tgt + direction.normalized() * 3 * R) @ M
    else:
        camd.type = "PERSP"; camd.lens = lens; camd.sensor_fit = "HORIZONTAL"; camd.sensor_width = 36
        tx = math.tan(camd.angle_x / 2) * margin; ty = tx / aspect
        dist = 0.0
        for p in pts:
            q = inv @ (p - tgt)
            dist = max(dist, q.z + abs(q.x) / tx, q.z + abs(q.y) / ty)
        cam.matrix_world = Matrix.Translation(tgt + direction.normalized() * dist) @ M
    camd.clip_start = R * 0.002; camd.clip_end = R * 20
    scene.render.filepath = os.path.join(OUT, fname)
    bpy.ops.render.render(write_still=True)
    print("RENDERED", fname)


def bbox_of(names, pad=0.0):
    B = np.array([[*info[n]["bmin"], *info[n]["bmax"]] for n in names])
    mn, mx = B[:, :3].min(0) - pad, B[:, 3:].max(0) + pad
    return mn, mx


def find(regex, side=None):
    """meshes whose label/path matches regex; side=+1 car-left / -1 car-right / None any"""
    out = [o.name for o in meshes if re.search(regex, path(o), re.I)]
    if side is not None:
        out = [n for n in out if np.sign(norm(bpy.data.objects[n])[1]) == side]
    return out


if MODE == "render":
    d34f = front_vec * 1.0 + left_vec * 0.85 + up_vec * 0.45
    d34r = -front_vec * 1.0 + left_vec * 0.85 + up_vec * 0.45
    if SHOT in ("01_front34", "02_side", "03_rear34", "04_top"):
        studio()
        {"01_front34": lambda: shoot("01_front34.png", d34f), "02_side": lambda: shoot("02_side.png", left_vec, ortho=True),
         "03_rear34": lambda: shoot("03_rear34.png", d34r),
         "04_top": lambda: shoot("04_top.png", up_vec, ortho=True, up_hint=front_vec)}[SHOT]()
    elif SHOT == "05_bottom":
        studio(ground=False)
        for n in flat: bpy.data.objects[n].hide_render = True          # the baked shadow card would hide the underside
        shoot("05_bottom.png", -up_vec, ortho=True, up_hint=front_vec)
    elif SHOT == "09_side":
        studio()
        os_ = float(OPT.get("ortho_scale", 6))                 # same scale + same ground line for every model -> 1:1 comparison
        shoot(OPT.get("out_name", "09_side") + ".png", left_vec, ortho=True,
              target=Vector((C.x, C.y, all_min[2] + 0.5 * os_ / aspect - 0.25)), ortho_scale=os_)
    elif SHOT == "07_wireframe":
        studio()
        clay = bpy.data.materials.new("clay"); clay.use_nodes = True
        next(n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs[0].default_value = (0.75, 0.75, 0.75, 1)
        wire = bpy.data.materials.new("wire"); wire.use_nodes = True
        next(n for n in wire.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs[0].default_value = (0.02, 0.02, 0.02, 1)
        for me in {o.data for o in meshes}:
            me.materials.clear(); me.materials.append(clay); me.materials.append(wire)
        for o in meshes:
            for s_ in o.material_slots: s_.link = "DATA"
            mod = o.modifiers.new("wf", "WIREFRAME")
            mod.thickness = L * 0.0005 / max(o.matrix_world.to_scale()); mod.use_replace = False; mod.material_offset = 1
            mod.use_relative_offset = False; mod.use_even_offset = False
        shoot("07_wireframe.png", d34f)
    elif SHOT == "06_parts_id":
        studio()
        legend = []
        for k, o in enumerate(sorted(meshes, key=lambda x: (LBL[x.name], x.name))):
            hue = (k * 0.618033988749895) % 1.0
            rgb = colorsys.hsv_to_rgb(hue, 0.55 + 0.4 * ((k * 7) % 3) / 2, 0.65 + 0.35 * ((k * 5) % 2))
            m = bpy.data.materials.new("id_%d" % k); m.use_nodes = True
            nt = m.node_tree; nt.nodes.clear()
            em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (*[srgb2lin(c) for c in rgb], 1)
            outm = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(em.outputs[0], outm.inputs[0])
            if not o.material_slots: o.data.materials.append(None)
            for s_ in o.material_slots: s_.link = "OBJECT"; s_.material = m
            legend.append("#%02X%02X%02X  %-12s  %-60s  tris=%d" % (*[int(round(c * 255)) for c in rgb], o.name, LBL[o.name], info[o.name]["tris"]))
        shoot("06_parts_id.png", d34f)
        open(os.path.join(OUT, "parts_id_legend.txt"), "w", encoding="utf-8").write("\n".join(legend) + "\n")
    elif SHOT.startswith("08_"):
        studio()
        key = SHOT[3:]
        pad = 0.04 * L
        if key == "nose":
            names = find(r"logo", None); names = [n for n in names if norm(bpy.data.objects[n])[0] > 0.35] or find(r"front.?(bumper|grille)")
            mn, mx = bbox_of(names, pad); shoot("08_nose.png", front_vec + left_vec * 0.35 + up_vec * 0.25, target=(mn + mx) / 2, box=(mn, mx), lens=85)
        elif key == "rear":
            names = [n for n in find(r"logo|plate|tail.?lamp|trunk.*lamp") if norm(bpy.data.objects[n])[0] < -0.35]
            mn, mx = bbox_of(names, pad); shoot("08_rear.png", -front_vec + left_vec * 0.3 + up_vec * 0.2, target=(mn + mx) / 2, box=(mn, mx), lens=85)
        elif key == "wheel":
            names = [n for n in find(r"wheel|tire|tyre|rim|roll") if norm(bpy.data.objects[n])[0] > 0 and norm(bpy.data.objects[n])[1] > 0]
            mn, mx = bbox_of(names, 0.01 * L); shoot("08_wheel.png", left_vec + front_vec * 0.15, target=(mn + mx) / 2, box=(mn, mx), lens=85)
        elif key == "caliper":
            names = [n for n in find(r"caliper|_kq") if norm(bpy.data.objects[n])[0] > 0 and norm(bpy.data.objects[n])[1] > 0]
            for n in find(r"tire|tyre"): bpy.data.objects[n].hide_render = True         # look through the tyre at the caliper
            mn, mx = bbox_of(names, 0.03 * L)
            shoot("08_caliper.png", left_vec + front_vec * 0.35 + up_vec * 0.1, target=(mn + mx) / 2, box=(mn, mx), lens=85)
        elif key == "steering":
            tgt = Vector(OPT["steer_target"].split(",")) if "steer_target" in OPT else None
            if tgt is None:                                   # driver side unknown: aim at the front of the cabin, centre-left
                tgt = C + front_vec * 0.12 * L + left_vec * 0.18 * W + up_vec * (all_min[2] + 0.55 * H - C.z)
            tgt = Vector([float(v) for v in tgt])
            hide = [o for o in meshes if re.search(r"roof|windshield|skyglass|door_.f_|glass", path(o), re.I)]
            for o in hide: o.hide_render = True              # open the cabin from above-behind
            box = (np.array(tgt) - 0.28 * W, np.array(tgt) + 0.28 * W)
            shoot("08_steering.png", -front_vec * 0.9 + up_vec * 0.9 + left_vec * 0.25, target=tgt, box=box, lens=50, margin=0.95)
    else:
        raise SystemExit(f"unknown shot {SHOT}")
    sys.exit(0)

# ================================================================ report mode
# ---------------------------------------------------------------- licence + source files
lic_files = [p for p in glob.glob(os.path.join(SRC_ROOT, "**", "*"), recursive=True)
             if os.path.isfile(p) and any(k in os.path.basename(p).lower() for k in ("licen", "readme", "credit", "attribution"))]
report["licence"] = {os.path.relpath(p, SRC_ROOT): open(p, encoding="utf-8", errors="replace").read() for p in lic_files} or "NOT FOUND"
report["source_files"] = {os.path.relpath(p, SRC_ROOT).replace("\\", "/"): os.path.getsize(p)
                          for p in sorted(glob.glob(os.path.join(SRC_ROOT, "**", "*"), recursive=True)) if os.path.isfile(p)}

# ---------------------------------------------------------------- file-level metadata (provenance)
meta = {}
if EXT in (".gltf", ".glb"):
    if EXT == ".gltf":
        J = json.load(open(MODEL, encoding="utf-8"))
    else:
        import struct
        d = open(MODEL, "rb").read(); J = json.loads(d[20:20 + struct.unpack_from("<I", d, 12)[0]].decode("utf-8"))
    meta = dict(asset=J.get("asset"), extensionsUsed=J.get("extensionsUsed"), scenes=[s.get("name") for s in J.get("scenes", [])],
                node_extras=[(safe(n.get("name")), n["extras"]) for n in J.get("nodes", []) if n.get("extras")],
                material_extras=[(m.get("name"), m["extras"]) for m in J.get("materials", []) if m.get("extras")],
                image_uris=[i.get("uri") for i in J.get("images", [])],
                garbled_node_names=sum(1 for n in J.get("nodes", []) if GARBLED in (n.get("name") or "")),
                counts={k: len(v) for k, v in J.items() if isinstance(v, list)})
report["file_metadata"] = meta

# ---------------------------------------------------------------- hierarchy
def obj_row(o):
    r = dict(name=safe(o.name), label=LBL[o.name], type=o.type, parent=safe(o.parent.name) if o.parent else None,
             location=[round(v, 5) for v in o.location], rotation_euler_deg=[round(math.degrees(v), 3) for v in o.rotation_euler],
             scale=[round(v, 5) for v in o.scale], animation=bool(o.animation_data and o.animation_data.action))
    if o.name in info:
        i = info[o.name]
        r.update(bbox_size_world=[round(v, 4) for v in i["size"]], bbox_center_world=[round(v, 4) for v in i["center"]],
                 tris=i["tris"], verts=i["verts"], materials=i["materials"])
    return r


rows = {o.name: obj_row(o) for o in objs}
report["hierarchy"] = [rows[o.name] for o in objs]
tree_lines = []


def subtree_tris(o):
    return info.get(o.name, {}).get("tris", 0) + sum(subtree_tris(c) for c in o.children)


def walk(o, d):
    r = rows[o.name]
    extra = f" tris={r['tris']} mats={r['materials']} size={r['bbox_size_world']}" if "tris" in r else f" (subtree tris={subtree_tris(o)})"
    tree_lines.append("  " * d + f"- {safe(o.name)} [{o.type}]" + ("" if r["scale"] == [1, 1, 1] else f" scale={r['scale'][0]:g}") + extra)
    for c in sorted(o.children, key=lambda x: x.name):
        walk(c, d + 1)


for o in sorted([o for o in objs if o.parent is None], key=lambda x: x.name):
    walk(o, 0)

report["totals"] = dict(objects=len(objs), meshes=len(meshes),
                        by_type={t: sum(1 for o in objs if o.type == t) for t in sorted({o.type for o in objs})},
                        triangles=sum(i["tris"] for i in info.values()), vertices=sum(i["verts"] for i in info.values()),
                        triangles_excluding_ground_planes=sum(info[n]["tris"] for n in core),
                        unique_mesh_datablocks=len({i["mesh_data"] for i in info.values()}),
                        quads=sum(i["quads"] for i in info.values()), polygons=sum(i["polys"] for i in info.values()))

# ---------------------------------------------------------------- axes
report["axes"] = dict(length_axis=AX[len_ax], width_axis=AX[wid_ax], up_axis="Z (Blender; glTF/FBX Y-up converted on import)",
                      front_faces=("+" if front_sign > 0 else "-") + AX[len_ax], front_method=front_method,
                      car_left=("+" if left_vec[wid_ax] > 0 else "-") + AX[wid_ax], front_evidence=evidence[:20],
                      bbox_min=all_min.tolist(), bbox_max=all_max.tolist(), length=L, width=W, height=H,
                      lowest_z=float(all_min[2]), bbox_center=center.tolist(),
                      ground_planes_excluded=[LBL[n] for n in flat],
                      bbox_including_ground_planes=dict(min=amin.tolist(), max=amax.tolist()))

# ---------------------------------------------------------------- materials / textures
tex_dir = os.path.join(SRC_ROOT, "textures")
tex_index = {f.lower(): os.path.join(tex_dir, f) for f in os.listdir(tex_dir)} if os.path.isdir(tex_dir) else {}
mats = []
for m in bpy.data.materials:
    entry = dict(name=m.name, users=m.users, base_color=None, textures=[], blend=getattr(m, "surface_render_method", ""))
    if m.node_tree:
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            entry["base_color"] = [round(v, 4) for v in bsdf.inputs["Base Color"].default_value]
            entry["alpha"] = round(bsdf.inputs["Alpha"].default_value, 3)
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                img = n.image
                ref = img.filepath
                exists = bool(img.packed_file) or os.path.exists(bpy.path.abspath(ref))
                linked_to = [l.to_socket.name for o_ in n.outputs for l in o_.links]
                entry["textures"].append(dict(image=img.name, file=os.path.basename(ref), packed=bool(img.packed_file), found=exists,
                                              resolution=list(img.size), linked_to=linked_to))
    mats.append(entry)
report["materials"] = mats
used_tex = {t["file"].lower() for m in mats for t in m["textures"]}
report["textures_on_disk"] = {}
for f, p in sorted(tex_index.items()):
    img = bpy.data.images.load(p, check_existing=True)
    report["textures_on_disk"][f] = dict(resolution=list(img.size), bytes=os.path.getsize(p), used_by_a_material=f in used_tex)
report["missing_textures"] = [t["file"] for m in mats for t in m["textures"] if not t["found"]]

# ---------------------------------------------------------------- part detection (by label = nearest named node)
KW = {
    "body_shell": [r"body_external", r"paint(?!_internal)", r"fender", r"bumper", r"roof_paint", r"\bshell\b", r"carpaint"],
    "glass": [r"glass", r"windshield", r"window", r"\bboli\b"],
    "bonnet_frunk_lid": [r"frunk", r"hood", r"bonnet"],
    "rear_opening": [r"trunk", r"boot", r"tailgate", r"hatch", r"liftback"],
    "doors": [r"door"],
    "wheels": [r"wheel", r"tire", r"tyre", r"\brim\b", r"roll_"],
    "brakes": [r"caliper", r"disc", r"disk", r"rotor", r"_kq\b"],
    "interior_seats": [r"seat", r"internal", r"interior", r"dash", r"steer", r"leather", r"cloth", r"console"],
    "underbody": [r"under", r"floor", r"bottom", r"chassis"],
    "lights": [r"lamp", r"light"],
    "mirrors": [r"mirror"],
    "hinges_struts": [r"stent", r"hinge", r"strut", r"pivot"],
    "shadow_card": [r"shadow"],
}
parts = {k: sorted({LBL[o.name] for o in meshes if any(re.search(p, path(o), re.I) for p in pats)}) for k, pats in KW.items()}
tris_by = {k: sum(info[o.name]["tris"] for o in meshes if any(re.search(p, path(o), re.I) for p in pats)) for k, pats in KW.items()}
# pivots: empties whose children are offset by exactly their negated translation (rest-pose pivot on a hinge line)
pivots = []
for o in objs:
    if o.type == "EMPTY" and o.children and re.search(r"door_[lr][fb]_\d+$|frunk_body|frunk_stents|trunk_body_\d|trunk_stents_[lr]_\d+$|wheel_[lr][fb]_\d+$|roll_",
                                                       o.name, re.I):
        p = o.matrix_world.translation
        pivots.append(dict(name=safe(o.name), world=[round(v, 4) for v in p],
                           t=round((p - C).dot(front_vec) / L, 3), s=round((p - C).dot(left_vec) / W, 3), h=round((p.z - all_min[2]) / H, 3),
                           children=len(o.children)))
report["part_detection"] = dict(by_label=parts, tris=tris_by, pivot_empties=pivots)

# wheels: per corner, which sub-parts exist and whether they are separate meshes
wheels = {}
for o in meshes:
    m_ = re.search(r"wheel_([lr][fb])", path(o), re.I)
    if m_:
        wheels.setdefault(m_.group(1).upper(), []).append(LBL[o.name].split("Wheel_")[-1])
report["part_detection"]["wheels_per_corner"] = {k: sorted(v) for k, v in sorted(wheels.items())}

# ---------------------------------------------------------------- brand check
_bc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".brandcheck")   # git-ignored list of brand names
BRAND_KW = ["logo", "badge", "emblem", "decal", "sticker", "brand", "wordmark", "plate", "plaid", "lettering"] + \
           ([l.strip().lower() for l in open(_bc, encoding="utf-8") if l.strip()] if os.path.exists(_bc) else [])


def brand_hit(n):
    low = os.path.basename(n or "").lower()
    return any(k in low for k in BRAND_KW) or low.startswith("t_")


brand = {"objects": sorted({safe(o.name) for o in objs if brand_hit(o.name)}),
         "materials": sorted({m.name for m in bpy.data.materials if brand_hit(m.name)}),
         "texture_files": sorted(f for f in tex_index if brand_hit(f))}
brand["logo_meshes"] = [dict(label=LBL[o.name], t=round(norm(o)[0], 3), s=round(norm(o)[1], 3), h=round(norm(o)[2], 3),
                             size_mm=[round(v * 1000) for v in info[o.name]["size"]], tris=info[o.name]["tris"], materials=info[o.name]["materials"])
                        for o in meshes if brand_hit(LBL[o.name].split(" > ")[0])]
small = []
for o in meshes:
    i = info[o.name]
    if max(i["size"]) < 0.06 * L and o.name not in flat:
        t, s, h = norm(o)
        zone = None
        if t > 0.40 and abs(s) < 0.25 and 0.15 < h < 0.7: zone = "nose"
        elif t < -0.40 and abs(s) < 0.3 and 0.2 < h < 0.85: zone = "tail"
        elif abs(s) > 0.38 and h < 0.45 and abs(t) > 0.18: zone = "wheel centre / caliper"
        elif 0.0 < t < 0.35 and 0.05 < abs(s) < 0.4 and 0.35 < h < 0.75: zone = "driver area (steering?)"
        if zone:
            small.append(dict(label=LBL[o.name], zone=zone, t=round(t, 3), s=round(s, 3), h=round(h, 3),
                              size_mm=[round(v * 1000) for v in i["size"]], tris=i["tris"], materials=i["materials"]))
brand["small_meshes_in_badge_zones"] = small
report["brand_check"] = brand

# ---------------------------------------------------------------- provenance: name patterns typical of game rips / paid-asset conversions
PROV = {
    "gta_style (_ok/_dam/_dummy/_vlo/ped_/ug_/dvornik)": r"(_ok$|_dam$|_dummy|_vlo\b|chassis_vlo|^ped_|^ug_|dvornik|\.yft|\.ytd|\.dff|\.txd)",
    "lod_suffix": r"(_lod\d|lod\d$|_l\d$|_hi$|_lo$)",
    "game_titles (forza/assetto/beamng/gta/nfs/gt7)": r"(forza|assetto|beamng|\bgta\b|\bnfs\b|gran.?turismo|\bgt7\b|\bkn5\b|jbeam)",
    "vehicle_dot": r"^vehicle\.",
    "source_file_in_node_name": r"\.(glb|gltf|fbx|max|c4d|obj|3ds|blend|ma|mb)(_\d+)?$",
    "timestamped_auto_id": r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}",
    "pinyin_or_cn_names (boli/kq/lantai/...)": r"^(boli|car_kq|kq|lantai|chemen|lungu|deng|zuoyi)$|_kq$",
    "configurator_structure (Roll_*_Group / *_Stents / CarShadow)": r"(roll_[lr][fb]_group|_stents|carshadow)",
}
all_names = [safe(o.name) for o in objs] + [m.name for m in bpy.data.materials] + [safe(me.name) for me in bpy.data.meshes] + \
            list(tex_index.keys())
prov = {k: sorted({n for n in all_names if re.search(p, n, re.I)})[:20] for k, p in PROV.items()}
report["provenance_name_hits"] = prov
report["provenance_mesh_stats"] = dict(
    all_triangles=all(i["quads"] == 0 and i["ngons"] == 0 for i in info.values()),
    uv_layers_hist={str(k): sum(1 for i in info.values() if i["uv_layers"] == k) for k in sorted({i["uv_layers"] for i in info.values()})},
    meshes_with_color_attributes=sorted({LBL[n] for n, i in info.items() if i["color_attrs"]}),
    max_texture_resolution=max((max(t["resolution"]) for t in report["textures_on_disk"].values()), default=0),
    garbled_names=sum(1 for o in objs if GARBLED in o.name),
)

# ---------------------------------------------------------------- underside ray-cast
bvh_objs = []
for o in meshes:
    if o.name in flat:
        continue
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    bvh_objs.append(BVHTree.FromBMesh(bm)); bm.free()
nx, ny = 60, 24
hits = down_facing = 0
z0 = all_min[2] - 0.05 * H
for a in range(nx):
    for b in range(ny):
        p = Vector((0, 0, z0))
        p[len_ax] = all_min[len_ax] + (a + 0.5) / nx * L
        p[wid_ax] = all_min[wid_ax] + (b + 0.5) / ny * W
        best = None
        for bvh in bvh_objs:
            r = bvh.ray_cast(p, Vector((0, 0, 1)), 2 * H)
            if r[0] is not None and (best is None or r[3] < best[3]): best = r
        if best:
            hits += 1
            if best[1].z < 0: down_facing += 1
total = nx * ny
report["underside"] = dict(grid=f"{nx}x{ny} over full L x W footprint (shadow card excluded)", rays=total,
                           hit_pct=round(100 * hits / total, 1), first_hit_faces_down_pct=round(100 * down_facing / total, 1),
                           note="footprint includes corners outside the car outline, so ~85-92% means fully closed")

# ---------------------------------------------------------------- oddities
seen = {}
for n, i in info.items():
    key = (i["verts"], tuple(round(v / (L * 1e-3)) for v in i["center"]), tuple(round(v / (L * 1e-3)) for v in i["size"]))
    seen.setdefault(key, []).append(LBL[n])
neg_vol = [LBL[n] for n, i in info.items() if i["signed_volume_local"] < -1e-9]
report["oddities"] = dict(
    duplicate_overlapping_meshes=[v for v in seen.values() if len(v) > 1],
    objects_far_from_centre=[safe(o.name) for o in objs if (o.matrix_world.translation - C).length > 2 * L],
    non_unit_scale_objects=sum(1 for o in objs if any(abs(v - 1) > 1e-4 for v in o.scale)),
    rotated_objects=sum(1 for o in objs if any(abs(v) > 1e-4 for v in o.rotation_euler)),
    negative_scale_objects=[LBL[n] for n, i in info.items() if i["world_det"] < 0],
    negative_signed_volume_meshes=neg_vol,
    animation_actions=[a.name for a in bpy.data.actions],
    shared_mesh_data={safe(i["mesh_data"]): i["users_of_mesh"] for i in info.values() if i["users_of_mesh"] > 1},
)
json.dump(report, open(os.path.join(OUT, "report.json"), "w", encoding="utf-8"), indent=2, default=str)

# ---------------------------------------------------------------- report.md
ax = report["axes"]; tot = report["totals"]
md += [f"# {OPT.get('title', 'Model inspection report')}", "",
       f"- Source: `{os.path.basename(MODEL)}` ({EXT}) in the download folder (read-only)",
       f"- Blender {bpy.app.version_string}; importer: {importer}; {report['import']['result']} in {report['import']['seconds']} s", ""]
md += ["## Licence", ""]
if report["licence"] == "NOT FOUND":
    md += ["**NOT FOUND** — no licence/readme/credit file anywhere in the download.", ""]
else:
    for p, txt in report["licence"].items(): md += [f"`{p}`", "```", txt.strip(), "```", ""]
md += ["## Source files", ""] + [f"- {f} ({b // 1024} KB)" for f, b in report["source_files"].items()] + [""]
if meta:
    md += ["## File metadata", "", f"- asset: `{json.dumps(meta['asset'])}`", f"- extensionsUsed: {meta['extensionsUsed']}",
           f"- scenes: {meta['scenes']}", f"- node extras: {meta['node_extras'] or 'none'}; material extras: {meta['material_extras'] or 'none'}",
           f"- node names with lost (non-UTF-8) characters: {meta['garbled_node_names']}", f"- counts: {meta['counts']}", ""]
md += ["## Units & axes", "", f"- Scene units: {report['units']}",
       f"- Length axis **{ax['length_axis']}**, width {ax['width_axis']}, up {ax['up_axis']}",
       f"- Front faces **{ax['front_faces']}** ({ax['front_method']}); car-left is **{ax['car_left']}**",
       f"- Bounding box L x W x H: **{L:.3f} x {W:.3f} x {H:.3f} m** (shadow card excluded: {ax['ground_planes_excluded'] or 'none found'})",
       f"- bbox min {np.round(all_min, 4).tolist()} max {np.round(all_max, 4).tolist()} centre {np.round(center, 4).tolist()}",
       f"- Lowest point (tyres): z = {all_min[2]:.4f} ({'on the ground' if abs(all_min[2]) < 0.01 * H else 'NOT on z=0'}); "
       f"with shadow card: z = {amin[2]:.4f}", ""]
md += ["## Totals", "", f"- Objects {tot['objects']} {tot['by_type']}; meshes {tot['meshes']} (unique mesh data {tot['unique_mesh_datablocks']})",
       f"- Triangles **{tot['triangles']:,}** (without shadow card {tot['triangles_excluding_ground_planes']:,}); vertices {tot['vertices']:,}",
       f"- Polygons {tot['polygons']:,}, of which quads {tot['quads']:,}", ""]
md += ["## Hierarchy", "", "_scale = node scale (glTF centimetre source, root scale 0.01); `?` = character lost in the file_", "", "```"] + tree_lines + ["```", ""]
md += ["## Materials", "", "| material | users | base colour | alpha | textures |", "|---|---|---|---|---|"]
for m in mats:
    tx = "; ".join(f"{t['file']} {t['resolution'][0]}x{t['resolution'][1]} {'packed' if t['packed'] else ('ok' if t['found'] else 'MISSING')} -> {','.join(t['linked_to'])}"
                   for t in m["textures"]) or "—"
    md.append(f"| {m['name']} | {m['users']} | {m['base_color']} | {m.get('alpha')} | {tx} |")
md += ["", "### Texture files on disk", "", "| file | resolution | KB | used |", "|---|---|---|---|"]
for f, t in report["textures_on_disk"].items():
    md.append(f"| {f} | {t['resolution'][0]}x{t['resolution'][1]} | {t['bytes'] // 1024} | {t['used_by_a_material']} |")
md += ["", f"- Missing textures: {report['missing_textures'] or 'none'}; all textures are external files (none embedded)" if EXT == ".gltf" else "", ""]
md += ["## Part detection (labels = nearest named node; confirm against 06_parts_id.png)", ""]
for k, v in parts.items():
    md.append(f"- **{k}** ({tris_by[k]:,} tris): " + (", ".join(v) if v else "none"))
md += ["", "- Wheels per corner: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in report["part_detection"]["wheels_per_corner"].items()),
       "", "### Pivot empties (rest-pose pivots)", ""] + \
      [f"- {p['name']}: t={p['t']:+.3f} s={p['s']:+.3f} h={p['h']:.3f} ({p['children']} children)" for p in pivots] + [""]
md += ["## Brand check", "", f"- Object names: {brand['objects'] or 'none'}", f"- Materials: {brand['materials'] or 'none'}",
       f"- Texture files: {brand['texture_files'] or 'none'}", "- Logo/plate meshes:"] + \
      [f"  - {b['label']} t={b['t']:+.2f} s={b['s']:+.2f} h={b['h']:.2f} size={b['size_mm']} mm tris={b['tris']} mats={b['materials']}" for b in brand["logo_meshes"]] + \
      ["- Small meshes in badge zones:"] + [f"  - {s['label']} — {s['zone']} size={s['size_mm']} mm mats={s['materials']}" for s in small] + [""]
md += ["## Provenance signals (automatic)", ""] + [f"- **{k}**: {v or 'none'}" for k, v in prov.items()] + \
      [f"- mesh stats: {report['provenance_mesh_stats']}", ""]
u = report["underside"]
md += ["## Underside", "", f"- {u['rays']} upward rays ({u['grid']}): **{u['hit_pct']}%** hit; first hit faces down on {u['first_hit_faces_down_pct']}%.",
       f"- {u['note']}", ""]
od = report["oddities"]
md += ["## Oddities", "", "_negative signed volume only matters for closed meshes; open shells show it without being inverted._", ""] + \
      [f"- **{k}**: {v if v else 'none'}" for k, v in od.items()] + [""]
open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(md))
print("INSPECT_DONE", json.dumps({"tris": tot["triangles"], "L": round(L, 3), "W": round(W, 3), "H": round(H, 3),
                                  "front": ax["front_faces"], "left": ax["car_left"]}))
