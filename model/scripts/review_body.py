"""Stage review: validate model/build/ev_body.blend against spec/reference.json and render.

Run: blender.exe -b --factory-startup --python model/scripts/review_body.py
Outputs: model/review/<REVIEW_STAGE, default 2.1e>/report.md + PNG renders (review/ is git-ignored).
"""
import bpy, bmesh, json, math, os
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
REF = json.load(open(os.path.join(MODEL, "spec", "reference.json"), encoding="utf-8"))
ST = json.load(open(os.path.join(MODEL, "spec", "style.json"), encoding="utf-8"))
INFO = json.load(open(os.path.join(MODEL, "build", "build_info.json"), encoding="utf-8"))
STAGE = os.environ.get("REVIEW_STAGE", "2.1e")
PREV = os.environ.get("REVIEW_PREV", "2.1d")
OUT = os.path.join(MODEL, "review", STAGE)
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=os.path.join(MODEL, "build", "ev_body.blend"))
scene = bpy.context.scene
OBJ = bpy.data.objects
REP = []


def car_to_blender(x, d, z):
    return Vector((-x, d - 2.0, z))


def to_car(v):
    return (-v[0], v[1] + 2.0, v[2])


def srgb_to_lin(h):
    h = h.lstrip("#")
    return [((int(h[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 if int(h[i:i + 2], 16) / 255 > 0.04045
            else int(h[i:i + 2], 16) / 255 / 12.92 for i in (0, 2, 4)]


def world_verts(ob):
    M = ob.matrix_world
    return np.array([tuple(M @ v.co) for v in ob.data.vertices]).reshape(-1, 3)


def world_bvh(obs):
    V, F = [], []
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in obs:
        M = ob.matrix_world
        o = len(V)
        V += [M @ v.co for v in ob.data.vertices]
        F += [tuple(i + o for i in p.vertices) for p in ob.data.polygons]
    return BVHTree.FromPolygons(V, F)


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons) if ob.type == "MESH" else 0


meshes = [o for o in OBJ if o.type == "MESH"]
WHEEL_PARTS = [o for o in meshes if o.name.split("_")[0] in ("tyre", "rim", "disc", "caliper")]
TYRES = [o for o in meshes if o.name.startswith("tyre_")]
body = OBJ["body_shell"]; glass = OBJ["glass"]
frunk = OBJ["frunk_lid"]; trunk = OBJ["trunk_lid"]
STATIC = [body, glass, OBJ["lights_front"], OBJ["lights_rear"]] + ([OBJ["cabin_backdrop"]] if "cabin_backdrop" in OBJ else [])


def pct(a, b):
    return 100.0 * (a - b) / b if b else float("nan")


# ============================================================== 1) dimensions
allv = np.concatenate([world_verts(o) for o in meshes])
bv = world_verts(body)
cv = np.array([to_car(v) for v in bv])
mir = REF["overall"]["mirror_box"]
in_mirror = (cv[:, 1] > mir["d"][0] - 0.02) & (cv[:, 1] < mir["d"][1] + 0.02) & (cv[:, 2] > mir["z"][0] - 0.06)
emp = {k: OBJ["wheel_" + k].matrix_world.translation for k in ("FL", "FR", "RL", "RR")}
empc = {k: to_car(v) for k, v in emp.items()}
dims = [
    ("length", allv[:, 1].max() - allv[:, 1].min(), REF["overall"]["length"]),
    ("width excl. mirrors", 2 * np.abs(cv[~in_mirror, 0]).max(), REF["overall"]["width_body_excl_mirrors"]),
    ("width incl. mirrors", allv[:, 0].max() - allv[:, 0].min(), REF["overall"]["width_incl_mirrors"]),
    ("height", allv[:, 2].max(), REF["overall"]["height"]),
    ("wheelbase", (empc["RL"][1] + empc["RR"][1] - empc["FL"][1] - empc["FR"][1]) / 2, REF["chassis"]["wheelbase"]),
    ("front track", empc["FR"][0] - empc["FL"][0], REF["chassis"]["front_track"]),
    ("rear track", empc["RR"][0] - empc["RL"][0], REF["chassis"]["rear_track"]),
    ("front overhang", (empc["FL"][1] + empc["FR"][1]) / 2 - (allv[:, 1].min() + 2.0), REF["chassis"]["front_overhang"]),
    ("rear overhang", (allv[:, 1].max() + 2.0) - (empc["RL"][1] + empc["RR"][1]) / 2, REF["chassis"]["rear_overhang"]),
    ("axle height", np.mean([v[2] for v in empc.values()]), REF["chassis"]["axle_height"]),
    ("ground clearance (body)", bv[:, 2].min(), REF["ground_clearance"]["value"]),
]
for k in ("FL", "RL"):
    tv = world_verts(OBJ["tyre_" + k]); c = emp[k]
    r = np.sqrt((tv[:, 1] - c[1]) ** 2 + (tv[:, 2] - c[2]) ** 2).max()
    dims.append((f"tyre radius {k}", r, REF["wheels"][k]["tyre_radius"]))
    dims.append((f"tyre width {k}", tv[:, 0].max() - tv[:, 0].min(), REF["wheels"][k]["tyre_width"]))
    rv = world_verts(OBJ["rim_" + k])
    dims.append((f"rim radius {k}", np.sqrt((rv[:, 1] - c[1]) ** 2 + (rv[:, 2] - c[2]) ** 2).max(), REF["wheels"][k]["rim_radius"]))
REP.append("## 1. Dimensions vs reference.json (flag = |diff| > 2%)\n")
REP.append("| item | built | reference | diff % | flag |\n|---|---|---|---|---|")
DIM_ROWS = []
for n, a, b in dims:
    f = "**FLAG**" if abs(pct(a, b)) > 2 else ""
    DIM_ROWS.append((n, a, b, pct(a, b), f))
    REP.append(f"| {n} | {a:.4f} | {b:.4f} | {pct(a, b):+.2f} | {f} |")
REP.append("\nWheel centres (car frame x, d, z):\n")
for k in ("FL", "FR", "RL", "RR"):
    REP.append(f"- {k}: built ({empc[k][0]:.4f}, {empc[k][1]:.4f}, {empc[k][2]:.4f}) vs ref {REF['wheels'][k]['centre']}")

# ============================================================== 2) profile deviation at the 80 stations
closed = world_bvh([body, glass, frunk, trunk])
sil = REF["silhouettes"]
fo = INFO["floor_open_d"]
rows, dt, db, dw = [], [], [], []
for s, pw in zip(sil["side_profile_centreline"], sil["plan_half_width_body"]):
    d = s["d"]
    ht = closed.ray_cast(car_to_blender(0, d, 5), Vector((0, 0, -1)))[0]
    hb = closed.ray_cast(car_to_blender(0, d, -1), Vector((0, 0, 1)))[0]
    sl = (np.abs(cv[:, 1] - d) < 0.0125) & ~in_mirror
    hw = np.abs(cv[sl, 0]).max() if sl.any() else None
    zt = ht.z if ht else None
    zb = hb.z if (hb and not (fo[0] < d < fo[1])) else None
    e_t = (zt - s["top_z"]) if (zt is not None and s["top_z"] is not None) else None
    e_b = (zb - s["bottom_z"]) if (zb is not None and s["bottom_z"] is not None) else None
    e_w = (hw - pw["max_half_width"]) if (hw is not None and pw["max_half_width"] is not None) else None
    rows.append((d, zt, s["top_z"], e_t, zb, s["bottom_z"], e_b, hw, pw["max_half_width"], e_w))
    if e_t is not None: dt.append(abs(e_t))
    if e_b is not None: db.append(abs(e_b))
    if e_w is not None: dw.append(abs(e_w))
alle = dt + db + dw
PROF = dict(top=(np.mean(dt), np.max(dt)), bottom=(np.mean(db), np.max(db)), half_width=(np.mean(dw), np.max(dw)),
            all=(np.mean(alle), np.max(alle)))
REP.append("\n## 2. Profile deviation at the 80 reference stations (target mean < 0.02, max < 0.05)\n")
REP.append("| curve | mean |dev| | max |dev| | at d | pass |\n|---|---|---|---|---|")
for nm, col in (("top (x=0)", 3), ("bottom (x=0, open-floor stations excluded)", 6), ("plan half-width", 9)):
    ev = [(abs(r[col]), r[0]) for r in rows if r[col] is not None]
    m, (mx, dmx) = np.mean([e for e, _ in ev]), max(ev)
    REP.append(f"| {nm} | {m:.4f} | {mx:.4f} | {dmx:.3f} | {'yes' if m < 0.02 and mx < 0.05 else '**NO**'} |")
REP.append(f"| all three combined | {PROF['all'][0]:.4f} | {PROF['all'][1]:.4f} | | {'yes' if PROF['all'][0] < 0.02 and PROF['all'][1] < 0.05 else '**NO**'} |")
worst = sorted([r for r in rows], key=lambda r: -max(abs(r[3] or 0), abs(r[6] or 0), abs(r[9] or 0)))[:8]
REP.append("\nWorst stations (d: top built/ref, bottom built/ref, half-width built/ref):\n")
for r in worst:
    f = lambda v: "—" if v is None else f"{v:.3f}"
    REP.append(f"- d {r[0]:.3f}: top {f(r[1])}/{f(r[2])}, bottom {f(r[4])}/{f(r[5])}, hw {f(r[7])}/{f(r[8])}")

# ============================================================== 3) lid sweeps
def sweep(lid, max_deg, others):
    out = []
    base = lid.rotation_euler.copy()
    moving = [lid] + [c for c in lid.children if c.type == "MESH"]
    for deg in range(0, max_deg + 1, 5):
        lid.rotation_euler = (math.radians(deg), base[1], base[2])
        bpy.context.view_layer.update()
        tm = world_bvh(moving)
        hits = {}
        for o in others:
            n = len(tm.overlap(world_bvh([o])))
            if n:
                hits[o.name] = n
        out.append((deg, hits))
    lid.rotation_euler = base
    bpy.context.view_layer.update()
    return out


SW_F = sweep(frunk, ST["frunk"]["test_angle_deg"], STATIC + [trunk])
SW_T = sweep(trunk, ST["trunk"]["test_angle_deg"], STATIC + [frunk])
REP.append("\n## 3. Lid sweeps (5° steps, triangle-overlap test against body, glass, lights and the other lid)\n")
for nm, sw in (("frunk_lid 0→55°", SW_F), ("trunk_lid 0→60°", SW_T)):
    bad = [(d, h) for d, h in sw if h]
    REP.append(f"- {nm}: " + ("**no intersections at any step**" if not bad else "INTERSECTIONS: " + "; ".join(f"{d}°: {h}" for d, h in bad)))
glass_hits_t = [d for d, h in SW_T if "glass" in h]
REP.append(f"- trunk lid vs glass specifically: {'none 0–60°' if not glass_hits_t else glass_hits_t}")

# ============================================================== 4) ground contact / clearance
REP.append("\n## 4. Ground contact and clearance line\n")
clr = REF["ground_clearance"]["value"]
for t in TYRES:
    z = world_verts(t)[:, 2].min()
    REP.append(f"- {t.name}: lowest z = {z:+.4f} ({'touches Z=0 within ±0.002' if abs(z) <= 0.002 else '**OUT OF TOLERANCE**'})")
below = []
for o in meshes:
    if o in TYRES:
        continue
    z = world_verts(o)[:, 2].min()
    if z < clr:
        below.append((o.name, z))
wheel_below = [b for b in below if b[0].split("_")[0] in ("rim", "disc", "caliper")]
other_below = [b for b in below if b not in wheel_below]
REP.append(f"- below the clearance line z = {clr:.3f}: " + ("nothing except the tyres" if not other_below else "**" + str(other_below) + "**"))
REP.append(f"- (rims/discs/calipers sit inside the tyres and naturally dip below that line: "
           + ", ".join(f"{n} {z:.3f}" for n, z in wheel_below) + ")")
REP.append(f"- lowest body_shell point z = {bv[:, 2].min():.4f}")

# ============================================================== 5) render setup
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
ONLY = [n for n in os.environ.get("REVIEW_ONLY", "").split(",") if n]
try: scene.eevee.taa_render_samples = int(os.environ.get("REVIEW_SAMPLES", "64"))
except Exception: pass
for attr, val in (("use_shadows", True), ("use_raytracing", True),
                  ("shadow_pool_size", ST.get("review", {}).get("shadow_pool", "512"))):
    try: setattr(scene.eevee, attr, val)
    except Exception: pass
BG = srgb_to_lin("#F5F5F3")
w = bpy.data.worlds.new("studio"); scene.world = w; w.use_nodes = True
nt = w.node_tree; nt.nodes.clear()
lp = nt.nodes.new("ShaderNodeLightPath")
RV = ST.get("review", {})
b_env = nt.nodes.new("ShaderNodeBackground"); b_env.inputs[0].default_value = (*BG, 1); b_env.inputs[1].default_value = RV.get("env_strength", 0.22)
b_cam = nt.nodes.new("ShaderNodeBackground"); b_cam.inputs[0].default_value = (*BG, 1); b_cam.inputs[1].default_value = 1.0
mix = nt.nodes.new("ShaderNodeMixShader"); outw = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
nt.links.new(b_env.outputs[0], mix.inputs[1]); nt.links.new(b_cam.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], outw.inputs[0])


def area(name, loc, energy, size):
    L = bpy.data.lights.new(name, "AREA"); L.energy = energy; L.size = size
    # explicit light reach: EEVEE otherwise derives a cut-off radius from light_threshold and culls the light
    # per screen tile at that radius -> the blocky stair-step patches seen in the 2.1b renders
    L.use_custom_distance = True; L.cutoff_distance = RV.get("light_cutoff_distance", 40.0)
    o = bpy.data.objects.new(name, L); scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector((0, 0, 0.5)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


LE = RV.get("lights", {"key": 120, "fill": 45, "top": 60, "rim": 35})
area("key", (4, -3, 6), LE["key"], 5)
area("fill", (-5, 2, 4), LE["fill"], 6)
area("top", (0, 0, 7), LE["top"], 7)
area("rim", (0, 6, 3), LE["rim"], 4)

# ground: exactly background colour, darkened only by ambient occlusion (contact shadow)
gm = bpy.data.materials.new("ground_ao"); gm.use_nodes = True
gnt = gm.node_tree; gnt.nodes.clear()
ao = gnt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.5; ao.samples = 16
mr = gnt.nodes.new("ShaderNodeMapRange"); mr.inputs[3].default_value = 0.55; mr.inputs[4].default_value = 1.0
mul = gnt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
mul.inputs[0].default_value = 1.0
mul.inputs[6].default_value = (*BG, 1)
em = gnt.nodes.new("ShaderNodeEmission"); go = gnt.nodes.new("ShaderNodeOutputMaterial")
gnt.links.new(ao.outputs["AO"], mr.inputs[0])
gnt.links.new(mr.outputs[0], mul.inputs[7])
gnt.links.new(mul.outputs[2], em.inputs[0]); gnt.links.new(em.outputs[0], go.inputs[0])
bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
ground = bpy.context.active_object; ground.name = "ground"; ground.data.materials.append(gm)
cam_data = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam); scene.camera = cam


def frame(direction, lens=50, target=None, margin=1.12, ortho=False, objs=None):
    objs = objs or [o for o in meshes if o.visible_get()]
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    tgt = target or sum(pts, Vector()) / len(pts)
    dv = Vector(direction).normalized()
    cam_data.type = "ORTHO" if ortho else "PERSP"
    cam_data.lens = lens; cam_data.sensor_width = 36; cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_end = 200
    dist = 8.0
    for _ in range(8):
        cam.location = tgt + dv * dist
        cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        if ortho:
            cam_data.ortho_scale = 6
            bpy.context.view_layer.update()
        uv = np.array([tuple(world_to_camera_view(scene, cam, p))[:2] for p in pts])
        ext = max(np.abs(uv[:, 0] - 0.5).max() / 0.5, np.abs(uv[:, 1] - 0.5).max() / 0.5) * margin
        if ortho:
            cam_data.ortho_scale = 6 * ext
            break
        dist *= ext
    bpy.context.view_layer.update()


def render(name):
    if ONLY and not any(name.startswith(o) for o in ONLY):
        return os.path.join(OUT, name + ".png")
    scene.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath


def deg_dir(az, el):
    """direction from target to camera; az measured from the car's front (Blender -Y), positive toward
    Blender +X (= car LEFT); el above horizontal"""
    a, e = math.radians(az), math.radians(el)
    return (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))


frame(deg_dir(40, 18), 50); render("01_front34")
frame(deg_dir(90, 0), 50); render("02_side")
frame(deg_dir(140, 18), 50); render("03_rear34")          # car-left rear quarter = charge-port side
frame((0, 0, 1), 50); render("04_top")
frunk.rotation_euler.x = math.radians(ST["frunk"]["test_angle_deg"])
trunk.rotation_euler.x = math.radians(ST["trunk"]["test_angle_deg"])
bpy.context.view_layer.update()
frame(deg_dir(55, 38), 50); render("05_lids_open")
frunk.rotation_euler.x = 0; trunk.rotation_euler.x = 0; bpy.context.view_layer.update()
fl = OBJ["wheel_FL"].matrix_world.translation
frame(deg_dir(80, 6), 50, target=fl, objs=[OBJ["tyre_FL"]], margin=1.6); render("06_wheel_closeup")
# 3/4 front-high close-up of the car-left A-pillar foot: windscreen base, bonnet rear edge, cowl, mirror
cam_data.type = "PERSP"; cam_data.lens = 50
_tg = Vector((0.70, 0.88 - 2.0, 0.74)); _dv = Vector((1, -1, 0.9)).normalized()
cam.location = _tg + _dv * 1.3; cam.rotation_euler = (-_dv).to_track_quat("-Z", "Y").to_euler()
bpy.context.view_layer.update(); render("11_cowl_closeup")

# ---------------- charge-port side check: camera directly behind the car
mk = OBJ["charge_port"]
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=mk.matrix_world.translation)
dot = bpy.context.active_object; dot.name = "_port_dot"
dm = bpy.data.materials.new("_dot"); dm.use_nodes = True
pb = next(n for n in dm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
pb.inputs["Base Color"].default_value = (0.9, 0.05, 0.02, 1); pb.inputs["Emission Color"].default_value = (0.9, 0.05, 0.02, 1)
pb.inputs["Emission Strength"].default_value = 3
dot.data.materials.append(dm)
frame((0, 1, 0.12), 50)
uvm = world_to_camera_view(scene, cam, mk.matrix_world.translation)
port_side = "LEFT" if uvm.x < 0.5 else "RIGHT"
render("09_rear_port_check")
bpy.data.objects.remove(dot)
mkc = to_car(mk.matrix_world.translation)
nrm = mk.matrix_world.to_3x3() @ Vector((0, 0, 1))
REP.append("\n## 5. Charge-port side check\n")
REP.append(f"- marker `charge_port` at car frame ({mkc[0]:.4f}, {mkc[1]:.4f}, {mkc[2]:.4f}); spec ({ST['charge_port']['x']}, {ST['charge_port']['d']}, {ST['charge_port']['z']})")
REP.append(f"- local +Z (world) = ({nrm.x:.3f}, {nrm.y:.3f}, {nrm.z:.3f}) — outward normal, car frame x component {-nrm.x:+.3f} (negative = pointing out of the car's left side)")
REP.append(f"- rendered from directly behind (`09_rear_port_check.png`, red dot = marker): screen u = {uvm.x:.3f} → the marker is on the **viewer's {port_side}**, "
           f"which {'matches' if port_side == 'LEFT' else 'DOES NOT match'} car-left (from behind, the car's left is the viewer's left).")
REP.append(f"- door outline centre z = {INFO['charge_port']['door_centre_z']:.4f} (lowered from 0.732 so the outline stays below the 0.760 beltline; marker point unchanged)")

# ---------------- 07 overlay: side silhouette + reference outline drawn from the numbers only
sil_m = bpy.data.materials.new("_sil"); sil_m.use_nodes = True
snt = sil_m.node_tree; snt.nodes.clear()
se = snt.nodes.new("ShaderNodeEmission"); se.inputs[0].default_value = (0.35, 0.37, 0.40, 1)
so = snt.nodes.new("ShaderNodeOutputMaterial"); snt.links.new(se.outputs[0], so.inputs[0])
ground.hide_render = True
scene.view_layers[0].material_override = sil_m
frame((1, 0, 0), ortho=True, margin=1.08)
p7 = render("07_overlay_side")
scene.view_layers[0].material_override = None
ground.hide_render = False
if not os.path.exists(p7):
    bpy.ops.render.render(write_still=False); bpy.data.images["Render Result"].save_render(p7)
img = bpy.data.images.load(p7)
Wd, Ht = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(Ht, Wd, 4)


def to_px(x, d, z):
    uv = world_to_camera_view(scene, cam, car_to_blender(x, d, z))
    return uv.x * Wd, uv.y * Ht


def draw_poly(pts, colr, th=2):
    for (d0, z0), (d1, z1) in zip(pts[:-1], pts[1:]):
        if None in (z0, z1):
            continue
        a, b = np.array(to_px(0, d0, z0)), np.array(to_px(0, d1, z1))
        n = int(np.linalg.norm(b - a)) + 2
        for t in np.linspace(0, 1, n):
            u, v = a + (b - a) * t
            px[max(int(v) - th, 0):int(v) + th, max(int(u) - th, 0):int(u) + th] = colr


RED = (0.85, 0.08, 0.05, 1)
ctr = sil["side_profile_centreline"]
draw_poly([(s["d"], s["top_z"]) for s in ctr], RED)
draw_poly([(s["d"], s["bottom_z"]) for s in ctr], RED)
for k in ("FL", "RL"):
    c = REF["wheels"][k]["centre"]; r = REF["wheels"][k]["tyre_radius"]
    draw_poly([(c[1] + r * math.cos(a), c[2] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 90)], (0.1, 0.35, 0.9, 1), 1)
for nm, p in REF["side_profile_points"].items():
    if isinstance(p, dict) and "d" in p:
        u, v = to_px(0, p["d"], p["z"]); px[int(v) - 5:int(v) + 5, int(u) - 5:int(u) + 5] = (0.95, 0.6, 0.0, 1)
img.pixels.foreach_set(px.ravel()); img.filepath_raw = p7; img.file_format = "PNG"; img.save()

# ---------------- 08 x-ray: glass + body at 35% alpha
XA = ST["materials"]["glass"].get("xray_alpha", 0.35)
for o in [body, glass, frunk, trunk] + ([OBJ["cabin_backdrop"]] if "cabin_backdrop" in OBJ else []):
    for m in o.data.materials:
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b:
            b.inputs["Alpha"].default_value = XA
            try: m.surface_render_method = "BLENDED"
            except Exception: pass
frame(deg_dir(60, 25), 50); render("08_xray_test")

# ---------------- 10 compare: previous stage (left) vs this stage (right), front34 / rear34 / straight rear
def load_px(path):
    im = bpy.data.images.load(path, check_existing=False)
    w_, h_ = im.size
    a = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, 4)
    bpy.data.images.remove(im)
    return a


CMP = [n for n in ("01_front34", "02_side", "03_rear34", "09_rear_port_check")]
prev_dir = os.path.join(MODEL, "review", PREV)
if all(os.path.exists(os.path.join(prev_dir, n + ".png")) and os.path.exists(os.path.join(OUT, n + ".png")) for n in CMP):
    tiles = [[load_px(os.path.join(d_, n + ".png"))[::2, ::2] for d_ in (prev_dir, OUT)] for n in CMP]
    th, tw = tiles[0][0].shape[:2]
    canvas = np.ones((th * len(CMP), tw * 2 + 8, 4), dtype=np.float32)
    canvas[..., :3] = 0.2
    for r_, (a_, b_) in enumerate(tiles):                    # image rows are bottom-up in Blender
        y0 = (len(CMP) - 1 - r_) * th
        canvas[y0:y0 + th, :tw] = a_; canvas[y0:y0 + th, tw + 8:] = b_
    cim = bpy.data.images.new("_cmp", tw * 2 + 8, th * len(CMP), alpha=True)
    cim.pixels.foreach_set(canvas.ravel()); cim.filepath_raw = os.path.join(OUT, "10_compare.png"); cim.file_format = "PNG"; cim.save()
    REP_CMP = f"10_compare: left = {PREV}, right = {STAGE}; rows = front34, side, rear34, straight rear"
else:
    REP_CMP = "10_compare: skipped (previous renders missing)"

# ============================================================== 6) brand check, triangles, materials
bc = os.path.join(MODEL, "..", ".brandcheck")
words = ["logo", "badge", "emblem", "wordmark", "decal"] + ([l.strip().lower() for l in open(bc, encoding="utf-8") if l.strip()] if os.path.exists(bc) else [])
names = [o.name for o in OBJ] + [m.name for m in bpy.data.materials] + [m.name for m in bpy.data.meshes] + \
        [c.name for c in bpy.data.collections] + [f"{k}={o[k]}" for o in OBJ for k in o.keys()]
brand_hits = [n for n in names if any(wd in n.lower() for wd in words)]
REP.append("\n## 6. Brand check\n")
REP.append(f"- scanned {len(names)} object/mesh/material/collection names and custom properties against {len(words)} keywords (logo/badge/emblem/wordmark/decal + the local brand list): "
           + ("**no hits**" if not brand_hits else f"HITS: {brand_hits}"))
REP.append("- geometry is generated only from numeric stations; no logos, badges, wordmarks, text or imported meshes; rims are a generic 10-spoke with a plain flat centre cap; the port door has no logo or light.")

REP.append("\n## 7. Triangle counts and materials\n")
REP.append("| object | tris | materials |\n|---|---|---|")
tot = 0; wtot = 0
for o in sorted(meshes, key=lambda o: o.name):
    if o.name == "ground":
        continue
    t = tris(o); tot += t
    if o in WHEEL_PARTS: wtot += t
    REP.append(f"| {o.name} | {t} | {', '.join(m.name for m in o.data.materials if m)} |")
B = ST["triangle_budgets"]
REP.append(f"\n- body_shell {tris(body)} / {B['body_shell']} → {'OK' if tris(body) <= B['body_shell'] else '**OVER**'}")
REP.append(f"- wheels total {wtot} / {B['wheels_total']} → {'OK' if wtot <= B['wheels_total'] else '**OVER**'}")
REP.append(f"- stage total {tot} / {B['stage_total']} → {'OK' if tot <= B['stage_total'] else '**OVER**'}")
REP.append("- materials: " + ", ".join(f"{k} {v['color']}" for k, v in ST["materials"].items()))
REP.append("- caliper custom property `rotate`: " + ", ".join(f"{o.name}={o.get('rotate')}" for o in meshes if o.name.startswith("caliper_")))
REP.append("- collections: " + "; ".join(f"{c.name}: {len(c.all_objects)} objects" for c in bpy.data.collections if c.name in ("EXTERIOR", "MARKERS")))

# ============================================================== 7) hole / cavity data for Stage 2.2
def fmt_poly(P, step=4):
    return "[" + ", ".join(f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})" for p in P[::step]) + "]"


# open floor bounds from the body's boundary edges low in the cabin
bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(body.matrix_world)
fl_pts = []
for e in bm.edges:
    if e.is_boundary:
        for v in e.verts:
            c = to_car(v.co)
            if c[2] < 0.3 and fo[0] - 0.01 <= c[1] <= fo[1] + 0.01:
                fl_pts.append(c)
bm.free()
fl_pts = np.array(fl_pts)
REP.append("\n## 8. Hole and cavity data for Stage 2.2 (car frame: x right+, d back from nose, z up)\n")
fr, tr = INFO["frunk"], INFO["trunk"]
REP.append(f"### Frunk\n- hole: |x| ≤ {fr['hole_x']}, d {fr['hole_d'][0]:.3f} → {fr['hole_d'][1]:.3f} (follows the bonnet top; lip depth {ST['panels']['lip_depth']}, open)")
REP.append(f"- lid: rear (hinge) edge d {fr['lid_rear_d']:.3f}, front edge d {fr['lid_front_d_at_x0']:.3f} at x=0; hinge point {tuple(round(v, 4) for v in fr['hinge'])}, axis = car x")
REP.append(f"- hole polygon (every 4th of {len(fr['hole_poly'])} pts): {fmt_poly(fr['hole_poly'])}")
REP.append(f"- lid outline (every 4th of {len(fr['lid_poly'])} pts): {fmt_poly(fr['lid_poly'])}")
REP.append(f"\n### Trunk\n- hole: top edge just behind the rear-glass base, wraps over the deck edge, down the tail to z ≈ {min(p[2] for p in tr['hole_poly']):.3f}; "
           f"half-width per row {min(tr['hole_xlim']):.3f} … {max(tr['hole_xlim']):.3f} (= min(0.594, body hw − 0.04))")
REP.append(f"- hole d range {min(p[1] for p in tr['hole_poly']):.3f} … {max(p[1] for p in tr['hole_poly']):.3f}, z range {min(p[2] for p in tr['hole_poly']):.3f} … {max(p[2] for p in tr['hole_poly']):.3f}")
REP.append(f"- hinge point {tuple(round(v, 4) for v in tr['hinge'])}, axis = car x")
REP.append(f"- hole polygon (every 4th of {len(tr['hole_poly'])} pts): {fmt_poly(tr['hole_poly'])}")
REP.append(f"- lid outline (every 4th of {len(tr['lid_poly'])} pts): {fmt_poly(tr['lid_poly'])}")
IS = REF["internal_space"]
REP.append("\n### Cavity boxes (from reference.json)\n")
ub, ubk = IS["under_bonnet_free_box"], IS["under_boot_free_box"]
for nm, bx in (("under-bonnet slab", ub), ("under-bonnet deep well", ub["deep_well"]), ("under-boot slab", ubk), ("under-boot deep well", ubk["deep_well"])):
    REP.append(f"- {nm}: x {bx['x']}, d {bx['d']}, z {bx['z']}")
REP.append(f"\n### Open floor\n- d {fo[0]:.3f} → {fo[1]:.3f} (between the arches, {ST['body']['floor_opening_margin_to_arch']} margin), |x| ≤ {ST['body']['floor_opening_width_ratio']} × local half-width"
           + (f"; measured boundary |x| {np.abs(fl_pts[:, 0]).min():.3f} … {np.abs(fl_pts[:, 0]).max():.3f}, z {fl_pts[:, 2].min():.3f} … {fl_pts[:, 2].max():.3f}" if len(fl_pts) else ""))
REP.append("- full-resolution polygons are in `model/build/build_info.json`")

REP.append("\n## 9. Deviations from the given numbers and approximations\n")
BSx = ST["body"]; SSx = BSx["section_shape"]; SLx = BSx["shoulder_line"]
REP += [
    f"- frunk hole rear edge d {fr['hole_d'][1]:.3f} (spec: windscreen base 0.839): lid rear/hinge {fr['lid_rear_d']:.3f} and recess {fr['recess_rear_d']:.3f} sit 0.003 ahead of the glass, the hole is a 0.02 overlap inside the lid.",
    f"- trunk hole top edge starts just behind the rear-glass base (lid/hinge {tr['hinge'][1]:.3f}, hole {min(p[1] for p in tr['hole_poly']):.3f} vs spec 3.694) for the same glass clearance; the hinge sits on the lid's front edge at z {tr['hinge'][2]:.3f}.",
    "- cowl: the reference dips to z 0.703 at the windscreen base (glass tucked under the bonnet); the body here meets the glass at the bonnet line (~0.745-0.77), so top-profile deviation peaks there.",
    f"- subdivision: 0 levels; the loft is generated directly at final density ({INFO['stations']} stations x {INFO['ring_vertices']} ring verts) so the cabin opening and glass base stay vertex-exact.",
    f"- section shape (style choice, not in the spec): superellipse upper {SSx['upper']} / lower {SSx['lower']} (flatter, more vertical sides), nose lower {SSx['nose_lower']}, tail upper {SSx['tail_upper']} / lower {SSx['tail_lower']}; lower-half tuck nose {SSx['lower_tuck']['nose']} / tail {SSx['lower_tuck']['tail']} (zero at the widest point, so plan half-widths are unchanged).",
    f"- shoulder feature line {SLx['z_below_belt']} below the {ST['greenhouse']['beltline_z']} beltline: the section above it is inset by {SLx['inset']} (soft step over {SLx['blend']}); the glass base follows it, so the shoulder at the beltline is ~{SLx['inset']} narrower than the pure superellipse.",
    f"- canopy shape uses extra style parameters not in the spec: canopy exponent {ST['greenhouse']['canopy_exponent']}, tumblehome {ST['greenhouse']['tumblehome']}; roof rails at {int(ST['greenhouse']['rail_height_fraction'] * 100)}% canopy height; pillar band = one eased A-pillar -> roof-rail curve per side sampled on the glass, running on along the rail to the rear-glass base (+ B-pillar band).",
    f"- saloon greenhouse: the canopy is resampled per row into lower paint | side window | upper paint | roof glass segments on one surface, so glass and body-colour parts share exact borders (no overlay, no z-fighting). Side window ends at d {ST['greenhouse']['sail']['window_end_d']} (rounded rear corners: upper r {ST['greenhouse']['sail']['upper_corner_radius']}, lower r {ST['greenhouse']['sail']['lower_corner_radius']}); behind it the side of the canopy is a body-colour sail / C-pillar down to the rear deck. Ahead of the A-pillar foot the canopy below the beltline (cowl wedge) is body colour on the same surface. The rear window = canopy between the rails, unchanged; silhouette unchanged (same surface).",
    f"- cowl / A-pillar junction (2.1e): the windscreen lower edge is one smooth symmetric curve (arch {ST['greenhouse']['cowl']['arch']}, soft radius into each A-pillar foot from {ST['greenhouse']['cowl']['corner_start']} of the half-width); glass and paint are split along exact edge loops on that curve (cowl rows bent to follow it), not along grid rows. The cowl strip is welded to the bonnet/fender edge (two-way seam weld, tolerance {ST['greenhouse']['cowl']['weld_tolerance']}) and relaxed locally at the A-pillar foot, so normals are continuous; the A-pillar foot row is an integer canopy row so the weld is exact. Pillar bands taper over {ST['greenhouse']['pillar_end_taper_rows']} rows at both ends. frunk_lid rear corners rounded r {ST['frunk']['rear_corner_radius']} (recess and hole share the corner centre, gap stays {ST['panels']['panel_gap']}).",
    f"- lower bands (trim_dark, part of body_shell): front intake z {ST['body']['lower_bands']['front']['z']} up to d {ST['body']['lower_bands']['front']['max_d']}; rear diffuser z {ST['body']['lower_bands']['rear']['z']} from d {ST['body']['lower_bands']['rear']['min_d']} (asked: ~0.17-0.25 — the tail underside rises to z 0.19-0.29 over its last 0.1, so the band sits on the lowest part of the rear face). Edges are exact plane cuts; band recessed {ST['body']['lower_bands']['inset']} with short dark walls.",
    "- mirrors are a separate object `mirrors` that does not cast shadows (cast_shadow false in style.json; custom prop on the object): the 2.1c 'crease' under the stalk was the mirror's own soft shadow on the door, not a normals problem.",
    f"- wheel-well liners only where the skin faces sideways (|n.x| >= {ST['arches'].get('well_min_side_normal')}), outer edge {ST['arches'].get('well_outer_inset')} inside the skin, so no liner edge pokes out at the lower front of the arches.",
    "- front tyre radius 0.289 instead of 0.284 (+1.75%) so the tyre touches Z=0 at the spec axle height 0.289; rims include a 0.004 lip (+1.8%).",
    "- width excl. mirrors vs the 1.699 reference: the body follows the 80-station plan half-widths (max 0.829 -> 1.659); the larger overall reference figure comes from parts between/outside the stations, so it was not chased.",
    "- ground clearance vs 0.118: the body underside follows the measured centreline bottom profile; the 0.118 reference value is the lowest separate underbody part, not modelled.",
    "- wheel-arch flares: the lower body side is eased out to the local plan width around the arches (not in the spec) so the arch cut keeps the measured width.",
    f"- mirrors: compact wing housing (span {ST['mirrors']['span']}, thickness {ST['mirrors']['thickness']}) on a short stalk from the door top; tip at the reference width incl. mirrors, centred in the reference mirror box (d 1.418, z 0.805); dark mirror face on the rear.",
    f"- charge-port door outline centre lowered to z {INFO['charge_port']['door_centre_z']:.3f} (marker stays at 0.732) to keep the outline below the beltline; the groove is a thin inset band, not a boolean cut. The marker empty is hide_render (never rendered); the red dot only appears in 09.",
    "- rear light strip at z 0.735 (below the 0.760 beltline) so it can wrap from the trunk lid onto the rear quarters; front strips at z 0.465.",
    f"- trunk outline: width limit Gaussian-smoothed over {ST['trunk'].get('outline_smooth_samples')} samples + softmin {ST['trunk'].get('outline_softmin')} + corner fillet r {ST['trunk'].get('corner_radius')}; the smoothing uses up to {INFO.get('trunk_outline_excess') or 0:.3f} of the {ST['trunk']['edge_margin']} edge margin at the deck-to-tail transition.",
    "- trunk/frunk recess depth 0.020 (style), lid underside clearance 0.008; lid shading keeps edges sharp only above 65 deg.",
    f"- glass at rest: #15171B, alpha {ST['materials']['glass']['alpha']} (dark, ~85% opaque); X-ray value {ST['materials']['glass'].get('xray_alpha')} kept in style.json (used for 08).",
    "- cabin_backdrop: temporary dark tub (interior_dark) inside the cabin, narrowed to clear the tyres at the arches; replaced by the real cabin in Stage 2.2. Wheel wells: dark arch band + inner wall (only behind / above the tyre).",
    f"- review lighting: area lights get an explicit {ST.get('review', {}).get('light_cutoff_distance')} m reach (the 2.1b stair-step patches were EEVEE per-tile light culling at the threshold radius, not geometry); energies lowered accordingly.",
    "- contact shadow = ground plane emitting exactly the background colour, darkened by an Ambient Occlusion node (EEVEE), not a real shadow catcher.",
]
REP.append("\n" + REP_CMP)

hdr = [f"# Stage {STAGE} review — original stylised EV body", "",
       "Built only from `model/spec/reference.json` + `model/spec/style.json`; nothing from `ref_private/` was read.", "",
       "Renders: 01_front34, 02_side, 03_rear34 (car-left / charge-port side), 04_top, 05_lids_open, 06_wheel_closeup, "
       "07_overlay_side (grey = built silhouette, red = reference top/bottom centreline, blue = reference tyres, orange = profile points), "
       "08_xray_test, 09_rear_port_check, 10_compare (left = previous stage), 11_cowl_closeup.", ""]
open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(hdr + REP) + "\n")
json.dump(dict(dims=[(n, float(a), float(b), float(p), f) for n, a, b, p, f in DIM_ROWS],
               profile={k: [float(v[0]), float(v[1])] for k, v in PROF.items()},
               sweep_frunk=SW_F, sweep_trunk=SW_T, port_side=port_side, tris_total=tot, tris_wheels=wtot,
               tris_body=tris(body), brand_hits=brand_hits),
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("REVIEW_DONE", port_side, PROF, tot)
