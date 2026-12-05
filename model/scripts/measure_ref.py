"""Stage 2.1a — measure the private reference model. READ-ONLY: nothing is saved/exported
except measurement files, SVG diagrams and silhouette renders.

Usage:
  blender.exe -b --factory-startup --python measure_ref.py -- <fbx> <out_dir>

Frames
  Blender (normalised, in memory): wheels on Z=0, length 4.0, front tip at Y=-2.0 (front = -Y),
      car centred on X/Y. glTF export (Y-up) maps this to front = +Z in Three.js.
  Car frame (all reported values):  x = right(+)/left(-) as seen by the driver,
      d = distance back from the front bumper tip (0 -> 4.0), z = up from ground.
      blender_x = -x, blender_y = d - 2.0, blender_z = z
      threejs_x = -x, threejs_y = z, threejs_z = 2.0 - d   (front = +Z, car's right = -X)
"""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
FBX, OUT = argv[0], argv[1]
os.makedirs(OUT, exist_ok=True)
R4 = lambda v: None if v is None else (round(float(v), 4) if np.isscalar(v) else [R4(a) for a in v])
notes = []  # confidence notes

# ------------------------------------------------------------------ import (same as Stage 2.0)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.fbx_import(filepath=FBX)
scene = bpy.context.scene
objs = {o.name: o for o in scene.objects}
meshes = [o for o in scene.objects if o.type == "MESH"]

def wverts(o):
    co = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    M = np.array(o.matrix_world); return co @ M[:3, :3].T + M[:3, 3]

allv = np.vstack([wverts(o) for o in meshes])
mn, mx = allv.min(0), allv.max(0)
L0 = mx[1] - mn[1]           # original length along Y (front = +Y, verified in 2.0)
S = 4.0 / L0
cx, cy, z0 = (mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]
# p' = S * Rz(180) * (p - (cx, cy, z0))
N = Matrix.Diagonal((S, S, S, 1.0)) @ Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Translation((-cx, -cy, -z0))
for o in scene.objects:
    if o.parent is None:
        o.matrix_world = N @ o.matrix_world
bpy.context.view_layer.update()

def car(o):
    """world (normalised blender) -> car frame (x right, d back from tip, z up)"""
    w = wverts(o); return np.column_stack([-w[:, 0], w[:, 1] + 2.0, w[:, 2]])

CV = {o.name: car(o) for o in meshes}
allc = np.vstack(list(CV.values()))
report = {
    "meta": {
        "importer": "bpy.ops.wm.fbx_import, defaults (Blender %s)" % bpy.app.version_string,
        "scale_factor": S, "original_length": L0,
        "original_offset_removed": [cx, cy, z0],
        "normalisation": "p_blender = S * RotZ(180deg) * (p_orig - offset): wheels on Z=0, length 4.0, front tip at Blender Y=-2.0",
        "car_frame": "x = right(+)/left(-) from the driver's seat; d = distance back from front bumper tip (0..4); z = up from ground",
        "to_blender": "bx = -x, by = d - 2.0, bz = z",
        "to_threejs": "tx = -x, ty = z, tz = 2.0 - d  (front = +Z; car's right side is -X)",
        "left_hand_drive_check": None,
    }
}

# ------------------------------------------------------------------ groups
EXT = ["body", "bodysills", "bonnet_ok", "boot", "front_bumper_ok", "rear_bumper_ok", "front_black", "black_boot",
       "glass", "windscreen_ok", "door_lf", "door_lr", "door_rf", "door_rr", "tembus_depan_ok", "tembus_belakang",
       "tembus_boot_ok", "rear_lights", "rear_lightsl", "rear_lightsr", "black.004", "hitam.004", "chrome_light",
       "back_chrome_light", "black_lights", "_satin_black_134", "aluminium_light", "rear_bumper", "light_pantulan",
       "chrome.002", "foglights_l", "foglights_r"]
EXT = [n for n in EXT if n in objs]
SHELL = ["body", "bodysills", "front_bumper_ok", "rear_bumper_ok"]
WHEELS, HUBS, SUSP = ["wheels", "wheels.001"], ["hub_lf", "hub_rf", "hub_lb", "hub_rb"], ["suspensi", "suspensi2"]
DOORS = ["door_lf", "door_lr", "door_rf", "door_rr"]
SEATS = ["Seat Leather white"]
CARPET = ["Carpet", "Carpet_Light"]
BADGES_PLATE = ["chrome_bonnet_ok", "chrome.001", "platnomor"]

body_half = max(np.abs(CV[n][:, 0]).max() for n in SHELL)

def polys_of(name, face_filter=None):
    o = objs[name]; v = CV[name]; out = []
    for p in o.data.polygons:
        idx = list(p.vertices)
        if face_filter and not face_filter(o, p, v[idx]):
            continue
        out.append(idx)
    return v, out

def not_mirror(o, p, pv):
    return not (o.name in DOORS and np.abs(pv[:, 0].mean()) > body_half + 0.002)

def bvh(names, face_filter=None):
    verts, polys, off = [], [], 0
    for n in names:
        v, ps = polys_of(n, face_filter)
        verts.extend(map(tuple, v)); polys.extend([[i + off for i in q] for q in ps]); off += len(v)
    return BVHTree.FromPolygons(verts, polys, all_triangles=False)

B_EXT = bvh(EXT)                                   # exterior incl. mirrors
B_BODY = bvh(EXT, not_mirror)                      # exterior, mirrors removed
SOLID_NAMES = [o.name for o in meshes if o.name not in BADGES_PLATE]
B_SOLID = bvh(SOLID_NAMES)                         # everything (for free-space)
B_SOLID_NOWHEEL = bvh([n for n in SOLID_NAMES if n not in WHEELS + HUBS])
SHELL_EXT = [n for n in ("body", "bodysills", "bonnet_ok", "boot", "front_bumper_ok", "rear_bumper_ok", "front_black", "glass",
                         "windscreen_ok", "door_lf", "door_lr", "door_rf", "door_rr", "black.004", "hitam.004", "black_boot") if n in objs]
B_SHELL = bvh(SHELL_EXT)                           # outer panels + floor pan only (no lamp housings / filler / suspension)
B_BOOTCAV = bvh(SHELL_EXT + ["Seat Leather white", "Leather_white"])   # + rear seat back & parcel shelf
B_SEAT = bvh(SEATS)
B_CARPET = bvh(CARPET)
UP, DOWN = Vector((0, 0, 1)), Vector((0, 0, -1))
FWD, BACK = Vector((0, -1, 0)), Vector((0, 1, 0))  # in car frame, forward = -d
RIGHT, LEFT = Vector((1, 0, 0)), Vector((-1, 0, 0))

def hit(tree, o, d, dist=20.0):
    r = tree.ray_cast(Vector(o), d, dist); return r if r[0] is not None else None

def all_hits(tree, o, d, maxd=20.0, eps=2e-4):
    o = Vector(o); out = []; tr = 0.0
    for _ in range(80):
        r = tree.ray_cast(o, d, maxd - tr)
        if r[0] is None: break
        out.append(r[0].copy()); o = r[0] + d * eps; tr += r[3] + eps
    return out

def pct(a, q): return float(np.percentile(np.array(a), q)) if len(a) else None

# ------------------------------------------------------------------ a) overall
ext_all = np.vstack([CV[n] for n in EXT])
body_pts = []
for n in EXT:
    v, ps = polys_of(n, not_mirror)
    if ps: body_pts.append(v[np.unique(np.concatenate([np.array(q) for q in ps]))])
body_pts = np.vstack(body_pts)
H = float(ext_all[:, 2].max())
mirror_pts = np.vstack([CV[n][np.abs(CV[n][:, 0]) > body_half + 0.002] for n in DOORS if (np.abs(CV[n][:, 0]) > body_half + 0.002).any()])
report["overall"] = dict(
    length=float(allc[:, 1].max() - allc[:, 1].min()), d_range=R4([allc[:, 1].min(), allc[:, 1].max()]),
    width_body_excl_mirrors=float(body_pts[:, 0].max() - body_pts[:, 0].min()),
    width_incl_mirrors=float(ext_all[:, 0].max() - ext_all[:, 0].min()),
    height=H, mirror_box=dict(x=R4([mirror_pts[:, 0].min(), mirror_pts[:, 0].max()]),
                              d=R4([mirror_pts[:, 1].min(), mirror_pts[:, 1].max()]),
                              z=R4([mirror_pts[:, 2].min(), mirror_pts[:, 2].max()])))

# ------------------------------------------------------------------ b) wheels
def mat_faces_verts(name, pred):
    o = objs[name]; v = CV[name]; idx = set()
    for p in o.data.polygons:
        m = o.material_slots[p.material_index].material if p.material_index < len(o.material_slots) else None
        if m and pred(m): idx.update(p.vertices)
    return v[sorted(idx)] if idx else np.zeros((0, 3))

def mat_uses(m, fname):
    return any(n.type == "TEX_IMAGE" and n.image and fname in n.image.name.lower() for n in (m.node_tree.nodes if m.node_tree else []))

wheels = {}
for wn in WHEELS:
    tyre = mat_faces_verts(wn, lambda m: mat_uses(m, "tyre"))
    rim = mat_faces_verts(wn, lambda m: mat_uses(m, "rims"))
    disc = mat_faces_verts(wn, lambda m: mat_uses(m, "disc"))
    for side in (-1, 1):
        t = tyre[np.sign(tyre[:, 0]) == side]
        c = np.array([(t[:, 0].min() + t[:, 0].max()) / 2, (t[:, 1].min() + t[:, 1].max()) / 2, (t[:, 2].min() + t[:, 2].max()) / 2])
        rad = lambda pts: float(np.sqrt((pts[:, 1] - c[1]) ** 2 + (pts[:, 2] - c[2]) ** 2).max()) if len(pts) else None
        r_ = rim[np.sign(rim[:, 0]) == side]; dk = disc[np.sign(disc[:, 0]) == side]
        key = ("F" if c[1] < 2.0 else "R") + ("L" if side < 0 else "R")
        wheels[key] = dict(source_mesh=wn, centre=R4(c), tyre_radius=rad(t), tyre_width=float(t[:, 0].max() - t[:, 0].min()),
                           tyre_x_inner=float(np.abs(t[:, 0]).min()), tyre_x_outer=float(np.abs(t[:, 0]).max()),
                           rim_radius=rad(r_), disc_radius=rad(dk))
for hn in HUBS:
    v = CV[hn]; c = v.mean(0)
    key = ("F" if c[1] < 2.0 else "R") + ("L" if c[0] < 0 else "R")
    wheels[key]["caliper_box"] = dict(source_mesh=hn, min=R4(v.min(0)), max=R4(v.max(0)))
fd = (wheels["FL"]["centre"][1] + wheels["FR"]["centre"][1]) / 2
rd = (wheels["RL"]["centre"][1] + wheels["RR"]["centre"][1]) / 2
report["wheels"] = wheels
report["chassis"] = dict(
    wheelbase=rd - fd, front_axle_d=fd, rear_axle_d=rd,
    front_track=wheels["FR"]["centre"][0] - wheels["FL"]["centre"][0],
    rear_track=wheels["RR"]["centre"][0] - wheels["RL"]["centre"][0],
    front_overhang=fd - float(allc[:, 1].min()), rear_overhang=float(allc[:, 1].max()) - rd,
    axle_height=float(np.mean([w["centre"][2] for w in wheels.values()])),
)
# wheel arch liner top (first solid above tyre top, wheels/hubs excluded)
for k, w in wheels.items():
    c = w["centre"]; top = c[2] + w["tyre_radius"]
    r = hit(B_SOLID_NOWHEEL, (c[0], c[1], top + 0.002), UP)
    w["arch_top_z_above_tyre"] = R4(r[0].z) if r else None

# ------------------------------------------------------------------ c) ground clearance
cands = []
for n in EXT + ["JUST_BLACK", "JUST_BLACK.001", "base", "Carpet", "black", "black.002"]:
    if n not in CV: continue
    v = CV[n]; m = (v[:, 1] > fd) & (v[:, 1] < rd)
    if m.any(): cands.append((float(v[m][:, 2].min()), n))
cands.sort()
susp_low = min(float(CV[n][(CV[n][:, 1] > fd) & (CV[n][:, 1] < rd)][:, 2].min()) for n in SUSP)
report["ground_clearance"] = dict(value=cands[0][0], lowest_object=cands[0][1], next_lowest=[(R4(a), b) for a, b in cands[1:4]],
                                  suspension_lowest_between_axles=susp_low,
                                  note="wheels, hubs and suspension meshes excluded")

# ------------------------------------------------------------------ d) side profile & key points
XS = (-0.1, -0.05, 0.0, 0.05, 0.1)
def profile_at(dv, tree=B_EXT):
    tops, bots, ntop = [], [], None
    for x in XS:
        a = hit(tree, (x, dv, H + 1), DOWN); b = hit(tree, (x, dv, -1), UP)
        if a:
            if not tops or a[0].z > max(tops): ntop = a[1]
            tops.append(a[0].z)
        if b: bots.append(b[0].z)
    return (max(tops) if tops else None, min(bots) if bots else None, ntop)

def cl(n, band=0.1):
    v = CV[n]; return v[np.abs(v[:, 0]) < band]

ws = cl("windscreen_ok"); bon = cl("bonnet_ok"); gl = cl("glass"); rb = cl("rear_bumper_ok")
ext_cl = ext_all[np.abs(ext_all[:, 0]) < 0.1]
nose = ext_cl[ext_cl[:, 1].argmin()]
bon_lead = bon[bon[:, 1].argmin()]; bon_rear = bon[bon[:, 1].argmax()]
ws_base = ws[ws[:, 2].argmin()]; ws_top = ws[ws[:, 2].argmax()]
# windscreen angle: line fit on centreline windscreen points (lower 90%)
def fit_angle(pts):
    A = np.vstack([pts[:, 1], np.ones(len(pts))]).T
    a, b = np.linalg.lstsq(A, pts[:, 2], rcond=None)[0]; return math.degrees(math.atan(abs(a))), a, b
ws_angle, _, _ = fit_angle(ws)
fine_d = np.linspace(0.002, 3.998, 800)
fine = [profile_at(dv) for dv in fine_d]
ftop = np.array([t if t is not None else np.nan for t, _, _ in fine])
fbot = np.array([b if b is not None else np.nan for _, b, _ in fine])
ip = int(np.nanargmax(ftop)); roof = (float(fine_d[ip]), float(ftop[ip]))
gl_rear = gl[gl[:, 1].argmax()]
# rear glass: glass-only top profile from roof peak to rear glass base, fit last 60%
B_GLASS = bvh(["glass"])
seg = [(dv, hit(B_GLASS, (0, dv, H + 1), DOWN)) for dv in np.linspace(roof[0], gl_rear[1], 120)]
seg = np.array([(dv, r[0].z) for dv, r in seg if r])
seg_fit = seg[int(len(seg) * 0.4):]
rg_angle = math.degrees(math.atan(abs(np.polyfit(seg_fit[:, 0], seg_fit[:, 1], 1)[0])))
slopes = np.degrees(np.arctan(np.abs(np.gradient(seg[:, 1], seg[:, 0]))))
# boot deck rear edge: walk the boot-lid top profile rearwards, last point with near-horizontal surface
B_BOOT = bvh(["boot"])
bv = cl("boot"); deck = None
for dv in np.linspace(bv[:, 1].min(), bv[:, 1].max(), 300):
    r = hit(B_BOOT, (0, dv, H + 1), DOWN)
    if r and abs(r[1].z) > math.cos(math.radians(45)): deck = (float(dv), float(r[0].z))
rb_top = rb[rb[:, 2].argmax()]
# beltline: lowest point of door glass
belt = {}
for n in DOORS:
    g = mat_faces_verts(n, lambda m: m.name.startswith("glass"))
    if len(g):
        key = ("F" if g[:, 1].mean() < 2.0 else "R") + ("L" if g[:, 0].mean() < 0 else "R")
        belt[key] = dict(source_mesh=n, z=float(g[:, 2].min()), d_range=R4([g[:, 1].min(), g[:, 1].max()]), top_z=float(g[:, 2].max()))
report["side_profile_points"] = dict(
    bumper_nose=dict(d=float(nose[1]), z=float(nose[2])),
    bonnet_leading_edge=dict(d=float(bon_lead[1]), z=float(bon_lead[2])),
    bonnet_rear_edge=dict(d=float(bon_rear[1]), z=float(bon_rear[2])),
    windscreen_base=dict(d=float(ws_base[1]), z=float(ws_base[2]), note="bonnet height at windscreen base = this z"),
    windscreen_top=dict(d=float(ws_top[1]), z=float(ws_top[2])),
    windscreen_angle_deg_from_horizontal=ws_angle,
    roof_peak=dict(d=roof[0], z=roof[1]),
    rear_glass_base=dict(d=float(gl_rear[1]), z=float(gl_rear[2])),
    rear_glass_angle_deg_from_horizontal=rg_angle,
    rear_glass_slope_range_deg=R4([slopes.min(), slopes.max()]),
    boot_deck_rear_edge=dict(d=deck[0], z=deck[1]) if deck else None,
    rear_bumper_top=dict(d=float(rb_top[1]), z=float(rb_top[2])),
    beltline=belt,
)
notes.append("Rear-glass angle: the glass roof and rear window are one continuous curved mesh; angle is a line fit over the rear 60% "
             f"between roof peak and glass base (local slope varies {slopes.min():.0f}-{slopes.max():.0f} deg). Medium confidence.")

# ------------------------------------------------------------------ e) silhouettes
NST = 80
st = (np.arange(NST) + 0.5) * 4.0 / NST
side = []
for dv in st:
    t, b, _ = profile_at(dv, B_BODY)
    side.append(dict(d=R4(dv), top_z=R4(t), bottom_z=R4(b)))
ZL = np.linspace(0.01, H - 0.005, 50)
def half_widths(dv, zs, tree=B_BODY):
    out = []
    for z in zs:
        a = hit(tree, (3, dv, z), LEFT); b = hit(tree, (-3, dv, z), RIGHT)
        out.append((a[0].x if a else None, b[0].x if b else None))
    return out
plan = []
for dv in st:
    hw = half_widths(dv, ZL)
    r_ = [a for a, _ in hw if a is not None]; l_ = [b for _, b in hw if b is not None]
    plan.append(dict(d=R4(dv), right_x=R4(max(r_)) if r_ else None, left_x=R4(min(l_)) if l_ else None,
                     max_half_width=R4(max([abs(v) for v in r_ + l_])) if r_ or l_ else None))
sections = {}
for name, dv in (("front_axle", fd), ("mid_cabin", (fd + rd) / 2), ("rear_axle", rd)):
    zs = (np.arange(20) + 0.5) * H / 20
    hw = half_widths(dv, zs)
    sections[name] = dict(d=R4(dv), rows=[dict(z=R4(z), right_x=R4(a), left_x=R4(b),
                                               half_width=R4(max(abs(a or 0), abs(b or 0))) if (a or b) else None)
                                          for z, (a, b) in zip(zs, hw)])
report["silhouettes"] = dict(stations=NST, side_profile_centreline=side, plan_half_width_body=plan, cross_sections=sections,
                             method="ray casts against exterior meshes (mirrors removed for plan/sections); side = |x|<=0.1 band")
notes.append("Cross-sections at the axles: below the arch top the side rays enter the wheel arch (wheels excluded), so the "
             "half-width there is the arch-lip/liner, not a solid body side.")

# ------------------------------------------------------------------ f) lids
def desc(o): return [o] + [d for c in o.children for d in desc(c)]
def hull(pts):
    P = sorted(set(map(tuple, np.round(pts, 5))))
    if len(P) < 3: return P
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]
def simplify(poly, n=16):
    poly = list(poly)
    while len(poly) > n:
        areas = [abs((poly[i - 1][0] - poly[i][0]) * (poly[(i + 1) % len(poly)][1] - poly[i][1]) -
                     (poly[(i + 1) % len(poly)][0] - poly[i][0]) * (poly[i - 1][1] - poly[i][1])) for i in range(len(poly))]
        poly.pop(int(np.argmin(areas)))
    return poly
def car_pt(o):
    w = o.matrix_world.translation; return np.array([-w.x, w.y + 2.0, w.z])
lids = {}
for key, root_mesh, dummy in (("frunk_lid", ["bonnet_ok"], "bonnet_dummy"),
                              ("boot_lid", [o.name for o in desc(objs["boot_dummy"]) if o.type == "MESH" and o.name not in BADGES_PLATE], "boot_dummy")):
    v = np.vstack([CV[n] for n in root_mesh])
    hp = car_pt(objs[dummy])
    poly = simplify(hull(v[:, :2]), 16)
    B_L = bvh(root_mesh); vis = []
    for dv in np.linspace(v[:, 1].min(), v[:, 1].max(), 200):
        a = hit(B_L, (0, dv, H + 1), DOWN); b = hit(B_EXT, (0, dv, H + 1), DOWN)
        if a and b and abs(a[0].z - b[0].z) < 2e-3: vis.append((dv, a[0].z))
    vis = np.array(vis)
    lids[key] = dict(meshes=root_mesh, visible_on_top_centreline_d=R4([vis[:, 0].min(), vis[:, 0].max()]),
                     visible_front_point=R4(vis[vis[:, 0].argmin()]), visible_rear_point=R4(vis[vis[:, 0].argmax()]), bbox_min=R4(v.min(0)), bbox_max=R4(v.max(0)),
                     hinge_point=R4(hp), hinge_axis=[R4([v[:, 0].min(), hp[1], hp[2]]), R4([v[:, 0].max(), hp[1], hp[2]])],
                     outline_top_xd=[R4(p) for p in poly],
                     note="hinge axis runs along x through the original rig's pivot empty")
report["lids"] = lids

# ------------------------------------------------------------------ g) internal free space
def vertical_gap(x, dv, tree=B_SHELL, min_gap=0.04):
    """largest empty vertical interval in this column"""
    zs = sorted([h.z for h in all_hits(tree, (x, dv, H + 1), DOWN)], reverse=True)
    best = None
    for i in range(len(zs) - 1):
        if zs[i] - zs[i + 1] >= min_gap and (best is None or zs[i] - zs[i + 1] > best[0] - best[1]): best = (zs[i], zs[i + 1])
    return best

wheel_inner_F = min(wheels["FL"]["tyre_x_inner"], wheels["FR"]["tyre_x_inner"])
wheel_inner_R = min(wheels["RL"]["tyre_x_inner"], wheels["RR"]["tyre_x_inner"])
d_ws = float(ws_base[1])

def deep_well(cols, arch_top):
    """widest centred x-band whose columns reach (near) the floor, i.e. between the arch liners"""
    xs = sorted({round(abs(c[0]), 5) for c in cols}); best = None
    for h in xs:
        sel = [c for c in cols if abs(c[0]) <= h + 1e-6]
        if max(c[3] for c in sel) < 0.5 * arch_top: best = (h, sel)
    if not best: return None
    h, sel = best
    return dict(x=R4([-h, h]), d=R4([min(c[1] for c in sel), max(c[1] for c in sel)]),
                z=R4([max(c[3] for c in sel), pct([c[2] for c in sel], 10)]),
                note="centred band where every column reaches the floor pan (between the arch liners); z = highest floor point to 10th-pct lid underside; column-centre x, no margin")

def free_box(x_half, d_lo, d_hi, nx=17, nd=24, tree=B_SHELL):
    tops, bots, cols = [], [], []
    for x in np.linspace(-x_half * 0.95, x_half * 0.95, nx):
        for dv in np.linspace(d_lo, d_hi, nd):
            g = vertical_gap(x, dv, tree)
            if g: tops.append(g[0]); bots.append(g[1]); cols.append((x, dv, g[0], g[1]))
    return tops, bots, cols

# under bonnet: rear limit = windscreen base; front limit = bumper inner face via forward rays
tops, bots, cols = free_box(wheel_inner_F, 0.05, d_ws - 0.02)
cols_behind = [c for c in cols if c[1] > fd - wheels["FL"]["tyre_radius"]]
zt0, zb0 = pct([c[2] for c in cols_behind], 10), pct([c[3] for c in cols_behind], 90)
fronts, lamp_fronts = [], []
for x in np.linspace(-wheel_inner_F * 0.8, wheel_inner_F * 0.8, 5):
    for z in np.linspace(zb0 + 0.02, zt0 - 0.02, 4):
        r = hit(B_SHELL, (x, d_ws - 0.05, z), FWD)
        if r: fronts.append(r[0].y)
        r2 = hit(B_EXT, (x, d_ws - 0.05, z), FWD)
        if r2: lamp_fronts.append((x, r2[0].y))
d_front = pct(fronts, 80)
inside = [c for c in cols if c[1] >= d_front]
bonnet_under = [(R4(dv), R4(vertical_gap(0, dv)[0]) if vertical_gap(0, dv) else None) for dv in np.linspace(0.08, d_ws - 0.02, 12)]
fw_r = [hit(B_SOLID, (0, d_ws - 0.25, z), BACK) for z in np.linspace(zb0 + 0.02, zt0 - 0.02, 4)]
bonnet_box = dict(
    x=R4([-wheel_inner_F, wheel_inner_F]), d=R4([d_front, d_ws]),
    z=R4([max(c[3] for c in inside), pct([c[2] for c in inside], 10)]),
    bonnet_underside_profile_centreline=bonnet_under,
    headlight_housing_intrusion=dict(note="lamp housings (ignored for the box) reach back to these d at the given x",
                                     hits=[(R4(x), R4(d)) for x, d in lamp_fronts if abs(x) > 0.3]),
    limits=dict(x="inner faces of front tyres (no clearance margin)", d_front="front bumper inner face (80th pct of 20 forward rays, outer shell only)",
                d_rear="windscreen base", z_top="bonnet underside (10th pct)", z_bottom="highest floor point over the full width = top of the arch liners",
                kind="UPPER SLAB (full width between tyres, above the arches); see deep_well for the part that reaches the floor"),
    bumper_inner_face_rays=dict(min=R4(min(fronts)), median=R4(pct(fronts, 50)), max=R4(max(fronts))),
    firewall_first_hit_d_from_inside=R4([r[0].y for r in fw_r if r]),
    top_range=R4([min(c[2] for c in inside), max(c[2] for c in inside)]),
    bottom_range=R4([min(c[3] for c in inside), max(c[3] for c in inside)]),
    front_arch_top_z=R4(max(wheels["FL"]["arch_top_z_above_tyre"] or 0, wheels["FR"]["arch_top_z_above_tyre"] or 0)),
)
bonnet_box["deep_well"] = deep_well(inside, bonnet_box["front_arch_top_z"])
# under boot
d_seed = rd + 0.3
g = vertical_gap(0, d_seed, B_BOOTCAV)
zmid = (g[0] + g[1]) / 2
seat_back, bumper_in = [], []
for x in np.linspace(-wheel_inner_R * 0.7, wheel_inner_R * 0.7, 5):
    for z in np.linspace(g[1] + 0.03, g[0] - 0.03, 4):
        a = hit(B_BOOTCAV, (x, d_seed, z), FWD); b = hit(B_BOOTCAV, (x, d_seed, z), BACK)
        if a: seat_back.append(a[0].y)
        if b: bumper_in.append(b[0].y)
d_b0, d_b1 = pct(seat_back, 80), pct(bumper_in, 20)
tops, bots, cols = free_box(wheel_inner_R, d_b0 + 0.01, d_b1 - 0.01, tree=B_BOOTCAV)
side_in = [hit(B_SHELL, (0, d_seed, z), d_) for z in (g[1] + 0.05, zmid) for d_ in (LEFT, RIGHT)]
boot_box = dict(
    x=R4([-wheel_inner_R, wheel_inner_R]), d=R4([d_b0, d_b1]),
    z=R4([max(c[3] for c in cols), pct([c[2] for c in cols], 10)]),
    boot_top_profile_centreline=[(R4(dv), R4(vertical_gap(0, dv, B_BOOTCAV)[0]) if vertical_gap(0, dv, B_BOOTCAV) else None) for dv in np.linspace(d_b0 + 0.02, d_b1 - 0.02, 12)],
    limits=dict(x="inner faces of rear tyres", d_front="rear seat back (80th pct of 20 forward rays; there is no bulkhead in the reference)",
                d_rear="rear bumper / tail panel inner face (20th pct of 20 rearward rays)",
                z_top="parcel shelf / boot lid underside (10th pct)", z_bottom="highest floor point over the full width = arch-liner tops",
                kind="UPPER SLAB (full width between tyres); see deep_well for the part that reaches the floor"),
    seat_back_rays=dict(min=R4(min(seat_back)), median=R4(pct(seat_back, 50)), max=R4(max(seat_back))),
    bumper_inner_rays=dict(min=R4(min(bumper_in)), median=R4(pct(bumper_in, 50)), max=R4(max(bumper_in))),
    inner_side_x_at_seed=R4([r[0].x for r in side_in if r]),
    rear_arch_top_z=R4(max(wheels["RL"]["arch_top_z_above_tyre"] or 0, wheels["RR"]["arch_top_z_above_tyre"] or 0)),
    seed_column=dict(d=R4(d_seed), gap=R4(g)),
)
boot_box["deep_well"] = deep_well(cols, boot_box["rear_arch_top_z"])
# seats / H-points (driver side = steering wheel side)
steer = CV["movsteer_1.0"].mean(0)
xdrv = float(steer[0])
report["meta"]["left_hand_drive_check"] = f"steering wheel centre x = {xdrv:+.3f} -> {'left' if xdrv < 0 else 'right'}-hand drive"
sv = CV[SEATS[0]]
prof = []
for dv in np.linspace(sv[:, 1].min(), sv[:, 1].max(), 300):
    r = hit(B_SEAT, (xdrv, dv, H + 1), DOWN)
    if r: prof.append((dv, r[0].z))
prof = np.array(prof)
p1 = int(prof[:, 1].argmax())
far = np.abs(prof[:, 0] - prof[p1, 0]) > 0.4
p2 = int(np.where(far)[0][prof[far][:, 1].argmax()])
seats = {}
for lab, pk in sorted((("a", p1), ("b", p2)), key=lambda t: prof[t[1], 0]):
    dpk = prof[pk, 0]
    win = prof[(prof[:, 0] > dpk - 0.32) & (prof[:, 0] < dpk - 0.02)]
    j = win[win[:, 1].argmin()]
    seats["front" if not seats else "rear"] = dict(backrest_top=R4(prof[pk]), cushion_backrest_junction=R4(j),
                                                   h_point_estimate=R4([xdrv, j[0] - 0.08, j[1] + 0.08]))
floor = {}
for k, s in seats.items():
    dfw = s["cushion_backrest_junction"][0] - (0.45 if k == "front" else 0.35)
    r = hit(B_CARPET, (xdrv, dfw, H + 1), DOWN)
    floor[k + "_footwell"] = dict(x=R4(xdrv), d=R4(dfw), carpet_top_z=R4(r[0].z) if r else None)
mid = (fd + rd) / 2
pan = {f"x={x:+.2f}": R4(hit(B_EXT, (x, mid, -1), UP)[0].z) for x in (-0.45, 0.0, 0.45)}
# door split lines at beltline (left side, plus right for symmetry check)
bz = float(np.mean([b["z"] for b in belt.values()]))
splits = {}
for n in DOORS:
    v = CV[n]; v = v[(np.abs(v[:, 2] - bz) < 0.04) & (np.abs(v[:, 0]) <= body_half + 0.002)]
    key = ("front" if v[:, 1].mean() < 2.0 else "rear") + ("_left" if v[:, 0].mean() < 0 else "_right")
    splits[key] = dict(source_mesh=n, d_front_edge=R4(v[:, 1].min()), d_rear_edge=R4(v[:, 1].max()))
report["internal_space"] = dict(
    under_bonnet_free_box=bonnet_box, under_boot_free_box=boot_box,
    cabin_floor=dict(carpet_top=floor, floor_pan_underside_mid_wheelbase=pan),
    seats_driver_side=seats, door_split_lines_at_beltline=dict(beltline_z=R4(bz), doors=splits),
)
notes.append("H-points are rough: junction of cushion and backrest from a top-down ray profile at the driver's x, "
             "H-point = junction + (0.08 forward, 0.08 up). Low confidence.")
notes.append("Boot lid: the rig's pivot (boot_dummy) sits under the rear glass, ahead of where the lid becomes visible; the lid mesh has a hidden "
             "flange under the glass. Opening around that pivot would swing through the glass — for our build put the trunk hinge at the "
             "lid's visible front edge / rear-glass base.")
notes.append("Free-space boxes are measured against the OUTER SHELL + floor pan only (the reference's blackout shell, suspension, lamp housings "
             "and frunk cowl are game-asset filler and ignored); the boot box also respects the rear seat back and parcel shelf.")
notes.append("Free-space boxes have NO clearance margin; tyre-inner-face x limits ignore steering lock/suspension travel.")

# ------------------------------------------------------------------ h) charge port
TL = np.vstack([CV[n] for n in ("rear_lights", "tembus_belakang", "rear_lightsl") if n in CV])
TL = TL[TL[:, 0] < 0]
outb = TL[TL[:, 0] < TL[:, 0].min() + 0.06]
pd_, pz_ = float(outb[:, 1].mean()), float(outb[:, 2].mean())
r = hit(B_EXT, (-3, pd_, pz_), RIGHT)
report["charge_port"] = dict(
    point=R4([r[0].x, r[0].y, r[0].z]), surface_normal=R4([r[1].x, r[1].y, r[1].z]), side="left (x negative)",
    why=("Car-frame left = driver side: the steering wheel sits at x<0 (LHD), and the reference car's rig names "
         "wheel_lf/door_lf on that side. The port sits in the rear-left tail-light area on the side face."),
    method="mean (d,z) of the outboard 6 cm of the left tail-light meshes, projected onto the body side by a ray from x=-3",
    tail_light_outboard_d_range=R4([outb[:, 1].min(), outb[:, 1].max()]))
notes.append("Charge port point is an approximation of the tail-light side face, not a modelled port (the reference has none).")
report["confidence_notes"] = notes

# ------------------------------------------------------------------ outputs: json
# ---- neutral part names only in the written spec (no original part / rig names, no source path)
NEUTRAL = {
    "body": "body_shell_ref", "bodysills": "sills_ref", "black.004": "underbody_trim_ref",
    "bonnet_ok": "frunk_lid_ref", "bonnet_dummy": "frunk_hinge_ref",
    "boot": "trunk_lid_ref", "boot_dummy": "trunk_hinge_ref", "black_boot": "trunk_lid_trim_ref",
    "chrome_light": "tail_light_trim_ref", "light_turn_lr_boot": "trunk_turn_light_left_ref",
    "light_turn_rr_boot": "trunk_turn_light_right_ref", "lightrevese_boot": "trunk_reverse_light_ref",
    "rear_lightsl": "tail_light_left_ref", "rear_lightsr": "tail_light_right_ref",
    "tembus_boot_ok": "trunk_light_lens_ref",
    "door_lf": "door_front_left", "door_rf": "door_front_right", "door_lr": "door_rear_left", "door_rr": "door_rear_right",
    "hub_lf": "hub_front_left", "hub_rf": "hub_front_right", "hub_lb": "hub_rear_left", "hub_rb": "hub_rear_right",
    "wheels": "wheels_front_ref", "wheels.001": "wheels_rear_ref",
}
TEXT = {   # whole-phrase rewrites inside notes
    "the rig's pivot (boot_dummy)": "the hinge pivot (trunk_hinge_ref)",
    "the original rig's pivot empty": "the reference hinge pivot",
    "the reference car's rig names wheel_lf/door_lf on that side": "the reference's front-left wheel and door sit on that side",
}
DROP_META = ("source",)


def neutralise(o):
    if isinstance(o, dict):
        return {k: neutralise(v) for k, v in o.items()}
    if isinstance(o, list):
        return [neutralise(v) for v in o]
    if isinstance(o, str):
        if o in NEUTRAL:
            return NEUTRAL[o]
        for a, b in TEXT.items():
            o = o.replace(a, b)
        return o
    return o


def clean_report(report):
    report = neutralise(report)
    for k in DROP_META:
        report.get("meta", {}).pop(k, None)
    return report

report = clean_report(report)
json.dump(report, open(os.path.join(OUT, "reference.json"), "w", encoding="utf-8"), indent=1)

# ------------------------------------------------------------------ SVGs (1 unit = 200 px)
PX, M = 200, 0.25
BGC = "#F5F5F3"
def svg_doc(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Inter,Arial,sans-serif">'
            f'<rect width="{w}" height="{h}" fill="{BGC}"/>' + "".join(body) + "</svg>")
def pl(pts, col, w=1.5, dash=None, close=False):
    tag = "polygon" if close else "polyline"
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<{tag} points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{col}" stroke-width="{w}"{d}/>'
def txt(x, y, s, col="#1A1A1A", size=11, anchor="start"):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{col}" text-anchor="{anchor}">{s}</text>'
def rect(x0, y0, x1, y1, col, fill="none", dash=None, op=1):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{min(x0, x1):.1f}" y="{min(y0, y1):.1f}" width="{abs(x1 - x0):.1f}" height="{abs(y1 - y0):.1f}" '
            f'fill="{fill}" fill-opacity="{op}" stroke="{col}" stroke-width="1.2"{d}/>')
def circ(x, y, r, col, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="none" stroke="{col}" stroke-width="1.3"{d}/>'
def dot(x, y, col, r=3): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}"/>'

# side frame
z_hi = math.ceil((H + M) * PX) / PX
SW, SH = int(round((4 + 2 * M) * PX)), int(round((z_hi + M) * PX))
sx = lambda d: (d + M) * PX; sy = lambda z: (z_hi - z) * PX
side_lines = {"top": [(sx(s["d"]), sy(s["top_z"])) for s in side if s["top_z"] is not None],
              "bottom": [(sx(s["d"]), sy(s["bottom_z"])) for s in side if s["bottom_z"] is not None]}
B = [pl([(0, sy(0)), (SW, sy(0))], "#999", 1), txt(6, sy(0) - 4, "ground z=0", "#777", 10),
     pl(side_lines["top"], "#1A1A1A", 2), pl(side_lines["bottom"], "#1A1A1A", 2)]
for k, w in wheels.items():
    if k.endswith("L"):
        c = w["centre"]
        B += [circ(sx(c[1]), sy(c[2]), w["tyre_radius"] * PX, "#1A1A1A"), circ(sx(c[1]), sy(c[2]), w["rim_radius"] * PX, "#777", "4 3"),
              circ(sx(c[1]), sy(c[2]), w["disc_radius"] * PX, "#C0392B", "2 2"),
              pl([(sx(c[1]), sy(0) + 10), (sx(c[1]), sy(H) - 10)], "#3B82F6", 1, "6 4"),
              txt(sx(c[1]) + 4, sy(H) - 14, ("front" if k[0] == "F" else "rear") + f" axle d={c[1]:.3f}", "#3B82F6", 10)]
for key, lid in lids.items():
    a, b_ = lid["bbox_min"], lid["bbox_max"]
    B += [rect(sx(a[1]), sy(a[2]), sx(b_[1]), sy(b_[2]), "#E67E22", dash="5 3"),
          dot(sx(lid["hinge_point"][1]), sy(lid["hinge_point"][2]), "#E67E22", 4),
          txt(sx(lid["hinge_point"][1]) + 5, sy(lid["hinge_point"][2]) - 6, f"{key} hinge", "#E67E22", 10)]
for key, bx in (("under-bonnet free", bonnet_box), ("under-boot free", boot_box)):
    B += [rect(sx(bx["d"][0]), sy(bx["z"][0]), sx(bx["d"][1]), sy(bx["z"][1]), "#16A34A", "#16A34A", None, 0.15),
          txt(sx(bx["d"][0]) + 3, sy(bx["z"][1]) + 12, key + " (slab)", "#16A34A", 10)]
    dw = bx.get("deep_well")
    if dw: B += [rect(sx(dw["d"][0]), sy(dw["z"][0]), sx(dw["d"][1]), sy(dw["z"][1]), "#0D9488", "#0D9488", "5 3", 0.08),
                 txt(sx(dw["d"][0]) + 3, sy(dw["z"][0]) - 5, key + " (deep well)", "#0D9488", 10)]
sp = report["side_profile_points"]
for lab in ("bumper_nose", "bonnet_leading_edge", "windscreen_base", "roof_peak", "rear_glass_base", "boot_deck_rear_edge", "rear_bumper_top"):
    p = sp[lab]
    if p: B += [dot(sx(p["d"]), sy(p["z"]), "#7C3AED"), txt(sx(p["d"]) + 5, sy(p["z"]) - 5, lab.replace("_", " "), "#7C3AED", 10)]
B += [pl([(sx(0.3), sy(bz)), (sx(3.7), sy(bz))], "#0EA5E9", 1, "3 3"), txt(sx(3.7) + 4, sy(bz) + 4, f"beltline z={bz:.3f}", "#0EA5E9", 10)]
for k, s_ in splits.items():
    if k.endswith("left"):
        for e in ("d_front_edge", "d_rear_edge"):
            B.append(pl([(sx(s_[e]), sy(bz) - 25), (sx(s_[e]), sy(bz) + 25)], "#0EA5E9", 1.2))
for k, s in seats.items():
    hp = s["h_point_estimate"]; B += [dot(sx(hp[1]), sy(hp[2]), "#DB2777"), txt(sx(hp[1]) + 5, sy(hp[2]), f"H-point {k}", "#DB2777", 10)]
cp = report["charge_port"]["point"]
B += [dot(sx(cp[1]), sy(cp[2]), "#DC2626", 5), txt(sx(cp[1]) - 6, sy(cp[2]) - 8, "charge port (left)", "#DC2626", 10, "end"),
      txt(10, 18, f"SIDE — viewed from the car's LEFT, front at left. 1 unit = {PX}px. d = distance from front tip; z = up.", "#1A1A1A", 12)]
open(os.path.join(OUT, "side.svg"), "w", encoding="utf-8").write(svg_doc(SW, SH, B))

# top frame (car right at top of image)
x_hi = math.ceil((report["overall"]["width_incl_mirrors"] / 2 + M) * PX) / PX
TW, TH = SW, int(round(2 * x_hi * PX))
tx = sx; ty = lambda x: (x_hi - x) * PX
top_lines = {"right": [(tx(p["d"]), ty(p["right_x"])) for p in plan if p["right_x"] is not None],
             "left": [(tx(p["d"]), ty(p["left_x"])) for p in plan if p["left_x"] is not None]}
B = [pl([(0, ty(0)), (TW, ty(0))], "#BBB", 1, "4 4"), pl(top_lines["right"], "#1A1A1A", 2), pl(top_lines["left"], "#1A1A1A", 2)]
for k, w in wheels.items():
    c = w["centre"]; r_ = w["tyre_radius"]
    B += [rect(tx(c[1] - r_), ty(c[0] - w["tyre_width"] / 2), tx(c[1] + r_), ty(c[0] + w["tyre_width"] / 2), "#1A1A1A"),
          txt(tx(c[1]), ty(c[0]) + 4, k, "#1A1A1A", 10, "middle")]
for d_ in (fd, rd): B.append(pl([(tx(d_), 8), (tx(d_), TH - 8)], "#3B82F6", 1, "6 4"))
for key, lid in lids.items():
    B += [pl([(tx(p[1]), ty(p[0])) for p in lid["outline_top_xd"]], "#E67E22", 1.5, None, True),
          pl([(tx(lid["hinge_axis"][0][1]), ty(lid["hinge_axis"][0][0])), (tx(lid["hinge_axis"][1][1]), ty(lid["hinge_axis"][1][0]))], "#E67E22", 2.5),
          txt(tx(lid["hinge_point"][1]) + 4, ty(lid["hinge_axis"][1][0]) - 4, f"{key} hinge", "#E67E22", 10)]
for key, bx in (("under-bonnet free", bonnet_box), ("under-boot free", boot_box)):
    B += [rect(tx(bx["d"][0]), ty(bx["x"][0]), tx(bx["d"][1]), ty(bx["x"][1]), "#16A34A", "#16A34A", None, 0.15),
          txt(tx(bx["d"][0]) + 3, ty(bx["x"][1]) + 12, key + " (slab)", "#16A34A", 10)]
    dw = bx.get("deep_well")
    if dw: B += [rect(tx(dw["d"][0]), ty(dw["x"][0]), tx(dw["d"][1]), ty(dw["x"][1]), "#0D9488", "none", "5 3"),
                 txt(tx(dw["d"][0]) + 3, ty(dw["x"][0]) - 4, key + " (deep well)", "#0D9488", 10)]
B += [dot(tx(cp[1]), ty(cp[0]), "#DC2626", 5), txt(tx(cp[1]), ty(cp[0]) + 16, "charge port", "#DC2626", 10, "middle"),
      dot(tx(seats["front"]["h_point_estimate"][1]), ty(xdrv), "#DB2777"), txt(tx(seats["front"]["h_point_estimate"][1]) + 5, ty(xdrv) + 4, "driver H-pt", "#DB2777", 10),
      txt(10, 18, "TOP — car's RIGHT at top, front at left; body outline excludes mirrors.", "#1A1A1A", 12),
      txt(TW - 10, TH - 8, "LEFT side (x<0)", "#777", 10, "end"), txt(TW - 10, 32, "RIGHT side (x>0)", "#777", 10, "end")]
open(os.path.join(OUT, "top.svg"), "w", encoding="utf-8").write(svg_doc(TW, TH, B))

# sections (viewed from behind: car's right on the right)
pw = 2 * x_hi * PX; XW, XH = int(3 * pw), SH
B = [txt(10, 18, "CROSS-SECTIONS — viewed from behind (car's right on the right). Body half-width at 20 heights.", "#1A1A1A", 12)]
for i, (name, s) in enumerate(sections.items()):
    ox = i * pw; cx_ = lambda x: ox + (x + x_hi) * PX
    rpts = [(cx_(r["right_x"]), sy(r["z"])) for r in s["rows"] if r["right_x"] is not None]
    lpts = [(cx_(r["left_x"]), sy(r["z"])) for r in s["rows"] if r["left_x"] is not None]
    B += [pl([(ox + 6, sy(0)), (ox + pw - 6, sy(0))], "#999", 1), pl(rpts, "#1A1A1A", 2), pl(lpts, "#1A1A1A", 2),
          pl([(cx_(0), sy(0)), (cx_(0), sy(H))], "#BBB", 1, "4 4"),
          txt(ox + pw / 2, SH - 10, f"{name} (d={s['d']:.3f})", "#1A1A1A", 11, "middle")]
    for p in rpts + lpts: B.append(dot(p[0], p[1], "#1A1A1A", 1.8))
    ax_d = s["d"]
    for k, w in wheels.items():
        if abs(w["centre"][1] - ax_d) < 0.05:
            c = w["centre"]; B.append(rect(cx_(c[0] - w["tyre_width"] / 2), sy(c[2] - w["tyre_radius"]),
                                           cx_(c[0] + w["tyre_width"] / 2), sy(c[2] + w["tyre_radius"]), "#3B82F6", dash="4 3"))
open(os.path.join(OUT, "sections.svg"), "w", encoding="utf-8").write(svg_doc(XW, XH, B))

# ------------------------------------------------------------------ silhouette renders + overlays
def srgb2lin(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
BGL = tuple(srgb2lin(v / 255) for v in (0xF5, 0xF5, 0xF3))
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try: scene.render.engine = eng; break
    except TypeError: pass
try: scene.view_settings.view_transform = "Standard"
except TypeError: pass
scene.render.film_transparent = False
world = bpy.data.worlds.new("w"); scene.world = world; world.use_nodes = True
nt = world.node_tree
bgn = next(n for n in nt.nodes if n.type == "BACKGROUND"); bgn.inputs[0].default_value = (*BGL, 1); bgn.inputs[1].default_value = 1
blk = bpy.data.materials.new("flat_black"); blk.use_nodes = True
mt = blk.node_tree; mt.nodes.clear()
em = mt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (0, 0, 0, 1)
mo = mt.nodes.new("ShaderNodeOutputMaterial"); mt.links.new(em.outputs[0], mo.inputs[0])
for o in meshes:
    if not o.material_slots: o.data.materials.append(None)
    for s in o.material_slots: s.link = "OBJECT"; s.material = blk
camd = bpy.data.cameras.new("c"); camd.type = "ORTHO"; camd.sensor_fit = "HORIZONTAL"
cam = bpy.data.objects.new("c", camd); scene.collection.objects.link(cam); scene.camera = cam
camd.clip_start = 0.01; camd.clip_end = 100

def render(fname, w, h, ortho, loc, rot3):
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = w, h, 100
    camd.ortho_scale = ortho
    cam.matrix_world = Matrix.Translation(loc) @ rot3.to_4x4()
    scene.render.filepath = os.path.join(OUT, fname); bpy.ops.render.render(write_still=True)

# side: camera on blender +X (car's left), image right = +Y (= +d), up = +Z
render("side_render.png", SW, SH, SW / PX, Vector((10, 2.0 - 2.0, (z_hi + -M) / 2)),
       Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))))
# top: camera above, image right = +Y, image up = -X blender (= car right)
render("top_render.png", TW, TH, TW / PX, Vector((0, 0, 10)), Matrix(((0, -1, 0), (1, 0, 0), (0, 0, 1))))

def overlay(src, dst, w, h, lines):
    img = bpy.data.images.load(os.path.join(OUT, src))
    px = np.array(img.pixels[:]).reshape(h, w, 4)
    for pts, col in lines:
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
            for t in np.linspace(0, 1, n):
                x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        c, r = int(round(x)) + ox, h - 1 - int(round(y)) + oy
                        if 0 <= c < w and 0 <= r < h: px[r, c] = col
    out = bpy.data.images.new(dst, w, h); out.pixels = px.ravel().tolist()
    out.filepath_raw = os.path.join(OUT, dst); out.file_format = "PNG"; out.save()

RED, BLUE = (1, 0.1, 0.1, 1), (0.1, 0.5, 1, 1)
circle = lambda cx_, cy_, r: [(cx_ + r * math.cos(a), cy_ + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 90)]
wl = [(circle(sx(w["centre"][1]), sy(w["centre"][2]), w["tyre_radius"] * PX), BLUE) for k, w in wheels.items() if k.endswith("L")]
overlay("side_render.png", "overlay_side.png", SW, SH, [(side_lines["top"], RED), (side_lines["bottom"], RED)] + wl)
overlay("top_render.png", "overlay_top.png", TW, TH, [(top_lines["right"], RED), (top_lines["left"], RED)])

# ------------------------------------------------------------------ reference.md
o_, ch, sp = report["overall"], report["chassis"], report["side_profile_points"]
f = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else str(v)
md = ["# Stage 2.1a — reference measurements (normalised units)", "",
      f"- Scale factor applied: **{S:.6f}** (original length {L0:.4f} -> 4.0)",
      "- Car frame: x = right(+)/left(-) from the driver's seat; d = distance back from the front bumper tip; z = up from ground.",
      "- Blender: bx=-x, by=d-2.0, bz=z (front = -Y).  Three.js: tx=-x, ty=z, tz=2.0-d (front = +Z).",
      f"- {report['meta']['left_hand_drive_check']}", "",
      "## Overall", "", "| value | units |", "|---|---|",
      f"| length | {f(o_['length'])} |", f"| width (body, excl. mirrors) | {f(o_['width_body_excl_mirrors'])} |",
      f"| width incl. mirrors | {f(o_['width_incl_mirrors'])} |", f"| height | {f(o_['height'])} |", "",
      "## Wheels & chassis", "", "| wheel | centre (x, d, z) | tyre r | tyre w | rim r | disc r | arch top z |", "|---|---|---|---|---|---|---|"]
for k in ("FL", "FR", "RL", "RR"):
    w = wheels[k]
    md.append(f"| {k} | {w['centre']} | {f(w['tyre_radius'])} | {f(w['tyre_width'])} | {f(w['rim_radius'])} | {f(w['disc_radius'])} | {w['arch_top_z_above_tyre']} |")
md += ["", "| value | units |", "|---|---|"] + [f"| {k.replace('_', ' ')} | {f(v)} |" for k, v in ch.items()]
md += [f"| ground clearance (between axles) | {f(report['ground_clearance']['value'])} ({report['ground_clearance']['lowest_object']}) |", ""]
md += ["## Side profile (centreline)", "", "| point | d | z |", "|---|---|---|"]
for k in ("bumper_nose", "bonnet_leading_edge", "bonnet_rear_edge", "windscreen_base", "windscreen_top", "roof_peak", "rear_glass_base", "boot_deck_rear_edge", "rear_bumper_top"):
    p = sp[k]; md.append(f"| {k.replace('_', ' ')} | {f(p['d'])} | {f(p['z'])} |" if p else f"| {k} | — | — |")
md += [f"| windscreen angle | {sp['windscreen_angle_deg_from_horizontal']:.1f}° | |",
       f"| rear glass angle | {sp['rear_glass_angle_deg_from_horizontal']:.1f}° | |",
       f"| beltline (bottom of side glass) | | {bz:.3f} |", ""]
md += ["## Lids", ""] + [f"- **{k}**: bbox {v['bbox_min']} → {v['bbox_max']}; rig hinge axis {v['hinge_axis'][0]} → {v['hinge_axis'][1]}; "
                          f"visible on top from {v['visible_front_point']} to {v['visible_rear_point']} (d, z)" for k, v in lids.items()] + [""]
md += ["## Internal free space (boxes: x, d, z ranges)", "",
       f"- **Under bonnet — upper slab**: x {bonnet_box['x']}, d {bonnet_box['d']}, z {bonnet_box['z']}",
       f"- **Under bonnet — deep well**: {bonnet_box['deep_well']}",
       f"- Bonnet underside along centreline (d, z): {bonnet_box['bonnet_underside_profile_centreline']}",
       f"- **Under boot — upper slab**: x {boot_box['x']}, d {boot_box['d']}, z {boot_box['z']}",
       f"- **Under boot — deep well**: {boot_box['deep_well']}",
       f"- Boot top (shelf/lid underside) along centreline (d, z): {boot_box['boot_top_profile_centreline']}",
       f"- Cabin carpet top: {floor}", f"- Floor pan underside at mid-wheelbase: {pan}",
       f"- Seats (driver side): {seats}", f"- Door split lines at beltline: {splits}", "",
       "## Charge port", "", f"- point {report['charge_port']['point']} — {report['charge_port']['side']}", f"- {report['charge_port']['why']}", "",
       "## Confidence notes", ""] + [f"- {n}" for n in notes]
open(os.path.join(OUT, "reference.md"), "w", encoding="utf-8").write("\n".join(md))
print("MEASURE_DONE", S)
