"""Stage 2.1b — build an ORIGINAL smooth stylised EV saloon body from numbers only.

Inputs : model/spec/reference.json (measurements), model/spec/style.json (all parameters)
Output : model/build/ev_body.blend
Run    : blender.exe -b --factory-startup --python model/scripts/build_body.py
Deterministic: starts from an empty scene, no randomness.

Coordinates: everything is designed in the CAR FRAME (x = right+, d = distance back from the
front bumper tip, z = up) and converted once by car_to_blender() (front = -Y, up = +Z).
"""
import bpy, bmesh, json, math, os
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
REF = json.load(open(os.path.join(MODEL, "spec", "reference.json"), encoding="utf-8"))
ST = json.load(open(os.path.join(MODEL, "spec", "style.json"), encoding="utf-8"))
OUT_BLEND = os.path.join(MODEL, "build", "ev_body.blend")
BUILD_INFO = os.path.join(MODEL, "build", "build_info.json")


# ============================================================== frames
def car_to_blender(x, d, z):
    """car frame -> Blender (front = -Y, up = +Z, length 4 centred on Y=0)"""
    return Vector((-x, d - 2.0, z))


def cb(p):
    return car_to_blender(p[0], p[1], p[2])


def blender_to_car(v):
    return Vector((-v[0], v[1] + 2.0, v[2]))


# ============================================================== helpers
def srgb_to_lin(h):
    h = h.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def gsmooth(a, sigma):
    if sigma <= 0:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.pad(a, r, mode="edge")
    return np.convolve(pad, k, mode="valid")


def make_material(name, spec):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    col = srgb_to_lin(spec["color"])
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Metallic"].default_value = spec.get("metallic", 0.0)
    b.inputs["Roughness"].default_value = spec.get("roughness", 0.5)
    if "coat" in spec and b.inputs.get("Coat Weight"):
        b.inputs["Coat Weight"].default_value = spec["coat"]
        b.inputs["Coat Roughness"].default_value = spec.get("coat_roughness", 0.1)
    if "alpha" in spec:
        b.inputs["Alpha"].default_value = spec["alpha"]
        try: m.surface_render_method = "BLENDED"
        except Exception: pass
        try: m.blend_method = "BLEND"
        except Exception: pass
    if "emission" in spec:
        b.inputs["Emission Color"].default_value = (*col, 1)
        b.inputs["Emission Strength"].default_value = spec["emission"]
    m.diffuse_color = (*col, spec.get("alpha", 1.0))
    return m


def new_object(name, verts_b, faces, mats, face_mats=None, collection=None):
    """verts already in Blender coords"""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts_b], [], faces)
    me.update()
    for m in mats:
        me.materials.append(m)
    if face_mats is not None:
        me.polygons.foreach_set("material_index", list(face_mats))
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def bm_of(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data); return bm


def bm_write(bm, ob):
    bm.to_mesh(ob.data); ob.data.update(); bm.free()


def recalc_outward(ob):
    bm = bm_of(ob); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm_write(bm, ob)


def orient_from_point(ob, interior_b, inward=False):
    """flip faces of an open surface so normals point away from (or towards) an interior point"""
    bm = bm_of(ob); flip = []
    for f in bm.faces:
        s = f.normal.dot(f.calc_center_median() - interior_b)
        if (s < 0) != inward:
            flip.append(f)
    if flip:
        bmesh.ops.reverse_faces(bm, faces=flip)
    bm_write(bm, ob)


def apply_modifiers(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)


def shade_smooth(ob, sharp_deg=None):
    for p in ob.data.polygons:
        p.use_smooth = True
    if sharp_deg is not None:
        bm = bm_of(ob)
        lim = math.radians(sharp_deg)
        for e in bm.edges:
            e.smooth = not (len(e.link_faces) == 2 and e.calc_face_angle(0) > lim)
        bm_write(bm, ob)


def tri_count(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons) if ob.type == "MESH" else 0


def join(target, others):
    others = [o for o in others if o]
    if not others:
        return target
    with bpy.context.temp_override(active_object=target, selected_editable_objects=[target] + others,
                                   selected_objects=[target] + others):
        bpy.ops.object.join()
    return target


def set_origin(ob, M_world):
    """keep geometry in place, move object frame to M_world"""
    ob.data.transform(M_world.inverted() @ ob.matrix_world)
    ob.matrix_world = M_world


# ============================================================== scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
C_EXT = bpy.data.collections.new("EXTERIOR"); scene.collection.children.link(C_EXT)
C_MRK = bpy.data.collections.new("MARKERS"); scene.collection.children.link(C_MRK)

MS = ST["materials"]
MAT = {k: make_material(k, v) for k, v in MS.items()}
MAT["DELETE"] = bpy.data.materials.new("_DELETE_")

# ============================================================== spec numbers
SP = REF["side_profile_points"]
D_WS = SP["windscreen_base"]["d"]
D_RG = SP["rear_glass_base"]["d"]
Z_RG = SP["rear_glass_base"]["z"]
NOSE_Z = SP["bumper_nose"]["z"]
BELT = ST["greenhouse"]["beltline_z"]
W = REF["wheels"]
FD, RD = REF["chassis"]["front_axle_d"], REF["chassis"]["rear_axle_d"]
BS = ST["body"]
NEXP = BS["superellipse_exponent"]
Q = BS["shoulder_width_ratio"]
U_SH = (1 - Q ** NEXP) ** (1 / NEXP)       # normalised height of the shoulder above section centre
PN = ST["panels"]
def tyre_r(w):
    """outer tyre radius; with ground_contact the tyre is sized so it touches Z=0 at the spec centre"""
    return max(w["tyre_radius"], w["centre"][2]) if ST["wheels"].get("ground_contact") else w["tyre_radius"]


R_ARCH_F = tyre_r(W["FL"]) + ST["arches"]["radius_add"]
R_ARCH_R = tyre_r(W["RL"]) + ST["arches"]["radius_add"]

sil = REF["silhouettes"]
SD = np.array([s["d"] for s in sil["side_profile_centreline"]])


def col(rows, key):
    a = np.array([np.nan if r[key] is None else r[key] for r in rows], float)
    ok = ~np.isnan(a)
    return np.interp(np.arange(len(a)), np.where(ok)[0], a[ok])


TOP = col(sil["side_profile_centreline"], "top_z")
BOT = col(sil["side_profile_centreline"], "bottom_z")
HW = col(sil["plan_half_width_body"], "max_half_width")
# the reference has a cowl gap just behind the bonnet (glass tucked under it): bridge it
for i, dv in enumerate(SD):
    if D_WS < dv < D_WS + 0.06:
        TOP[i] = np.nan
okm = ~np.isnan(TOP); TOP = np.interp(SD, SD[okm], TOP[okm])
sig = BS["profile_smoothing_sigma_stations"]
TOP_S, BOT_S, HW_S = gsmooth(TOP, sig), gsmooth(BOT, sig), gsmooth(HW, sig)
TOP_S[:1], BOT_S[:1], HW_S[:1] = TOP[:1], BOT[:1], HW[:1]
TOP_S[-2:], BOT_S[-2:], HW_S[-2:] = TOP[-2:], BOT[-2:], HW[-2:]     # keep the steep tail face
ip = lambda arr, d: float(np.interp(d, SD, arr))
TAIL_Z = (TOP[-1] + BOT[-1]) / 2

# ============================================================== stations
F0 = FD + R_ARCH_F + BS["floor_opening_margin_to_arch"]
F1 = RD - R_ARCH_R - BS["floor_opening_margin_to_arch"]
D0, D1 = SD[0], SD[-1]
keys = [D0, D_WS, F0, F1, D_RG, D1]
STN = [0.0] + [BS["nose_cap_depth"] * (k / 4) ** 2 for k in (1, 2, 3)]
for a, b in zip(keys[:-1], keys[1:]):
    n = max(1, int(round((b - a) / BS["station_spacing"])))
    STN += list(np.linspace(a, b, n + 1)[:-1])
STN += [D1] + [4.0 - BS["tail_cap_depth"] * (k / 4) ** 2 for k in (3, 2, 1)] + [4.0]
STN = np.array(STN)
K_WS, K_F0, K_F1, K_RG = (int(np.argmin(np.abs(STN - v))) for v in (D_WS, F0, F1, D_RG))
CR_WS, CR_RG = ip(TOP_S, D_WS), ip(TOP_S, D_RG)


def section(d):
    """(half-width, centre z, half-height) of the body section at station d"""
    if d < D0:
        f = math.sqrt(max(d, 0) / D0)
        w0, c0, h0 = HW_S[0], (TOP_S[0] + BOT_S[0]) / 2, (TOP_S[0] - BOT_S[0]) / 2
        return w0 * f, NOSE_Z + (c0 - NOSE_Z) * f, h0 * f
    if d > D1:
        f = math.sqrt(max(4.0 - d, 0) / (4.0 - D1))
        w0, c0, h0 = HW_S[-1], (TOP_S[-1] + BOT_S[-1]) / 2, (TOP_S[-1] - BOT_S[-1]) / 2
        return w0 * f, TAIL_Z + (c0 - TAIL_Z) * f, h0 * f
    zb, w = ip(BOT_S, d), ip(HW_S, d)
    if d <= D_WS or d >= D_RG:
        crown = ip(TOP_S, d)
    else:
        creq = (2 * BELT - zb * (1 - U_SH)) / (1 + U_SH)          # puts the shoulder exactly on the beltline
        a = smoothstep((d - D_WS) / BS["cabin_crown_ramp_front"])
        b = smoothstep((D_RG - d) / BS["cabin_crown_ramp_rear"])
        crown = CR_WS + (creq - CR_WS) * a
        crown = CR_RG + (crown - CR_RG) * b
    return w, (crown + zb) / 2, (crown - zb) / 2


def w_loft(d):
    return section(min(max(d, 0.0), 4.0))[0]


# ring parameter (degrees): top arc from right shoulder over the crown to left shoulder, then
# left side, floor, right side.  Index 0 = right shoulder, NT = left shoulder.
RS = BS["ring_segments"]
NT, NSD, NF = RS["top_arc"], RS["side"], RS["floor"]
T_S = math.degrees(math.acos(Q ** (NEXP / 2)))
T_F = math.degrees(math.acos(BS["floor_opening_width_ratio"] ** (NEXP / 2)))
RING_T = np.concatenate([
    np.linspace(T_S, 180 - T_S, NT + 1)[:-1],
    np.linspace(180 - T_S, 180 + T_F, NSD + 1)[:-1],
    np.linspace(180 + T_F, 360 - T_F, NF + 1)[:-1],
    np.linspace(360 - T_F, 360 + T_S, NSD + 1)[:-1]])
KR = len(RING_T)
I_FLOOR0, I_FLOOR1 = NT + NSD, NT + NSD + NF


def se_point(t_deg, w, zc, h):
    t = math.radians(t_deg); c, s = math.cos(t), math.sin(t)
    return (w * math.copysign(abs(c) ** (2 / NEXP), c), zc + h * math.copysign(abs(s) ** (2 / NEXP), s))


RINGS = []          # car-frame ring vertices per station (None for the two tip points)
for d in STN:
    w, zc, h = section(d)
    RINGS.append(np.array([(*[se_point(t, w, zc, h)[0]], d, se_point(t, w, zc, h)[1]) for t in RING_T]))

# wheel-arch flares: around each arch the lower side is eased out to the full local plan width, so
# the body keeps its measured width where the arch cut would otherwise remove the widest part
AF = ST["arches"]
for ring, d in zip(RINGS, STN):
    w = section(d)[0]
    if w <= 0:
        continue
    for v in ring:
        f = 0.0
        for wk in ("FL", "RL"):
            cd, cz = W[wk]["centre"][1], W[wk]["centre"][2]
            R = tyre_r(W[wk]) + AF["radius_add"]
            r = math.hypot(d - cd, v[2] - cz)
            f = max(f, 1 - smoothstep((r - R - AF["flare_start_pad"]) / AF["flare_falloff"]))
        g = smoothstep((abs(v[0]) / w - 0.6) / 0.3)
        if f * g > 0 and abs(v[0]) < w:
            v[0] = math.copysign(abs(v[0]) + (w - abs(v[0])) * f * g, v[0])

# ============================================================== 2a) closed body loft
verts_car, faces, fmat = [], [], []
nose = len(verts_car); verts_car.append((0.0, 0.0, NOSE_Z))
base = []
for k in range(1, len(STN) - 1):
    base.append(len(verts_car)); verts_car.extend(map(tuple, RINGS[k]))
tail = len(verts_car); verts_car.append((0.0, 4.0, TAIL_Z))
for i in range(KR):
    j = (i + 1) % KR
    faces.append((nose, base[0] + j, base[0] + i)); fmat.append(0)
    faces.append((tail, base[-1] + i, base[-1] + j)); fmat.append(0)
for kk in range(len(base) - 1):
    k = kk + 1                                    # station index of the ring
    for i in range(KR):
        j = (i + 1) % KR
        faces.append((base[kk] + i, base[kk] + j, base[kk + 1] + j, base[kk + 1] + i))
        tag = 0
        if K_WS <= k < K_RG and i < NT:
            tag = 2                               # cabin opening (glass goes here)
        if K_F0 <= k < K_F1 and I_FLOOR0 <= i < I_FLOOR1:
            tag = 2                               # open floor between the arches
        fmat.append(tag)
VC = np.array(verts_car)
body = new_object("body_shell", [cb(v) for v in VC], faces, [MAT["paint"], MAT["trim_dark"], MAT["DELETE"]], fmat, C_EXT)
recalc_outward(body)
print("LOFT tris", tri_count(body), "stations", len(STN), "ring", KR)

# projection BVH in car frame (closed, pre-cut body surface)
B0 = BVHTree.FromPolygons([tuple(v) for v in VC], faces)


def ray(tree, o, dv, dist=12.0):
    dv = Vector(dv).normalized()
    r = tree.ray_cast(Vector(o), dv, dist)
    if r[0] is None:
        return None
    n = r[1] if r[1].dot(dv) < 0 else -r[1]
    return r[0], n


def top_hit(x, d):
    return ray(B0, (x, d, 5), (0, 0, -1))


# ============================================================== cutters
def cutter_from_grid(name, P, dirs, depth_in, out, bottom_mat, bottom_along_dirs=False):
    """P: (nu, nv, 3) surface points (car), dirs: (nu, nv, 3) outward offset directions"""
    nu, nv = P.shape[:2]
    # floor of the cut goes down along the true SURFACE normal (from the grid itself), so the recess
    # depth is the same on the flat centre and on the sloped shoulders where the lid edges sit
    gu = np.gradient(P, axis=0); gv = np.gradient(P, axis=1)
    sn = np.cross(gu, gv); sn /= np.linalg.norm(sn, axis=2, keepdims=True) + 1e-12
    sn *= np.sign(np.sum(sn * dirs, axis=2, keepdims=True))
    for _ in range(3):                                  # light smoothing of the normal field
        pad = np.pad(sn, ((1, 1), (1, 1), (0, 0)), mode="edge")
        sn = sum(pad[i:i + sn.shape[0], j:j + sn.shape[1]] for i in range(3) for j in range(3))
        sn /= np.linalg.norm(sn, axis=2, keepdims=True) + 1e-12
    # walls run along the surface normal, exactly like the lid's solidified rim -> constant gap
    if bottom_along_dirs:      # half-way between the surface normal and the (never-folding) projection direction
        bd = sn + dirs; bd /= np.linalg.norm(bd, axis=2, keepdims=True) + 1e-12
    else:
        bd = sn
    top = P + bd * out
    bot = P - bd * depth_in
    V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
    idx = lambda a, b, layer: layer * nu * nv + a * nv + b
    F, M = [], []
    for a in range(nu - 1):
        for b in range(nv - 1):
            F.append((idx(a, b, 0), idx(a + 1, b, 0), idx(a + 1, b + 1, 0), idx(a, b + 1, 0))); M.append(0)
            F.append((idx(a, b, 1), idx(a, b + 1, 1), idx(a + 1, b + 1, 1), idx(a + 1, b, 1))); M.append(bottom_mat)
    loop = [(a, 0) for a in range(nu)] + [(nu - 1, b) for b in range(1, nv)] + \
           [(a, nv - 1) for a in range(nu - 2, -1, -1)] + [(0, b) for b in range(nv - 2, 0, -1)]
    for (a0, b0), (a1, b1) in zip(loop, loop[1:] + loop[:1]):
        F.append((idx(a0, b0, 0), idx(a1, b1, 0), idx(a1, b1, 1), idx(a0, b0, 1))); M.append(0)
    ob = new_object(name, [cb(v) for v in V], F, [MAT["trim_dark"], MAT["DELETE"]], M)
    recalc_outward(ob)
    ob["nu"], ob["nv"] = nu, nv
    return ob


def cutter_diag(ob):
    bm = bm_of(ob)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    deg = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    vol = bm.calc_volume(signed=True)
    t = BVHTree.FromBMesh(bm)
    pairs = t.overlap(t)
    adj = set()
    for f in bm.faces:
        for g in (lf for v in f.verts for lf in v.link_faces):
            adj.add((f.index, g.index))
    selfx = [p for p in pairs if p[0] != p[1] and p not in adj]
    bm.free()
    if selfx and "nu" in ob:
        nu, nv = ob["nu"], ob["nv"]; ng = 2 * (nu - 1) * (nv - 1)
        def cat(i):
            if i >= ng: return "wall"
            a, b = divmod(i // 2, nv - 1)
            return ("top" if i % 2 == 0 else "bot") + f"(a{a},b{b})"
        from collections import Counter
        print("  SELFX sample", [ (cat(a), cat(b)) for a, b in selfx[:12] ])
        print("  SELFX kinds", Counter(cat(a).split("(")[0] + "-" + cat(b).split("(")[0] for a, b in selfx))
    print(f"DIAG {ob.name}: nonmanifold_edges={nm} degenerate_faces={deg} signed_volume={vol:.5f} self_intersections={len(selfx)}")


def boolean_cut(target, cutter):
    cutter_diag(cutter)
    m = target.modifiers.new(cutter.name, "BOOLEAN")
    m.operation = "DIFFERENCE"; m.solver = "EXACT"; m.object = cutter
    try: m.material_mode = "TRANSFER"
    except Exception: pass
    apply_modifiers(target)
    bb = np.array([target.matrix_world @ Vector(c) for c in target.bound_box])
    print(f"CUT {cutter.name}: tris={tri_count(target)} bbox_min={np.round(bb.min(0), 3)} bbox_max={np.round(bb.max(0), 3)}")
    bpy.data.objects.remove(cutter)


# ---------------- frunk (top-down projection, vertical walls)
FR = ST["frunk"]; GAP, OV, THK = PN["panel_gap"], PN["lid_overlap"], PN["lid_thickness"]
LID_F_REAR = D_WS - PN["glass_clearance"] - GAP          # lid rear edge (hinge line)
REC_F_REAR = LID_F_REAR + GAP
HOLE_F_REAR = LID_F_REAR - OV


def d_front(x):
    d = 0.42
    while d > FR["lid_front_min_d"]:
        h = top_hit(x, d - 0.002)
        if h is None or h[1].z < FR["lid_front_normal_z"]:
            break
        d -= 0.002
    return min(d, FR["hole_front_d"] - OV)      # the lid must always cover the hole front


def grid_topdown(xs, dfun):
    P, Dn = [], []
    for x in xs:
        row, drow = [], []
        for d in dfun(x):
            h = top_hit(x, d)
            row.append(tuple(h[0])); drow.append((0, 0, 1))
        P.append(row); Dn.append(drow)
    return np.array(P), np.array(Dn, float)


LIDHW = FR["hole_half_width"] + OV
xs_lid = np.linspace(-LIDHW, LIDHW, 41)
_df = np.array([d_front(x) for x in xs_lid])
_df = gsmooth(np.maximum(_df, _df[::-1]), 3.0)                 # symmetric, smooth front edge (no stair-steps)
DFRONT = {round(x, 6): float(v) for x, v in zip(xs_lid, _df)}
P_lid_f, _ = grid_topdown(xs_lid, lambda x: np.linspace(DFRONT[round(x, 6)], LID_F_REAR, 41))
P_rec_f, Dr_f = grid_topdown(np.linspace(-(LIDHW + GAP), LIDHW + GAP, 41),
                             lambda x: np.linspace(float(np.interp(x * LIDHW / (LIDHW + GAP), xs_lid, _df)) - GAP, REC_F_REAR, 41))
P_hole_f, Dh_f = grid_topdown(np.linspace(-FR["hole_half_width"], FR["hole_half_width"], 33),
                              lambda x: np.linspace(FR["hole_front_d"], HOLE_F_REAR, 25))

# ---------------- trunk (centreline-normal projection, wraps over the deck edge)
TR = ST["trunk"]
cl = []
for d in np.linspace(D_RG - 0.03, 3.999, 260):
    h = top_hit(0, d)
    if h and h[1].z > 0.55:
        cl.append((d, h[0].z))
last_z = cl[-1][1]
for z in np.linspace(last_z - 0.002, 0.40, 160):
    h = ray(B0, (0, 6, z), (0, -1, 0))
    if h and h[1].y > 0.55:
        cl.append((h[0].y, z))
cl = np.array(cl)
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))]
SS = np.linspace(0, seg[-1], 400)
CLD, CLZ = np.interp(SS, seg, cl[:, 0]), np.interp(SS, seg, cl[:, 1])
TD, TZ = np.gradient(CLD), np.gradient(CLZ)
nrm = np.hypot(TD, TZ); TD, TZ = TD / nrm, TZ / nrm
NDT, NZT = -TZ, TD                                       # true outward normal (deck: up, tail: rearward)
# projection directions: radial from one pivot line (parallel to x) placed under the front edge of
# the opening.  All row planes meet only at the pivot, so projected rows can never cross or fold,
# the front row is exactly vertical and the tail rows are near-horizontal.
PIV = (D_RG + PN["glass_clearance"], TR["projection_pivot_z"])
ND, NZ = CLD - PIV[0], CLZ - PIV[1]
_n = np.hypot(ND, NZ); ND, NZ = ND / _n, NZ / _n


def s_at_d(dv):
    deck_idx = np.where(NZT >= 0.7)[0]
    return float(np.interp(dv, CLD[deck_idx], SS[deck_idx]))


def s_at_z_tail(zv):
    tail_idx = np.where(NZT < 0.7)[0]
    return float(np.interp(-zv, -CLZ[tail_idx], SS[tail_idx]))


def row_frame(s):
    return (np.interp(s, SS, CLD), np.interp(s, SS, CLZ), np.interp(s, SS, ND), np.interp(s, SS, NZ))


def proj_row(x, s):
    d, z, nd, nz = row_frame(s)
    n = Vector((0, nd, nz)).normalized()
    return ray(B0, Vector((x, d, z)) + n * 0.4, -n), n


def xlim_row(s, hw_cap, edge_margin):
    x, last = 0.0, 0.0
    while x < 0.9:
        h, _ = proj_row(x, s)
        if h is None or abs(x) > min(hw_cap, w_loft(h[0].y) - edge_margin):
            break
        last = x; x += 0.001
    return last


_XLM = {}


def xl_master(s_arr, cap, extra):
    """smooth half-width limit along the opening: softmin(cap, (body hw - edge_margin) + extra).
    One master curve (sampled once, Gaussian-smoothed) is shared by hole, lid and recess, so their
    outlines stay exactly parallel (offset by overlap / gap) and free of stair-steps."""
    if not _XLM:
        ss = np.linspace(S_REC_T0 - 0.01, S_REC_T1 + 0.01, 320)
        g = np.array([xlim_row(v, 9.0, TR["edge_margin"]) for v in ss])
        _XLM["s"], _XLM["g"] = ss, gsmooth(g, 5.0)
    g = np.interp(s_arr, _XLM["s"], _XLM["g"]) + extra
    k = 0.012                                               # softmin blend width
    return -k * np.log(np.exp(-cap / k) + np.exp(-g / k))


def grid_trunk(s0, s1, hw_cap, extra, nv=60, nu=41):
    rows = np.linspace(s0, s1, nv)
    xl = xl_master(rows, hw_cap, extra)
    P, Dn = np.zeros((nu, nv, 3)), np.zeros((nu, nv, 3))
    for b, s in enumerate(rows):
        for a, u in enumerate(np.linspace(-1, 1, nu)):
            x = u * xl[b]; h, n = proj_row(x, s)
            while h is None and abs(x) > 1e-4:
                x *= 0.98; h, n = proj_row(x, s)
            P[a, b] = tuple(h[0]); Dn[a, b] = tuple(n)
    return P, Dn, xl


S_REC_T0 = s_at_d(D_RG + PN["glass_clearance"])
S_LID_T0 = S_REC_T0 + GAP
S_HOLE_T0 = S_LID_T0 + OV
S_HOLE_T1 = s_at_z_tail(TR["hole_bottom_z"])
S_LID_T1 = S_HOLE_T1 + OV
S_REC_T1 = S_LID_T1 + GAP
EM = TR["edge_margin"]
P_hole_t, Dh_t, XL_hole_t = grid_trunk(S_HOLE_T0, S_HOLE_T1, TR["hole_half_width"], 0.0)
P_lid_t, Dl_t, XL_lid_t = grid_trunk(S_LID_T0, S_LID_T1, TR["hole_half_width"] + OV, OV)
P_rec_t, Dr_t, _ = grid_trunk(S_REC_T0, S_REC_T1, TR["hole_half_width"] + OV + GAP, OV + GAP)

# ---------------- apply cuts: recesses (keep dark flange), holes (bottom deleted), arches
RD_ = PN["recess_depth"]; LIP = PN["lip_depth"]
boolean_cut(body, cutter_from_grid("cut_rec_f", P_rec_f, Dr_f, RD_, 0.05, 0))
boolean_cut(body, cutter_from_grid("cut_hole_f", P_hole_f, Dh_f, LIP, 0.06, 1))
boolean_cut(body, cutter_from_grid("cut_rec_t", P_rec_t, Dr_t, RD_, 0.02, 0, bottom_along_dirs=True))
boolean_cut(body, cutter_from_grid("cut_hole_t", P_hole_t, Dh_t, LIP, 0.03, 1, bottom_along_dirs=True))

ARCHES = {}
for key, w in W.items():
    c = w["centre"]; R = tyre_r(w) + ST["arches"]["radius_add"]
    x_in = w["tyre_x_inner"] - ST["arches"]["liner_inset_from_tyre"]
    side = 1 if c[0] > 0 else -1
    ARCHES[key] = dict(d=c[1], z=c[2], R=R, x_in=x_in)
    seg_n = 64
    V, F = [], []
    for xx in (x_in * side, 1.6 * side):
        for a in np.linspace(0, 2 * math.pi, seg_n, endpoint=False):
            V.append((xx, c[1] + R * math.cos(a), c[2] + R * math.sin(a)))
    for i in range(seg_n):
        j = (i + 1) % seg_n
        F.append((i, j, seg_n + j, seg_n + i))
    F.append(tuple(range(seg_n))); F.append(tuple(range(2 * seg_n - 1, seg_n - 1, -1)))
    cut = new_object("cut_arch_" + key, [cb(v) for v in V], F, [MAT["trim_dark"]])
    recalc_outward(cut)
    boolean_cut(body, cut)

# delete tagged faces (cabin top, floor, hole bottoms)
bm = bm_of(body)
del_idx = [i for i, m in enumerate(body.data.materials) if m == MAT["DELETE"]]
dead = [f for f in bm.faces if f.material_index in del_idx]
bmesh.ops.delete(bm, geom=dead, context="FACES")
loose = [v for v in bm.verts if not v.link_faces]
bmesh.ops.delete(bm, geom=loose, context="VERTS")
bm_write(bm, body)
for i in sorted(del_idx, reverse=True):
    body.data.materials.pop(index=i)
BODY_CORE_TRIS = tri_count(body)

# ============================================================== 2b) greenhouse
GH = ST["greenhouse"]
MEXP, KT = GH["canopy_exponent"], GH["tumblehome"]
ROWS = list(range(K_WS, K_RG + 1))


def z_roof(d):
    z = ip(TOP_S, d)
    return max(z, CR_WS + (d - D_WS) * 0.2) if d < D_WS + 0.25 else z


PHI = (RING_T[:NT + 1] - T_S) / (180 - 2 * T_S) * 180       # 0 = right shoulder ... 180 = left shoulder
PHI[NT] = 180.0
G = np.zeros((len(ROWS), NT + 1, 3))
for r, k in enumerate(ROWS):
    d = STN[k]
    ring = RINGS[k]
    sh = ring[0]; xs_, zs_ = abs(sh[0]), sh[2]
    zr = max(z_roof(d), zs_)
    wgt = min(1.0, math.exp(-((d - D_WS) / GH["end_blend_width"]) ** 2) + math.exp(-((d - D_RG) / GH["end_blend_width"]) ** 2))
    for i in range(NT + 1):
        ph = math.radians(PHI[i]); c, s = math.cos(ph), math.sin(ph)
        sz = abs(s) ** (2 / MEXP)
        x = xs_ * math.copysign(abs(c) ** (2 / MEXP), c) * (1 - KT * sz)
        z = zs_ + (zr - zs_) * sz
        bpt = ring[i] if i < NT else ring[NT]
        A = np.array([x, d, z])
        G[r, i] = A + wgt * (bpt - A)
    G[r, 0] = ring[0]; G[r, NT] = ring[NT]                    # shoulders exactly on the body edge
G[0, :] = RINGS[K_WS][:NT + 1]; G[-1, :] = RINGS[K_RG][:NT + 1]   # glass base = body opening, vertex-exact
gv, gf = [], []
for r in range(len(ROWS)):
    for i in range(NT + 1):
        gv.append(cb(G[r, i]))
for r in range(len(ROWS) - 1):
    for i in range(NT):
        a = r * (NT + 1) + i
        gf.append((a, a + 1, a + NT + 2, a + NT + 1))
glass = new_object("glass", gv, gf, [MAT["glass"]], None, C_EXT)
INTERIOR = cb((0, 2.1, 0.55))
orient_from_point(glass, INTERIOR)
shade_smooth(glass)


def canopy_eval(rf, cf):
    r0 = int(min(max(math.floor(rf), 0), len(ROWS) - 2)); c0 = int(min(max(math.floor(cf), 0), NT - 1))
    tr, tc = rf - r0, cf - c0
    p = (G[r0, c0] * (1 - tr) * (1 - tc) + G[r0 + 1, c0] * tr * (1 - tc) + G[r0, c0 + 1] * (1 - tr) * tc + G[r0 + 1, c0 + 1] * tr * tc)
    dr = (G[r0 + 1, c0] - G[r0, c0]) * (1 - tc) + (G[r0 + 1, c0 + 1] - G[r0, c0 + 1]) * tc
    dc = (G[r0, c0 + 1] - G[r0, c0]) * (1 - tr) + (G[r0 + 1, c0 + 1] - G[r0 + 1, c0]) * tr
    n = np.cross(dr, dc); n /= np.linalg.norm(n) + 1e-12
    if np.dot(n, p - np.array([0, 2.1, 0.55])) < 0:
        n = -n
    return p, n


def row_of_d(dv):
    return float(np.interp(dv, STN[K_WS:K_RG + 1], np.arange(len(ROWS))))


def band(path_pts, normals, half_w, h0, h1):
    """thin solid strip along a polyline on a surface (car coords) -> verts, faces"""
    V, F = [], []
    P = np.array(path_pts); N = np.array(normals)
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    for p, n, t in zip(P, N, T):
        sdir = np.cross(n, t); sdir /= np.linalg.norm(sdir) + 1e-12
        for h in (h0, h1):
            V.append(p - sdir * half_w + n * h); V.append(p + sdir * half_w + n * h)
    m = len(P)
    q = lambda j, k: 4 * j + k
    for j in range(m - 1):
        a, b = j, j + 1
        F += [(q(a, 2), q(a, 3), q(b, 3), q(b, 2)), (q(a, 0), q(b, 0), q(b, 1), q(a, 1)),
              (q(a, 0), q(a, 2), q(b, 2), q(b, 0)), (q(a, 1), q(b, 1), q(b, 3), q(a, 3))]
    F += [(q(0, 0), q(0, 1), q(0, 3), q(0, 2)), (q(m - 1, 0), q(m - 1, 2), q(m - 1, 3), q(m - 1, 1))]
    return V, F


def strip_object(name, segs, mat):
    V, F = [], []
    for sv, sf in segs:
        o = len(V); V += sv; F += [tuple(i + o for i in f) for f in sf]
    ob = new_object(name, [cb(v) for v in V], F, [mat])
    recalc_outward(ob)
    return ob


PW = GH["pillar_widths"]
SZ_RAIL = GH["rail_height_fraction"]
PHI_RAIL = math.degrees(math.asin(SZ_RAIL ** (MEXP / 2)))
C_RAIL = PHI_RAIL / 180 * NT
pillars = []
for side_c in (C_RAIL, NT - C_RAIL):
    base_c = 0.0 if side_c < NT / 2 else float(NT)
    rA, rB, rC = row_of_d(GH["a_pillar_top_d"]), row_of_d(GH["b_pillar_d"]), row_of_d(GH["c_pillar_top_d"])
    paths = {
        "A": ([(0.0 + t * (rA - 0.0), base_c + t * (side_c - base_c)) for t in np.linspace(0, 1, 30)], PW["A"]),
        "rail": ([(rA + t * (rC - rA), side_c) for t in np.linspace(0, 1, 60)], PW["roof_rail"]),
        "C": ([(rC + t * (len(ROWS) - 1 - rC), side_c + t * (base_c - side_c)) for t in np.linspace(0, 1, 30)], PW["C"]),
        "B": ([(rB, base_c + t * (side_c - base_c)) for t in np.linspace(0, 1, 20)], PW["B"]),
    }
    for nm, (path, wdt) in paths.items():
        pts, nrms = zip(*[canopy_eval(rf, cf) for rf, cf in path])
        pillars.append(band(pts, nrms, wdt / 2, 0.0005, GH["pillar_thickness"]))
pillar_ob = strip_object("pillars", pillars, MAT["paint"])

# ---------------- mirrors (stylised pods on short stalks)
MR = ST["mirrors"]
MIR_D = sum(REF["overall"]["mirror_box"]["d"]) / 2        # pod centred in the measured mirror envelope
MIR_Z = sum(REF["overall"]["mirror_box"]["z"]) / 2
mirror_parts = []
for sgn in (1, -1):
    for (cx, cd, cz), (rx, rd, rz) in (((sgn * (REF["overall"]["width_incl_mirrors"] / 2 - MR["pod_radii"][0]), MIR_D, MIR_Z), MR["pod_radii"]),
                                       ((sgn * 0.80, MIR_D + 0.005, MR["stalk_z"]), (0.075, 0.03, 0.018))):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
        for v in bm.verts:
            v.co = cb((cx + v.co.x * rx, cd + v.co.y * rd, cz + v.co.z * rz))
        me = bpy.data.meshes.new("mirror_part"); bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new("mirror_part", me); scene.collection.objects.link(ob)
        me.materials.append(MAT["paint"]); recalc_outward(ob)
        mirror_parts.append(ob)

# ---------------- cabin liner + firewall + rear bulkhead (dark, so the open cabin reads as an interior)
lv, lf = [], []
side_rings = list(range(NT, I_FLOOR0 + 1)), list(range(I_FLOOR1, KR)) + [0]


def in_arch(d, z, pad=0.03):
    return any((d - a["d"]) ** 2 + (z - a["z"]) ** 2 < (a["R"] + pad) ** 2 for a in ARCHES.values())


for idxs in side_rings:
    base_i = len(lv)
    for k in ROWS:
        for i in idxs:
            x, d, z = RINGS[k][i]
            for a_ in ARCHES.values():                # push liner points out of the arch circles (smooth arc edge)
                rr_ = math.hypot(d - a_["d"], z - a_["z"]); Rp = a_["R"] + 0.03
                if rr_ < Rp:                      # slide along d only (z unchanged, never below the floor)
                    d = a_["d"] + math.copysign(math.sqrt(max(Rp ** 2 - (z - a_["z"]) ** 2, 0)), d - a_["d"])
            lv.append((x - math.copysign(0.012, x), d, z))
    m = len(idxs)
    for r in range(len(ROWS) - 1):
        for j in range(m - 1):
            a = base_i + r * m + j
            pts = [lv[a], lv[a + 1], lv[a + m + 1], lv[a + m]]
            if all(in_arch(p[1], p[2], 0.029) for p in pts):
                continue
            lf.append((a, a + 1, a + m + 1, a + m))
for dwall in (0.95, 2.97):
    k = int(np.argmin(np.abs(STN - dwall)))
    ring = RINGS[k]
    poly = [ring[i] for i in list(range(NT, KR)) + [0]]
    cen = np.mean(poly, axis=0)
    o = len(lv)
    lv += [tuple(cen + (p - cen) * 0.985) for p in poly]
    lf.append(tuple(range(o, len(lv))))
liner = new_object("liner", [cb(v) for v in lv], lf, [MAT["interior_dark"]])
orient_from_point(liner, INTERIOR, inward=True)

# ============================================================== 2c/2d) lids
def lid_object(name, P, hinge_car, flip_x):
    nu, nv = P.shape[:2]
    V = [cb(p) for p in P.reshape(-1, 3)]
    F = [(a * nv + b, (a + 1) * nv + b, (a + 1) * nv + b + 1, a * nv + b + 1) for a in range(nu - 1) for b in range(nv - 1)]
    ob = new_object(name, V, F, [MAT["paint"], MAT["trim_dark"]], None, C_EXT)
    orient_from_point(ob, INTERIOR)
    sm = ob.modifiers.new("solid", "SOLIDIFY")
    sm.thickness = THK; sm.offset = -1.0; sm.use_rim = True
    sm.material_offset = 1; sm.material_offset_rim = 1; sm.use_even_offset = True
    apply_modifiers(ob)
    shade_smooth(ob, BS["sharp_angle_deg"])
    M = Matrix.Translation(cb(hinge_car)) @ (Matrix.Rotation(math.pi, 4, "Z") if flip_x else Matrix())
    set_origin(ob, M)
    ob["hinge_axis"] = "local X; positive rotation opens"
    return ob


h_f = top_hit(0.0, LID_F_REAR)[0]
frunk_lid = lid_object("frunk_lid", P_lid_f, tuple(h_f), flip_x=True)
frunk_lid["test_angle_deg"] = FR["test_angle_deg"]
hp_t = P_lid_t[P_lid_t.shape[0] // 2, 0]
trunk_lid = lid_object("trunk_lid", P_lid_t, tuple(hp_t), flip_x=False)
trunk_lid["test_angle_deg"] = TR["test_angle_deg"]
B_LID_T = BVHTree.FromPolygons([tuple(p) for p in P_lid_t.reshape(-1, 3)],
                               [(a * P_lid_t.shape[1] + b, (a + 1) * P_lid_t.shape[1] + b, (a + 1) * P_lid_t.shape[1] + b + 1, a * P_lid_t.shape[1] + b + 1)
                                for a in range(P_lid_t.shape[0] - 1) for b in range(P_lid_t.shape[1] - 1)])
B_REC_T = BVHTree.FromPolygons([tuple(p) for p in P_rec_t.reshape(-1, 3)],
                               [(a * P_rec_t.shape[1] + b, (a + 1) * P_rec_t.shape[1] + b, (a + 1) * P_rec_t.shape[1] + b + 1, a * P_rec_t.shape[1] + b + 1)
                                for a in range(P_rec_t.shape[0] - 1) for b in range(P_rec_t.shape[1] - 1)])

# ============================================================== 2f) lights
LS = ST["lights"]


def radial_samples(centre, z, angles_deg, rear, n):
    out = []
    for a in np.linspace(math.radians(angles_deg[0]), math.radians(angles_deg[1]), n):
        dv = (math.sin(a), math.cos(a) if rear else -math.cos(a), 0)
        lo = ray(B0, (centre[0], centre[1], z - LS["rear_height" if rear else "front_height"] / 2), dv)
        hi = ray(B0, (centre[0], centre[1], z + LS["rear_height" if rear else "front_height"] / 2), dv)
        if lo and hi and rear and min(lo[0].y, hi[0].y) < D_RG + 0.01 and max(lo[0].z, hi[0].z) > BELT - 0.003:
            continue           # never place the rear strip on the greenhouse
        if lo and hi:      # rays start inside the body: flip normals to point outward
            out.append(((lo[0], -lo[1]), (hi[0], -hi[1])))
    return out


def light_segs(samples):
    """samples: list of (lo_hit, hi_hit) -> band segments (two-row strip extruded outward)"""
    if len(samples) < 2:
        return None
    V, F = [], []
    for lo, hi in samples:
        for (p, n) in (lo, hi):
            V.append(tuple(np.array(p) + np.array(n) * LS["offset"]))
            V.append(tuple(np.array(p) + np.array(n) * (LS["offset"] + LS["thickness"])))
    m = len(samples)
    q = lambda j, k: 4 * j + k        # k: 0 lo-in, 1 lo-out, 2 hi-in, 3 hi-out
    for j in range(m - 1):
        a, b = j, j + 1
        F += [(q(a, 1), q(b, 1), q(b, 3), q(a, 3)), (q(a, 0), q(a, 2), q(b, 2), q(b, 0)),
              (q(a, 0), q(b, 0), q(b, 1), q(a, 1)), (q(a, 2), q(a, 3), q(b, 3), q(b, 2))]
    F += [(q(0, 0), q(0, 1), q(0, 3), q(0, 2)), (q(m - 1, 0), q(m - 1, 2), q(m - 1, 3), q(m - 1, 1))]
    return V, F


front_segs = []
for sgn in (1, -1):
    ang = [sgn * a for a in LS["front_angles_deg"]]
    front_segs.append(light_segs(radial_samples((0, 0.75), LS["front_z"], sorted(ang), False, 50)))
lights_front = strip_object("lights_front", [s for s in front_segs if s], MAT["light_front"])

rear = radial_samples((0, 3.30), LS["rear_z"], LS["rear_angles_deg"], True, 500)


def classify(hit):
    p, n = hit
    o = Vector(p) + Vector(n) * 0.05
    if B_LID_T.ray_cast(o, -Vector(n), 0.1)[0] is not None:
        return "lid"
    if B_REC_T.ray_cast(o, -Vector(n), 0.1)[0] is not None:
        return "gap"
    return "body"


runs, cur, cur_cls = [], [], None
for smp in rear:
    c = classify(smp[0]) if classify(smp[1]) == classify(smp[0]) else "gap"
    if c != cur_cls and cur:
        runs.append((cur_cls, cur)); cur = []
    cur_cls = c; cur.append(smp)
if cur:
    runs.append((cur_cls, cur))
lights_rear = strip_object("lights_rear", [light_segs(r) for c, r in runs if c == "body" and light_segs(r)], MAT["light_rear"])
lid_runs = [light_segs(r) for c, r in runs if c == "lid" and light_segs(r)]
lights_rear_lid = strip_object("lights_rear_lid", lid_runs, MAT["light_rear"])
Mw = lights_rear_lid.matrix_world.copy()
lights_rear_lid.parent = trunk_lid
lights_rear_lid.matrix_parent_inverse = trunk_lid.matrix_world.inverted()
for ob in (lights_front, lights_rear, lights_rear_lid):
    scene.collection.objects.unlink(ob); C_EXT.objects.link(ob); shade_smooth(ob)

# ============================================================== 2g) charge port (marker + flush door outline)
CP = ST["charge_port"]
B_BODY = BVHTree.FromPolygons([tuple(blender_to_car(body.matrix_world @ v.co)) for v in body.data.vertices],
                              [tuple(p.vertices) for p in body.data.polygons])
hit = ray(B_BODY, (-3.0, CP["d"], CP["z"]), (1, 0, 0))
cp_p, cp_n = np.array(hit[0]), np.array(hit[1])
outline = []
hd, hz = CP["door_size"][0] / 2, CP["door_size"][1] / 2; rr = 0.02
# the door outline must stay on painted body below the beltline (the glass starts there): drop its
# centre if needed; the marker itself stays exactly on the spec point, inside the door.
DOOR_Z = min(CP["z"], BELT - CP["belt_clearance"] - hz)
for k in range(96):
    a = 2 * math.pi * k / 96
    cx_, cz_ = math.cos(a), math.sin(a)
    # rounded rectangle via superellipse
    dd = CP["d"] + hd * math.copysign(abs(cx_) ** 0.25, cx_)
    zz = DOOR_Z + hz * math.copysign(abs(cz_) ** 0.25, cz_)
    h = ray(B_BODY, (-3.0, dd, zz), (1, 0, 0))
    outline.append(h)
gv_, gf_ = [], []
for k, (p, n) in enumerate(outline):
    q = outline[(k + 1) % 96][0] - outline[k - 1][0]
    sdir = np.cross(np.array(n), np.array(q)); sdir /= np.linalg.norm(sdir) + 1e-12
    gv_.append(tuple(np.array(p) + np.array(n) * 0.0008 - sdir * CP["groove_width"] / 2))
    gv_.append(tuple(np.array(p) + np.array(n) * 0.0008 + sdir * CP["groove_width"] / 2))
gf_ = [(2 * k, 2 * ((k + 1) % 96), 2 * ((k + 1) % 96) + 1, 2 * k + 1) for k in range(96)]
groove = new_object("port_groove", [cb(v) for v in gv_], gf_, [MAT["groove"]])
orient_from_point(groove, INTERIOR)
marker = bpy.data.objects.new("charge_port", None)
marker.empty_display_type = "ARROWS"; marker.empty_display_size = 0.08
C_MRK.objects.link(marker)
nb = Vector((-cp_n[0], cp_n[1], cp_n[2]))
marker.matrix_world = Matrix.Translation(cb(cp_p)) @ Vector((0, 0, 1)).rotation_difference(nb).to_matrix().to_4x4()
marker["side"] = "car-left (x<0)"

# ============================================================== finish body_shell
join(body, [pillar_ob, liner, groove] + mirror_parts)
shade_smooth(body, BS["sharp_angle_deg"])
if BS.get("weighted_normals"):
    wn = body.modifiers.new("wn", "WEIGHTED_NORMAL"); wn.keep_sharp = True
    apply_modifiers(body)
    for p in body.data.polygons:
        p.use_smooth = True

# ============================================================== 2e) wheels
WS = ST["wheels"]
SEG = WS["segments"]


def revolve(profile, seg=SEG):
    """profile: list of (x, r) closed loop around +X axis -> verts, faces (local wheel coords)"""
    V, F = [], []
    m = len(profile)
    for s in range(seg):
        a = 2 * math.pi * s / seg
        for x, r in profile:
            V.append((x, r * math.cos(a), r * math.sin(a)))
    for s in range(seg):
        s2 = (s + 1) % seg
        for j in range(m):
            j2 = (j + 1) % m
            F.append((s * m + j, s * m + j2, s2 * m + j2, s2 * m + j))
    return V, F


def rounded_rect(x0, x1, r0, r1, rc, n=6):
    pts = []
    corners = [(x1 - rc, r1 - rc, 0), (x0 + rc, r1 - rc, 90), (x0 + rc, r0 + rc, 180), (x1 - rc, r0 + rc, 270)]
    for cx, cr, a0 in corners:
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + rc * math.cos(a), cr + rc * math.sin(a)))
    return pts


def mesh_from(name, V, F, mat, mirror_x, bevel=None):
    bm = bmesh.new()
    vs = [bm.verts.new(v) for v in V]
    for f in F:
        try: bm.faces.new([vs[i] for i in f])
        except ValueError: pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=bevel[0], segments=bevel[1], affect="EDGES", profile=0.5)
    if mirror_x:
        for v in bm.verts: v.co.x = -v.co.x
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); C_EXT.objects.link(ob)
    for p in me.polygons: p.use_smooth = True
    return ob


def merge_parts(parts):
    V, F = [], []
    for pv, pf in parts:
        o = len(V); V += pv; F += [tuple(i + o for i in f) for f in pf]
    return V, F


def spoke(alpha, r0, r1, w0, w1, x_hub, x_rim, depth):
    V = []
    for r, w, xc in ((r0, w0, x_hub), (r1, w1, x_rim)):
        cy, cz = r * math.cos(alpha), r * math.sin(alpha)
        ty, tz = -math.sin(alpha), math.cos(alpha)
        for dx in (-depth / 2, depth / 2):
            for sw in (-w / 2, w / 2):
                V.append((xc + dx, cy + ty * sw, cz + tz * sw))
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return V, F


wheel_objs = []
for key in ("FL", "FR", "RL", "RR"):
    w = W[key]
    c = w["centre"]; tw = w["tyre_width"]; rt = tyre_r(w); rr_ = w["rim_radius"]; rdisc = w["disc_radius"]
    mirror = c[0] > 0             # car-right wheels: outward is Blender -X
    emp = bpy.data.objects.new("wheel_" + key, None)
    emp.empty_display_type = "CIRCLE"; emp.empty_display_size = rt
    C_EXT.objects.link(emp)
    emp.location = cb(c)
    tyre = mesh_from("tyre_" + key, *revolve(rounded_rect(-tw / 2, tw / 2, rr_ - 0.004, rt, WS["tyre_corner_radius"], 8)), MAT["tyre"], mirror)
    x_face = tw / 2 - 0.03
    rim_parts = [revolve(rounded_rect(-tw / 2 + 0.012, x_face, rr_ - 0.016, rr_ - 0.006, 0.003, 2)),           # barrel
                 revolve(rounded_rect(x_face - 0.004, x_face + 0.016, rr_ - 0.02, rr_ + 0.004, 0.006, 3)),       # outer lip
                 revolve(rounded_rect(x_face, x_face + 0.022, 0.0, WS["cap_radius"] + 0.012, 0.006, 3), 48)]    # hub + plain cap
    for k in range(WS["spokes"]):
        a = 2 * math.pi * k / WS["spokes"]
        rim_parts.append(spoke(a, WS["cap_radius"], rr_ - 0.014, WS["spoke_width"][0], WS["spoke_width"][1],
                               x_face + 0.006, x_face - 0.004, WS["spoke_depth"]))
    rim = mesh_from("rim_" + key, *merge_parts(rim_parts), MAT["rim"], mirror)
    xd = -0.01
    disc = mesh_from("disc_" + key, *revolve(rounded_rect(xd - WS["disc_thickness"] / 2, xd + WS["disc_thickness"] / 2, 0.075, rdisc, 0.004, 2), 64),
                     MAT["disc"], mirror)
    cs = WS["caliper_size"]; ycal = (rdisc - 0.035) * (1 if key[0] == "F" else -1)   # +Y = rearward
    cal_v = [(xd + sx * cs[0] / 2, ycal + sy * cs[1] / 2, sz * cs[2] / 2) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    cal_f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    cal = mesh_from("caliper_" + key, cal_v, cal_f, MAT["caliper"], mirror, bevel=(0.018, 3))
    for part, rot in ((tyre, True), (rim, True), (disc, True), (cal, False)):
        part.parent = emp
        part["rotate"] = rot
    wheel_objs += [emp, tyre, rim, disc, cal]

# ============================================================== save + build info
for ob in list(scene.collection.objects):
    if ob.name.startswith("mirror_part"):
        bpy.data.objects.remove(ob)
for ob in (body, glass):
    if ob.name not in C_EXT.objects:
        C_EXT.objects.link(ob)
    if ob.name in scene.collection.objects:
        scene.collection.objects.unlink(ob)

info = dict(
    stations=len(STN), ring_vertices=KR, k_ws=K_WS, k_rg=K_RG, floor_open_d=[float(STN[K_F0]), float(STN[K_F1])],
    floor_open_width_ratio=BS["floor_opening_width_ratio"],
    frunk=dict(hole_x=FR["hole_half_width"], hole_d=[FR["hole_front_d"], HOLE_F_REAR], lid_rear_d=LID_F_REAR,
               recess_rear_d=REC_F_REAR, hinge=list(h_f), lid_front_d_at_x0=DFRONT[0.0],
               hole_poly=[list(map(float, p)) for p in np.concatenate([P_hole_f[:, 0], P_hole_f[-1, :], P_hole_f[::-1, -1], P_hole_f[0, ::-1]])],
               lid_poly=[list(map(float, p)) for p in np.concatenate([P_lid_f[:, 0], P_lid_f[-1, :], P_lid_f[::-1, -1], P_lid_f[0, ::-1]])]),
    trunk=dict(hinge=list(map(float, hp_t)), hole_xlim=list(map(float, XL_hole_t)), lid_xlim=list(map(float, XL_lid_t)),
               hole_s=[S_HOLE_T0, S_HOLE_T1], lid_s=[S_LID_T0, S_LID_T1],
               hole_poly=[list(map(float, p)) for p in np.concatenate([P_hole_t[:, 0], P_hole_t[-1, :], P_hole_t[::-1, -1], P_hole_t[0, ::-1]])],
               lid_poly=[list(map(float, p)) for p in np.concatenate([P_lid_t[:, 0], P_lid_t[-1, :], P_lid_t[::-1, -1], P_lid_t[0, ::-1]])]),
    arches=ARCHES, charge_port=dict(point=list(map(float, cp_p)), normal=list(map(float, cp_n)), door_centre_z=DOOR_Z),
    body_core_tris=BODY_CORE_TRIS,
)
os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
json.dump(info, open(BUILD_INFO, "w"), indent=1)
# write data blocks only (scene, collections, objects, meshes, materials ...): no window-manager /
# file-browser state, so the shipped file carries no local user paths
ids = set(bpy.data.scenes) | set(bpy.data.collections) | set(bpy.data.objects) | set(bpy.data.meshes) | \
      set(bpy.data.materials) | set(bpy.data.worlds)
bpy.data.libraries.write(OUT_BLEND, ids, path_remap="NONE", fake_user=False, compress=True)
print("BUILD_DONE", {o.name: tri_count(o) for o in scene.objects if o.type == "MESH"})
