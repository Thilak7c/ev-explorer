"""Stage 2.2/2.4 — internal parts, cabin and metadata on top of the body (2.4: compact crossover re-fit).

Input : model/build/ev_body.blend (from build_body.py), model/build/build_info.json,
        model/spec/style.json (+ reference_y.json for the axle numbers)
Every internal position in style.json is an expression of body anchors (axles, floor opening, underside, beltline,
windscreen base, liftgate hinge, charge port ...), resolved here, so the parts re-fit when the body changes.
Output: model/build/ev_car.blend (data-only save, no local paths)
Run   : blender.exe -b --factory-startup --python model/scripts/build_internals.py
Deterministic and rerunnable: starts from an empty scene, appends the body collections and rebuilds
only the internal collections.

Collections
  SKATEBOARD  stays on the ground in the exploded view (battery, frame, suspension, motors, shafts,
              wheels, HV cable)
  BODY        lifts off (the exterior incl. mirrors, liftgate, frunk/trunk tubs, heat pump, sub-trunk)
  CABIN       lifts with the body (floor, seats, dash, steering wheel, door inner panels, cargo cover)
  MARKERS     charge_port + anchor_<part> empties (callout points, parented to their part)

All geometry is designed in the CAR FRAME (x right+, d back from the nose, z up) and converted once.
"""
import bpy, bmesh, json, math, os
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
ST = json.load(open(os.path.join(MODEL, "spec", "style.json"), encoding="utf-8"))
REF = json.load(open(os.path.join(MODEL, "spec", "reference_y.json"), encoding="utf-8"))
INFO = json.load(open(os.path.join(MODEL, "build", "build_info.json"), encoding="utf-8"))
IN_BLEND = os.path.join(MODEL, "build", "ev_body.blend")
OUT_BLEND = os.path.join(MODEL, "build", "ev_car.blend")
SY, MD = ST["systems"], ST["metadata"]

# ============================================================== body anchors (car frame) + expression resolver
import ast
_CH, _SP, _SF = REF["chassis"], REF["side_profile_points"], REF["side_features"]
_F0, _F1 = INFO["floor_open_d"]
_bot = [r for r in REF["silhouettes"]["side_profile_centreline"] if _F0 <= r["d"] <= _F1]
ANC = dict(FA=_CH["front_axle_d"], RA=_CH["rear_axle_d"], AXZ=_CH["axle_height"], F0=_F0, F1=_F1,
         ZU=min(r["bottom_z"] for r in _bot),
         XIN=min(a["x_in"] for a in INFO["arches"].values()), XTI=REF["wheels"]["FL"]["tyre_x_inner"],
         DWS=_SP["windscreen_base"]["d"], DHG=INFO["liftgate"]["hinge"][1],
         HTB=min(p[2] for p in INFO["liftgate"]["hole_poly"]), BELT=_SP["beltline_z"], BD=_SP["b_pillar_d"],
         DCF=float(np.mean([p[0] for p in _SF["door_cut_front"]])),
         CPX=INFO["charge_port"]["point"][0], CPD=INFO["charge_port"]["point"][1], CPZ=INFO["charge_port"]["point"][2],
         HFR=INFO["frunk"]["hole_d"][0], HFRR=INFO["frunk"]["hole_d"][1], TAIL=4.0,
         GC=REF["ground_clearance"]["value"])
_allrows = REF["silhouettes"]["side_profile_centreline"]
_zb = lambda d0, d1: max(r["bottom_z"] for r in _allrows if d0 <= r["d"] <= d1)
ANC["XFE"] = INFO["floor_open_width_ratio"] * REF["overall"]["width_body_excl_mirrors"] / 2   # floor-opening half-width
ANC["ZBF"] = _zb(ANC["HFR"], ANC["FA"])                 # highest underside under the frunk well
ANC["ZBR"] = _zb(ANC["RA"], ANC["TAIL"] - 0.15)         # highest underside under the sub-trunk
ANC["FLZ"] = ANC["ZU"] + ST["internals"]["battery_pack"]["height"]
ANC["SEATZ"] = ANC["FLZ"] + ST["cabin"]["seat_raise"]


def _ev(expr):
    """arithmetic on anchor names only (+ - * / parentheses, numbers)"""
    def walk(n):
        if isinstance(n, ast.Expression): return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return float(n.value)
        if isinstance(n, ast.Name) and n.id in ANC: return float(ANC[n.id])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -walk(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            l, r = walk(n.left), walk(n.right)
            return l + r if isinstance(n.op, ast.Add) else l - r if isinstance(n.op, ast.Sub) else l * r if isinstance(n.op, ast.Mult) else l / r
        raise ValueError(f"bad anchor expression: {expr}")
    return walk(ast.parse(expr, mode="eval"))


def resolve(v, key=""):
    if isinstance(v, dict):
        return {k: (x if k.startswith("_") or k.endswith("note") else resolve(x, k)) for k, x in v.items()}
    if isinstance(v, list):
        return [resolve(x, key) for x in v]
    if isinstance(v, str) and key not in ("color",):
        try: return _ev(v)
        except (ValueError, SyntaxError): return v
    return v


IN, CA = resolve(ST["internals"]), resolve(ST["cabin"])
print("ANCHORS", {k: round(v, 4) for k, v in ANC.items()})
DRIVE_SIGN = -1.0 if ST.get("drive_side", "left") == "left" else 1.0       # car-left = x < 0


# ============================================================== frames / small helpers
def cb(x, d, z):
    return Vector((-x, d - 2.0, z))


def to_car(v):
    return Vector((-v[0], v[1] + 2.0, v[2]))


def srgb_to_lin(h):
    h = h.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def lighten(h, f):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{int(round(v + (255 - v) * f)):02X}" for v in c)


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ============================================================== scene: empty + appended body
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
with bpy.data.libraries.load(IN_BLEND, link=False) as (src, dst):
    dst.collections = [c for c in src.collections if c in ("EXTERIOR", "MARKERS")]
for c in dst.collections:
    scene.collection.children.link(c)
bpy.context.view_layer.update()                       # world matrices of the appended (parented / hinged) objects
C_BODY = bpy.data.collections["EXTERIOR"]; C_BODY.name = "BODY"
C_MRK = bpy.data.collections["MARKERS"]
C_SKB = bpy.data.collections.new("SKATEBOARD"); scene.collection.children.link(C_SKB)
C_CAB = bpy.data.collections.new("CABIN"); scene.collection.children.link(C_CAB)
OBJ = bpy.data.objects

# old placeholder goes: the real cabin replaces it
if "cabin_backdrop" in OBJ:
    me = OBJ["cabin_backdrop"].data
    bpy.data.objects.remove(OBJ["cabin_backdrop"]); bpy.data.meshes.remove(me)
    if "interior_dark" in bpy.data.materials and bpy.data.materials["interior_dark"].users == 0:
        bpy.data.materials.remove(bpy.data.materials["interior_dark"])

# wheels (empties + children) -> SKATEBOARD
for k in ("FL", "FR", "RL", "RR"):
    emp = OBJ["wheel_" + k]
    for o in [emp] + list(emp.children):
        for c in list(o.users_collection):
            c.objects.unlink(o)
        C_SKB.objects.link(o)


def bvh_of(obs):
    V, F = [], []
    for ob in obs:
        M = ob.matrix_world; o = len(V)
        V += [M @ v.co for v in ob.data.vertices]
        F += [tuple(i + o for i in p.vertices) for p in ob.data.polygons]
    return BVHTree.FromPolygons(V, F)


T_BODY = bvh_of([OBJ["body_shell"]])
T_SKIN = bvh_of([OBJ["body_shell"], OBJ["glass"]])


def ray_z(tree, x, d, z0, up):
    h = tree.ray_cast(cb(x, d, z0), Vector((0, 0, 1 if up else -1)))
    return h[0].z if h[0] is not None else None


def ray_x(tree, d, z, side, x0=0.0):
    """distance |x| to the first surface hit going outward from x0 (side +1 = car right)"""
    h = tree.ray_cast(cb(x0, d, z), Vector((-side, 0, 0)))
    return abs(h[0].x) if h[0] is not None else None


# ============================================================== materials (one per new part)
def make_mat(name, hexcol, rough=None):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    col = srgb_to_lin(hexcol)
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Metallic"].default_value = 0.0
    b.inputs["Roughness"].default_value = SY["satin_roughness"] if rough is None else rough
    m.diffuse_color = (*col, 1)
    return m


# ============================================================== mesh building (car frame)
class MB:
    """mesh builder in car coordinates; faces carry a material index"""
    def __init__(self):
        self.V, self.F, self.M = [], [], []

    def add(self, V, F, m=0):
        o = len(self.V)
        self.V += [tuple(v) for v in V]
        self.F += [tuple(i + o for i in f) for f in F]
        self.M += [m] * len(F)
        return self


def bm_to_vf(bm):
    bm.verts.index_update()
    return [tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces]


def rbox(c, size, r, seg=3, R=None):
    """rounded box: centre c (car), size (x, d, z), bevel radius r, optional 3x3 rotation (car frame)"""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    r = min(r, 0.49 * min(size))
    if r > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=r, segments=seg, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    V, F = bm_to_vf(bm); bm.free()
    R = R or Matrix.Identity(3)
    return [tuple(Vector(c) + R @ Vector(v)) for v in V], F


def ring_frame(axis):
    a = Vector(axis).normalized()
    t = Vector((0, 0, 1)) if abs(a.z) < 0.9 else Vector((1, 0, 0))
    u = a.cross(t).normalized(); w = a.cross(u).normalized()
    return a, u, w


def cyl(p0, p1, r, n=16, r1=None):
    """capped cylinder between two car-frame points"""
    p0, p1 = Vector(p0), Vector(p1)
    a, u, w = ring_frame(p1 - p0)
    r1 = r if r1 is None else r1
    V = []
    for p, rr in ((p0, r), (p1, r1)):
        for i in range(n):
            t = 2 * math.pi * i / n
            V.append(tuple(p + (u * math.cos(t) + w * math.sin(t)) * rr))
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    F += [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    return V, F


def revolve_x(profile, n, c):
    """surface of revolution around the car x axis through c; profile = [(x_offset, radius)], closed by caps"""
    V, F = [], []
    m = len(profile)
    for i in range(n):
        t = 2 * math.pi * i / n
        for (xo, rr) in profile:
            V.append((c[0] + xo, c[1] + rr * math.cos(t), c[2] + rr * math.sin(t)))
    for i in range(n):
        j = (i + 1) % n
        for k in range(m - 1):
            F.append((i * m + k, j * m + k, j * m + k + 1, i * m + k + 1))
    F.append(tuple(i * m for i in reversed(range(n))))
    F.append(tuple(i * m + m - 1 for i in range(n)))
    return V, F


def rounded_profile(x0, x1, r, rr, seg=4):
    """(x, radius) profile of a cylinder of radius r from x0 to x1 with rounded end edges rr"""
    pts = []
    for k in range(seg + 1):
        a = math.pi / 2 * k / seg
        pts.append((x0 + rr - rr * math.cos(a), r - rr + rr * math.sin(a)))
    for k in range(seg + 1):
        a = math.pi / 2 * k / seg
        pts.append((x1 - rr + rr * math.sin(a), r - rr + rr * math.cos(a)))
    return pts


def catmull(pts, per=8, closed=False):
    P = [Vector(p) for p in pts]
    if closed:
        P = [P[-1]] + P + [P[0], P[1]]
    else:
        P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(per):
            t = k / per
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(P[-2])
    return out


def tube(path, r, n=12, closed=False, caps=True):
    """tube along a polyline (parallel-transport frames)"""
    P = [Vector(p) for p in path]
    m = len(P)
    T = []
    for i in range(m):
        if closed:
            t = P[(i + 1) % m] - P[i - 1]
        else:
            t = P[min(i + 1, m - 1)] - P[max(i - 1, 0)]
        T.append(t.normalized())
    _, u, _ = ring_frame(T[0])
    V = []
    for i in range(m):
        if i:
            u = (u - T[i] * u.dot(T[i])).normalized()
        w = T[i].cross(u)
        for k in range(n):
            a = 2 * math.pi * k / n
            V.append(tuple(P[i] + (u * math.cos(a) + w * math.sin(a)) * r))
    F = []
    rows = m if closed else m - 1
    for i in range(rows):
        j = (i + 1) % m
        for k in range(n):
            F.append((i * n + k, i * n + (k + 1) % n, j * n + (k + 1) % n, j * n + k))
    if caps and not closed:
        F.append(tuple(reversed(range(n)))); F.append(tuple((m - 1) * n + k for k in range(n)))
    return V, F


def loft(loops, closed=True):
    N = len(loops[0]); V = [tuple(p) for L in loops for p in L]; F = []
    for r in range(len(loops) - 1):
        for i in range(N if closed else N - 1):
            j = (i + 1) % N
            F.append((r * N + i, r * N + j, (r + 1) * N + j, (r + 1) * N + i))
    return V, F


def rr_outline(x_half, d0, d1, r_front, r_rear, n=24):
    """rounded rectangle in plan (x, d), counter-clockwise starting at the front-right corner region"""
    pts = []
    corners = [((x_half - r_front, d0 + r_front), r_front, -90, 0),     # front-right (car +x)
               ((x_half - r_rear, d1 - r_rear), r_rear, 0, 90),         # rear-right
               ((-x_half + r_rear, d1 - r_rear), r_rear, 90, 180),      # rear-left
               ((-x_half + r_front, d0 + r_front), r_front, 180, 270)]  # front-left
    for (cx, cd), rr, a0, a1 in corners:
        for k in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * k / n)
            pts.append((cx + rr * math.cos(a), cd + rr * math.sin(a)))
    return pts


def polar_sample(poly, centre, thetas, zfun=None):
    """intersect rays from centre (plan x,d) with a closed polygon; poly items (x, d[, z]); returns (x, d, z)"""
    P = [tuple(p) for p in poly]; n = len(P); out = []
    cx, cd = centre
    for th in thetas:
        dx, dd = math.cos(th), math.sin(th)
        best = None
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            ex, ed = b[0] - a[0], b[1] - a[1]
            den = dx * ed - dd * ex
            if abs(den) < 1e-12:
                continue
            t = ((a[0] - cx) * ed - (a[1] - cd) * ex) / den
            s = ((a[0] - cx) * dd - (a[1] - cd) * dx) / den
            if t > 0 and -1e-9 <= s <= 1 + 1e-9 and (best is None or t > best[0]):
                z = (a[2] + (b[2] - a[2]) * s) if len(a) > 2 else 0.0
                best = (t, cx + dx * t, cd + dd * t, z)
        x, d, z = best[1], best[2], best[3]
        out.append((x, d, zfun(x, d, z) if zfun else z))
    return out


def to_object(name, mb, mats, coll, smooth=True, sharp_deg=40, outward=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(cb(*v)) for v in mb.V], [], mb.F)
    me.update()
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", mb.M)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    if outward:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if smooth:
        lim = math.radians(sharp_deg)
        for f in bm.faces:
            f.smooth = True
        for e in bm.edges:
            e.smooth = not (len(e.link_faces) == 2 and e.calc_face_angle(0) > lim)
    bm.to_mesh(me); me.update(); bm.free()
    return ob


def orient_to(ob, pred):
    """open surfaces: flip faces whose normal disagrees with pred(face_centre_car, normal_car) > 0"""
    bm = bmesh.new(); bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    score = sum(pred(to_car(f.calc_center_median()), Vector((-f.normal.x, f.normal.y, f.normal.z))) * f.calc_area() for f in bm.faces)
    if score < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(ob.data); ob.data.update(); bm.free()


def solidify(ob, thickness, offset=-1.0, mat_offset=0, rim_offset=0):
    md = ob.modifiers.new("solid", "SOLIDIFY")
    md.thickness = thickness; md.offset = offset; md.use_even_offset = False; md.use_quality_normals = True
    md.material_offset = mat_offset; md.material_offset_rim = rim_offset
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data; ob.modifiers.clear(); ob.data = me; me.name = old.name
    bpy.data.meshes.remove(old)


def set_origin(ob, p_car):
    M = Matrix.Translation(cb(*p_car))
    ob.data.transform(M.inverted() @ ob.matrix_world)
    ob.matrix_world = M


MAT = {}


def mat(part, system_hex, rough=None):
    MAT[part] = make_mat("mat_" + part, system_hex, rough)
    return MAT[part]


# ============================================================== SKATEBOARD
BV = IN["bevel"]
# ---- a) battery pack: slab in the open floor, width follows the floor-opening edge (measured on body_shell)
bm_ = bmesh.new(); bm_.from_mesh(OBJ["body_shell"].data)
_zf = ANC["ZU"] + 0.06                                  # floor-opening edge lies just above the underside
edge_pts = sorted({(round(v.co.y + 2.0, 4), abs(v.co.x)) for e in bm_.edges if e.is_boundary for v in e.verts if v.co.z < _zf})
side_z = sorted({(round(v.co.y + 2.0, 4), v.co.z) for e in bm_.edges if e.is_boundary for v in e.verts if v.co.z < _zf and abs(v.co.x) > 0.3})
bm_.free()
ED = np.array(edge_pts)
EZ = np.array(side_z)


def floor_edge_z(d, win=0.03):
    """height of the sill's inner (floor-opening) edge at d; the pack bottom follows it so no side strip shows"""
    m = (EZ[:, 0] > d - win) & (EZ[:, 0] < d + win)
    return float(EZ[m, 1].min()) if m.any() else float(np.interp(d, EZ[:, 0], EZ[:, 1]))
BP = IN["battery_pack"]
FO = INFO["floor_open_d"]


def floor_edge(d, win=0.03):
    m = (ED[:, 0] > d - win) & (ED[:, 0] < d + win)
    return float(ED[m, 1].min()) if m.any() else float(np.interp(d, ED[:, 0], ED[:, 1]))


bd0, bd1 = BP["d"][0] + BP["end_inset"], BP["d"][1] - BP["end_inset"]
bz0, bz1 = BP["z"][0], BP["z"][1] - BP["module_height"]
rcB = BV


def rr_section(hw, z0, z1, rc, nseg=4):
    """rounded rectangle in the x-z plane (closed loop)"""
    pts = []
    for (cx, cz, a0) in ((hw - rc, z0 + rc, -90), (hw - rc, z1 - rc, 0), (-hw + rc, z1 - rc, 90), (-hw + rc, z0 + rc, 180)):
        for k in range(nseg + 1):
            a = math.radians(a0 + 90 * k / nseg)
            pts.append((cx + rc * math.cos(a), cz + rc * math.sin(a)))
    return pts


def slab_loft(ds, hw_fun, z0, z1, rc, end_round=True):
    """slab lofted along d from rounded x-z sections; rounded ends; capped (z0 may be a function of d)"""
    loops = []
    z0f = z0 if callable(z0) else (lambda d, _z=z0: _z)
    for d in ds:
        z0 = z0f(d)
        t = min(d - ds[0], ds[-1] - d)
        e = rc - math.sqrt(max(0.0, rc * rc - (rc - t) ** 2)) if (end_round and t < rc) else 0.0
        hw = hw_fun(d) - e
        sec = rr_section(hw, z0 + e, z1 - e, max(rc - e, 1e-4))
        loops.append([(x, d, z) for x, z in sec])
    V, F = loft(loops)
    N = len(loops[0])
    F.append(tuple(reversed(range(N)))); F.append(tuple((len(loops) - 1) * N + i for i in range(N)))
    return V, F


def end_dense(a, b, step, rc, n_end=5):
    core = list(np.arange(a + rc, b - rc, step))
    ends = [a + rc * (1 - math.cos(math.pi / 2 * k / n_end)) for k in range(n_end)]
    ends_b = [b - rc * (1 - math.cos(math.pi / 2 * k / n_end)) for k in range(n_end)][::-1]
    return sorted(set([round(v, 6) for v in ends + core + ends_b]))


ds_b = end_dense(bd0, bd1, 0.05, rcB)
hwB = lambda d: floor_edge(d) - BP["floor_edge_clearance"]
bzB = (lambda d: max(bz0, floor_edge_z(d) + BP["bottom_vs_sill_edge"])) if BP.get("bottom_follows_sill_edge") else bz0
mb = MB().add(*slab_loft(ds_b, hwB, bzB, bz1, rcB), 0)
# module grid: shallow raised tiles (no count implied)
nr, nc, gp = BP["module_rows"], BP["module_cols"], BP["module_gap"]
hw_min = min(hwB(d) for d in ds_b)
tw = (2 * (hw_min - gp) - (nc - 1) * gp) / nc
tl = ((bd1 - bd0 - 2 * gp) - (nr - 1) * gp) / nr
for i in range(nr):
    for j in range(nc):
        cx = -hw_min + gp + tw / 2 + j * (tw + gp)
        cd = bd0 + gp + tl / 2 + i * (tl + gp)
        mb.add(*rbox((cx, cd, bz1 + BP["module_height"] / 2 - 0.001), (tw, tl, BP["module_height"] + 0.002), 0.004, 2), 1)
for xc in BP["connectors"]["x"]:
    sz = BP["connectors"]["size"]
    mb.add(*rbox((xc, bd0 - sz[1] / 2 + 0.004, BP["connectors"]["z"]), sz, 0.008, 2), 2)
battery = to_object("battery_pack", mb, [mat("battery_pack", SY["battery"]), mat("battery_pack_modules", lighten(SY["battery"], 0.18)),
                                         mat("battery_pack_connectors", SY["hv_cable"])], C_SKB)

# ---- b) skateboard frame
SF = IN["skateboard_frame"]
mb = MB()
x0, x1 = SF["rail_x"]; z0, z1 = SF["rail_z"]
for s in (-1, 1):
    mb.add(*rbox((s * (x0 + x1) / 2, sum(SF["rail_d"]) / 2, (z0 + z1) / 2), (x1 - x0, SF["rail_d"][1] - SF["rail_d"][0], z1 - z0), 0.012))
for cr in (SF["front_cross"], SF["rear_cross"]):
    mb.add(*rbox((0, sum(cr["d"]) / 2, sum(cr["z"]) / 2), (2 * x1, cr["d"][1] - cr["d"][0], cr["z"][1] - cr["z"][0]), 0.012))
cx0, cx1 = SF["cradle_x"]
for dd, zz in ((SF["front_cradle_d"], SF["cradle_z"]), (SF["rear_cradle_d"], SF["rear_cradle_z"])):
    for s in (-1, 1):
        mb.add(*rbox((s * (cx0 + cx1) / 2, sum(dd) / 2, sum(zz) / 2), (cx1 - cx0, dd[1] - dd[0], zz[1] - zz[0]), 0.012))
frame = to_object("skateboard_frame", mb, [mat("frame", SY["structure"])], C_SKB)

# ---- d/e) motors (drive units): motor cylinder along x, gearbox on the car-right side, inverter on top
motors = {}
for key, axle in (("motor_front", "front"), ("motor_rear", "rear")):
    M_ = IN[key]
    d, z, r, L = M_["d"], M_["z"], M_["r"], M_["length"]
    mb = MB()
    mb.add(*revolve_x(rounded_profile(-L / 2, L / 2, r, 0.02), 40, (0, d, z)))
    g = M_["gearbox"]
    mb.add(*rbox((L / 2 + g[0] / 2 - 0.005, d, z), g, 0.02))
    mb.add(*revolve_x(rounded_profile(-0.03, 0.03, 0.05, 0.01), 24, (L / 2 + g[0] + 0.02, d, z)))   # output flange
    iv = M_["inverter"]
    mb.add(*rbox((0, d + M_["inverter_d_offset"], z + r + iv[2] / 2 - 0.004), iv, 0.015))
    ob = to_object(key, mb, [mat(key, SY["drive"])], C_SKB)
    motors[key] = ob

# ---- f) halfshafts, c) suspension
SU = IN["suspension"]
W = REF["wheels"]
shafts, susp = {}, {}
for k in ("FL", "FR", "RL", "RR"):
    c = W[k]["centre"]; s = 1.0 if c[0] > 0 else -1.0
    front = k[0] == "F"
    A = c[1]; t = 1.0 if front else -1.0
    mkey = "motor_front" if front else "motor_rear"
    M_ = IN[mkey]
    x_in = (M_["length"] / 2 + M_["gearbox"][0] + 0.04) if s > 0 else M_["length"] / 2
    mb = MB().add(*cyl((s * x_in, A, c[2]), (s * SU["knuckle_x"], A, c[2]), IN["halfshaft_r"], 14))
    mb.add(*revolve_x(rounded_profile(-0.035, 0.035, 0.032, 0.01), 18, (s * (SU["knuckle_x"] - 0.06), A, c[2])))  # outer boot
    mb.add(*revolve_x(rounded_profile(-0.03, 0.03, 0.03, 0.01), 18, (s * (x_in + 0.03), A, c[2])))               # inner boot
    shafts[k] = to_object("halfshaft_" + k, mb, [MAT.get("frame") or mat("frame", SY["structure"])], C_SKB)
    lz = SU["lower_in"][2] if front else SU["lower_z_rear"]
    lo_out = SU["lower_out_z"] if front else SU["lower_z_rear"] + 0.005
    mb = MB()
    p_li = (s * SU["lower_in"][0], A + t * SU["lower_in"][1], lz); p_lo = (s * SU["knuckle_x"], A, lo_out)
    p_ui = (s * SU["upper_in"][0], A + t * SU["upper_in"][1], SU["upper_in"][2]); p_uo = (s * (SU["knuckle_x"] - 0.02), A, SU["upper_out_z"])
    mb.add(*cyl(p_li, p_lo, SU["link_r"], 12)); mb.add(*cyl(p_ui, p_uo, SU["link_r"], 12))
    for p in (p_li, p_ui):
        mb.add(*rbox(p, (0.04, 0.04, 0.04), 0.012, 2))
    # knuckle: short upright between the link ends (sits inside the wheel)
    mb.add(*cyl((s * SU["knuckle_x"], A, lo_out - 0.02), (s * (SU["knuckle_x"] - 0.02), A, SU["upper_out_z"] + 0.02), 0.022, 12))
    cz0, cz1 = SU["coil_z"]; cd = A + t * SU["coil_d_off"]
    mb.add(*cyl((s * SU["coil_x"], cd, cz0), (s * SU["coil_x"], cd, cz1), SU["coil_r"] * 0.45, 12))            # damper rod
    mb.add(*cyl((s * SU["coil_x"], cd, cz0 + 0.06), (s * SU["coil_x"], cd, cz1 - 0.04), SU["coil_r"], 18))       # spring body
    susp[k] = to_object("suspension_" + k, mb, [MAT["frame"]], C_SKB)

# ---- h) HV charge cable: port (inside the body side) -> rear edge of the battery pack
# split at a vertical plug just inside the rear quarter: the body piece lifts straight off the skateboard piece
HV = IN["hv_cable"]
J, PL = HV["joint"], HV["plug"]
mb_b = MB().add(*tube(catmull(HV["path_body"], per=10), HV["r"], 12))
mb_b.add(*cyl((J[0], J[1], J[2] + PL["gap"] / 2), (J[0], J[1], J[2] + PL["gap"] / 2 + PL["len"]), PL["r"], 16), 1)
hv_body = to_object("hv_cable_body", mb_b, [mat("hv_cable_body", SY["hv_cable"]), mat("hv_cable_body_plug", SY["structure"])], C_BODY, sharp_deg=80)
mb_s = MB().add(*tube(catmull(HV["path_skateboard"], per=10), HV["r"], 12))
mb_s.add(*cyl((J[0], J[1], J[2] - PL["gap"] / 2 - PL["len"]), (J[0], J[1], J[2] - PL["gap"] / 2), PL["r"] * 1.1, 16), 1)
hv = to_object("hv_cable_skateboard", mb_s, [mat("hv_cable_skateboard", SY["hv_cable"]), mat("hv_cable_skateboard_plug", SY["structure"])], C_SKB, sharp_deg=80)

# ============================================================== BODY additions
TW = None


def tub_surface(loops, floor_loop=None, floor_z=None):
    V, F = loft(loops)
    if floor_loop is not None:
        N = len(loops[0]); base = len(V)
        cx = sum(p[0] for p in floor_loop) / len(floor_loop); cd = sum(p[1] for p in floor_loop) / len(floor_loop)
        V = V + [(cx, cd, floor_z)]
        last = (len(loops) - 1) * N
        F += [(last + i, last + (i + 1) % N, base) for i in range(N)]
    return V, F


CAR_C = cb(0.0, 2.0, 0.45)


T_LID = {"frunk": bvh_of([OBJ["frunk_lid"]]), "liftgate": bvh_of([OBJ["liftgate"], OBJ["lights_rear_lid"]])}


def ledge_point(p, c3, push, below, lid):
    """hole-edge point p (stored at the outer-surface level) -> point on the recess ledge `push` outside the hole,
    `below` under it. Direction = the closed lid's normal there (works on the flat bonnet and the steep tail)."""
    q = cb(*p)
    _, n, _, _ = T_LID[lid].find_nearest(q)
    if n.dot(q - CAR_C) < 0:
        n = -n
    if abs(n.z) < IN["steep_lid_nz"]:
        # steep tail face: the recess ledge there is a horizontal step under the lid edge -> keep the rim
        # just inside the hole's flange, no lip
        push = IN["steep_rim_inset"]
    u = cb(*p) - cb(*c3); u = (u - n * u.dot(n)).normalized()
    q = q + u * push
    h = T_BODY.ray_cast(q + n * 0.05, -n, 0.2)
    hit = h[0] if h[0] is not None else T_BODY.find_nearest(q)[0]
    return tuple(to_car(hit - n * below))


def skin_runs(loop, push0, lip_w, below, lid, drop):
    """hole loop -> (rim loop under the recess ledge just outside the hole's downturned flange,
    the same loop dropped below the flange, lip loop further out under the ledge)"""
    c3 = sum((Vector(p) for p in loop), Vector()) / len(loop)
    edge = [ledge_point(p, c3, push0, below, lid) for p in loop]
    low = [ledge_point(p, c3, push0, below + drop, lid) for p in loop]
    lip = [ledge_point(p, c3, push0 + lip_w, below, lid) for p in loop]
    return edge, low, lip


def hole_loop_car(key):
    return [(p[0], p[1], p[2]) for p in INFO[key]["hole_poly"]]


NTH = 160
THETAS = [2 * math.pi * i / NTH for i in range(NTH)]

# ---- i) frunk tub (stepped): inner surface built from polar-sampled loops, then solidified outward
FT = IN["frunk_tub"]; wt = FT["wall"]; rcf = FT["corner_r"]
dp, sh = FT["deep"], FT["shelf"]
CEN_F = (0.0, (dp["d"][0] + dp["d"][1]) / 2)          # inside every loop (incl. the deep well)
hole_f = hole_loop_car("frunk")
HE_f, HD_f, HL_f = skin_runs(hole_f, FT["flange_clear"], FT["lip_width"], FT["lip_below_skin"], "frunk", FT["flange_drop"])
L0 = polar_sample(HE_f, CEN_F, THETAS)
L0b = polar_sample(HD_f, CEN_F, THETAS)
Llip = polar_sample(HL_f, CEN_F, THETAS)
A_x, A_d0, A_d1 = sh["x"] - wt, dp["d"][0] + wt, sh["d"][1] - wt                 # inner cavity (outer dims - wall)
B_x, B_d1 = dp["x"] - wt, dp["d"][1] - wt
zf_sh, zf_dp = sh["floor_z"], dp["floor_z"]
rr_ = 0.03


def A_loop(shrink, z, zfun=None, front_shrink=0.0):
    return polar_sample([(p[0], p[1], z) for p in rr_outline(A_x - shrink, A_d0 + front_shrink, A_d1 - shrink, max(rcf - shrink, 0.006), max(rcf - shrink, 0.006))],
                        CEN_F, THETAS, zfun)


def B_loop(grow, z, front_shrink=0.0):
    return polar_sample([(p[0], p[1], z) for p in rr_outline(B_x + grow, A_d0 + front_shrink, B_d1 + grow, max(rcf + grow, 0.006), max(rcf + grow, 0.006))],
                        CEN_F, THETAS)


L1 = A_loop(0.0, 0.0, zfun=lambda x, d, z: 0.0)
L1 = [(p[0], p[1], q[2] - FT["rim_below_hole"]) for p, q in zip(L1, L0b)]
c45 = 1 - math.cos(math.pi / 4)
loops = [Llip, L0, L0b, L1,
         A_loop(0, zf_sh + rr_), A_loop(rr_ * c45, zf_sh + rr_ * c45), A_loop(rr_, zf_sh),
         B_loop(rr_, zf_sh), B_loop(rr_ * c45, zf_sh - rr_ * c45), B_loop(0, zf_sh - rr_),
         B_loop(0, zf_dp + rr_), B_loop(-rr_ * c45, zf_dp + rr_ * c45, rr_ * c45), B_loop(-rr_, zf_dp, rr_)]
V, F = tub_surface(loops, loops[-1], zf_dp)
frunk_tub = to_object("frunk_tub", MB().add(V, F, 1), [mat("frunk_tub", SY["storage"]), mat("frunk_tub_inner", lighten(SY["storage"], SY["inner_lighten"]))],
                      C_BODY, outward=False)
orient_to(frunk_tub, lambda c, n: n.z if c.z < sh["floor_z"] + 0.08 and (abs(c.x) < 0.4) else 0.0)          # floors face up (into the cavity)
solidify(frunk_tub, wt, -1.0, mat_offset=-1, rim_offset=-1)

# ---- j) heat pump behind the frunk tub's rear wall
HP = IN["heat_pump"]
hx, (hd0, hd1), (hz0, hz1) = HP["x"], HP["d"], HP["z"]
mb = MB().add(*rbox((0, (hd0 + hd1) / 2, (hz0 + hz1) / 2), (2 * hx, hd1 - hd0, hz1 - hz0), 0.02))
for s, zz in ((-1, hz0 + 0.73 * (hz1 - hz0)), (1, hz0 + 0.27 * (hz1 - hz0))):
    mb.add(*cyl((s * (hx - 0.01), (hd0 + hd1) / 2, zz), (s * (hx + 0.05), (hd0 + hd1) / 2, zz), HP["pipe_r"], 14))
    mb.add(*cyl((s * (hx + 0.045), (hd0 + hd1) / 2, zz), (s * (hx + 0.06), (hd0 + hd1) / 2, zz), HP["pipe_r"] * 1.4, 14))
heat_pump = to_object("heat_pump", mb, [mat("heat_pump", SY["thermal"])], C_BODY)
heat_pump["note"] = HP["note"]

# ---- k) trunk tub (cargo well) under the liftgate: open top at the liftgate opening's bottom edge
TT = IN["trunk_tub"]; wt_t = TT["wall"]
hole_t = hole_loop_car("liftgate")
HT = np.array(hole_t)
CEN_T = (0.0, (TT["d"][0] + TT["d"][1]) / 2)
# hole_poly order (build_body): front run (x left->right) 0..40, right side 41..130, bottom run 131..171, left side 172..261
NXH = 41; NSIDE = 90
I_B0, I_B1 = NXH + NSIDE, NXH + NSIDE + NXH
HE_t, HD_t, HL_t = skin_runs(hole_t, TT["flange_clear"], TT["lip_width"], TT["lip_below_skin"], "liftgate", TT["flange_drop"])
TA_x, TA_d0, TA_d1 = TT["x"] - wt_t, TT["d"][0] + wt_t, TT["d"][1] - wt_t
ST_ = IN["sub_trunk"]
SB_x, SB_d0, SB_d1 = ST_["x"], ST_["d"][0], ST_["d"][1]          # sub-trunk OUTER = trunk-floor hole
rim_b = HE_t[I_B0:I_B1]                                         # rim under the liftgate's bottom edge (x right -> left)
Z_TOP = min(p[2] for p in rim_b) - TT["top_below_opening"]
xr = max(p[0] for p in rim_b); xl_ = min(p[0] for p in rim_b)
d_rim = lambda xx: float(np.interp(xx, sorted(p[0] for p in rim_b), [p[1] for p in sorted(rim_b)]))
front_run = [(x, TA_d0, Z_TOP) for x in np.linspace(-TA_x, TA_x, 41)]
side_r = [(TA_x + (xr - TA_x) * smoothstep(t), TA_d0 + (d_rim(xr) - 0.01 - TA_d0) * t, Z_TOP) for t in np.linspace(0, 1, 30)[1:-1]]
side_l = [(-TA_x - (-xl_ - TA_x) * smoothstep(t), TA_d0 + (d_rim(xl_) - 0.01 - TA_d0) * t, Z_TOP) for t in np.linspace(1, 0, 30)[1:-1]]


def tub_loop(rim):
    return polar_sample(front_run + side_r + list(rim) + side_l, CEN_T, THETAS)


T0 = tub_loop(rim_b)
Tlip = tub_loop(HL_t[I_B0:I_B1])
T0b = tub_loop(HD_t[I_B0:I_B1])
hole_mask = [p[1] > min(q[1] for q in rim_b) - 0.001 and p[2] > Z_TOP + 0.001 for p in T0]
Tlip = [lp if m else p for lp, p, m in zip(Tlip, T0, hole_mask)]                  # lip only along the opening
T0b = [q if m else (p[0], p[1], p[2] - 0.001) for p, q, m in zip(T0, T0b, hole_mask)]


def shrink_t(loop, delta, zf):
    """plan offset toward the tub centre (radial from CEN_T); z from zf(point)"""
    out = []
    for p in loop:
        v = Vector((p[0] - CEN_T[0], p[1] - CEN_T[1])); v.normalize()
        out.append((p[0] - v.x * delta, p[1] - v.y * delta, zf(p)))
    return out


DT = TT["wall_inset"]
T1 = [(q[0], q[1], q[2]) for q in shrink_t(T0b, DT, lambda p: p[2] - 0.02)]
T1 = [(t[0], t[1], t[2]) if m else (t[0], t[1], p[2] - 0.004) for t, p, m in zip(T1, T0b, hole_mask)]


def tail_hw(d, z):
    h = ray_x(T_BODY, d, z, 1)
    return h if h is not None else 9.0


TB_loop = lambda grow, z: polar_sample([(p[0], p[1], z) for p in rr_outline(SB_x + grow, SB_d0 - grow, SB_d1 + grow, max(ST_["corner_r"] + grow, 0.006),
                                                                             max(ST_["corner_r"] + grow, 0.006), 30)], CEN_T, THETAS)
zf_t = TT["floor_z"]
loops_t = [Tlip, T0, T0b, T1, shrink_t(T0b, DT, lambda p: zf_t + rr_), shrink_t(T0b, DT + rr_ * c45, lambda p: zf_t + rr_ * c45),
           shrink_t(T0b, DT + rr_, lambda p: zf_t), TB_loop(0.0, zf_t)]
V, F = loft(loops_t)
trunk_tub = to_object("trunk_tub", MB().add(V, F, 1), [mat("trunk_tub", SY["storage"]), mat("trunk_tub_inner", lighten(SY["storage"], SY["inner_lighten"]))],
                      C_BODY, outward=False)
orient_to(trunk_tub, lambda c, n: n.z if (c.z < zf_t + 0.04 and abs(c.x) < 0.4) else 0.0)
solidify(trunk_tub, wt_t, -1.0, mat_offset=-1, rim_offset=-1)

# ---- l) sub-trunk well behind motor_rear + its lid
S_in = lambda grow, z: TB_loop(grow - ST_["wall"], z)
zs_f = ST_["floor_z"]
loops_s = [S_in(ST_["wall"] + ST_["lip_width"], zf_t - wt_t - 0.001), S_in(ST_["wall"], zf_t - wt_t - 0.001),
           S_in(0, zf_t), S_in(0, zs_f + rr_), S_in(-rr_ * c45, zs_f + rr_ * c45), S_in(-rr_, zs_f)]
# the lip ring sits under the trunk floor; the wall rises through the floor hole flush to its top
loops_s = [loops_s[0], loops_s[1], S_in(0, zf_t - wt_t - 0.001)] + loops_s[2:]
V, F = tub_surface(loops_s, loops_s[-1], zs_f)
sub_trunk = to_object("sub_trunk", MB().add(V, F, 1), [mat("sub_trunk", lighten(SY["storage"], 0.08)), mat("sub_trunk_inner", lighten(SY["storage"], SY["inner_lighten"] + 0.08))],
                      C_BODY, outward=False)
orient_to(sub_trunk, lambda c, n: n.z if (c.z < 0.4 and abs(c.x) < 0.3) else 0.0)
solidify(sub_trunk, ST_["wall"], -1.0, mat_offset=-1, rim_offset=-1)
ov = ST_["lid_overlap"]
lid_ol = rr_outline(SB_x + ov, SB_d0 - ov, SB_d1 + ov, ST_["corner_r"] + ov, ST_["corner_r"] + ov, 8)
th = ST_["lid_thickness"]
top = [(x, d, zf_t + th) for x, d in lid_ol]; bot = [(x, d, zf_t + 0.0005) for x, d in lid_ol]
V, F = loft([bot, top]); N = len(lid_ol)
F += [tuple(reversed(range(N))), tuple(N + i for i in range(N))]
sub_lid = to_object("sub_trunk_lid", MB().add(V, F), [mat("sub_trunk_lid", lighten(SY["storage"], 0.3))], C_BODY)
set_origin(sub_lid, (0.0, SB_d0 - ov, zf_t))
sub_lid["hinge_axis"] = "local X at the front edge; rotate about X to flip up"

# ============================================================== CABIN
CF = CA["floor"]
# m) floor: slab inside the sills/well liners, z 0.27..0.285, sitting on the battery pack
def cab_hw(d, win=0.04):
    """narrowest interior half-width around d (window covers the arch-liner corners between stations)"""
    hs = [ray_x(T_BODY, dd, z, s) for dd in (d - win, d - win / 2, d, d + win / 2, d + win)
          for z in (CF["z"][0] - 0.004, CF["z"][1] + 0.004) for s in (-1, 1)]
    return min(h for h in hs if h is not None) - CF["side_clearance"]


ds_f = end_dense(CF["d"][0], CF["d"][1], 0.025, 0.006, 3)
floor_mb = MB().add(*slab_loft(ds_f, cab_hw, CF["z"][0], CF["z"][1], 0.006), 0)
cabin_floor = to_object("cabin_floor", floor_mb, [mat("cabin_floor", lighten(SY["cabin"], -0.0) if False else "#8F908C")], C_CAB)

# n) seats
SFt, SR = CA["seat_front"], CA["seat_rear"]


def seat_back(xc, half_w, bottom, topp, thick, taper=1.0):
    (db, zb), (dt, zt) = bottom, topp
    L = math.hypot(dt - db, zt - zb); ang = math.atan2(dt - db, zt - zb)
    R = Matrix.Rotation(ang, 3, "X")       # car frame: rotate about x so +z leans toward +d
    R = Matrix(((1, 0, 0), (0, math.cos(ang), math.sin(ang)), (0, -math.sin(ang), math.cos(ang)))).transposed()
    c = Vector((xc, (db + dt) / 2 + 0.5 * thick * math.cos(ang), (zb + zt) / 2 - 0.5 * thick * math.sin(ang)))
    V, F = rbox(c, (2 * half_w, thick, L), 0.035, 3, R)
    if taper != 1.0:
        V = [(xc + (v[0] - xc) * (1 + (taper - 1) * smoothstep((v[2] - zb) / max(zt - zb, 1e-6))), v[1], v[2]) for v in V]
    return V, F, ang


seats = {}
for nm, sx in (("seat_FL", -1.0), ("seat_FR", 1.0)):
    xc = sx * SFt["h_point"][0]
    mb = MB()
    cz0, cz1 = SFt["cushion_z"]; cd0, cd1 = SFt["cushion_d"]
    mb.add(*rbox((xc, (cd0 + cd1) / 2, (cz0 + cz1) / 2), (SFt["width"], cd1 - cd0, cz1 - cz0), 0.04))
    mb.add(*rbox((xc, (cd0 + cd1) / 2 + 0.03, (CF["z"][1] + cz0) / 2 + 0.005), (SFt["width"] * 0.7, (cd1 - cd0) * 0.7, cz0 - CF["z"][1] + 0.01), 0.008, 2))
    V, F, ang = seat_back(xc, SFt["width"] / 2 - 0.01, SFt["back_bottom"], SFt["back_top"], SFt["back_thickness"])
    mb.add(V, F)
    hr = SFt["headrest"]; dt, zt = SFt["back_top"]
    mb.add(*rbox((xc, dt + 0.04 + math.sin(ang) * 0.10, zt + 0.02 + hr[1] / 2), (hr[0], hr[2], hr[1]), 0.03))
    seats[nm] = to_object(nm, mb, [MAT.get("seats") or mat("seats", SY["cabin"])], C_CAB)
mb = MB()
cz0, cz1 = SR["cushion_z"]; cd0, cd1 = SR["cushion_d"]
mb.add(*rbox((0, (cd0 + cd1) / 2, (cz0 + cz1) / 2), (2 * SR["half_width"], cd1 - cd0, cz1 - cz0), 0.045))
mb.add(*rbox((0, (cd0 + cd1) / 2 + 0.03, (CF["z"][1] + cz0) / 2 + 0.005), (2 * SR["half_width"] * 0.85, (cd1 - cd0) * 0.8, cz0 - CF["z"][1] + 0.01), 0.008, 2))
V, F, ang = seat_back(0.0, SR["back_half_width"], SR["back_bottom"], SR["back_top"], SR["back_thickness"])   # narrower: rear wheel wells
mb.add(V, F)
hr = SR["headrest"]; dt, zt = SR["back_top"]
for xh in SR["headrests_x"]:
    mb.add(*rbox((xh, dt + 0.03 + math.sin(ang) * 0.08, zt + 0.015 + hr[1] / 2), (hr[0], hr[2], hr[1]), 0.03))
seats["seat_rear"] = to_object("seat_rear", mb, [MAT["seats"]], C_CAB)

# o) dash: slab under the windscreen (top follows the glass / cowl underside with a gap) + steering wheel
DA = CA["dash"]
nxd, ndd = 36, 22
dds = np.linspace(DA["d"][0], DA["d"][1], ndd)


def dash_hw(d):
    hs = [ray_x(T_SKIN, d, z, s) for z in (DA["z"][0], DA["z"][1]) for s in (-1, 1)]
    return min([DA["half_width"]] + [h - 0.03 for h in hs if h is not None])


def dash_top(x, d):
    zu = ray_z(T_SKIN, x, d, DA["z"][0], True)
    zt = DA["z"][1] if zu is None else min(DA["z"][1], zu - 0.025)
    return max(zt, DA["z"][0] + 0.04)


grid_top, grid_bot = [], []
for d in dds:
    hw = dash_hw(d)
    xs = np.linspace(-hw, hw, nxd)
    zt = [dash_top(x, d) for x in xs]
    # soften the back edge: drop the last rows toward the occupant
    u = (d - DA["d"][0]) / (DA["d"][1] - DA["d"][0])
    drop = 0.06 * smoothstep((u - 0.75) / 0.25)
    grid_top.append([(x, d, z - drop) for x, z in zip(xs, zt)])
    grid_bot.append([(x, d, DA["z"][0] + 0.03 * smoothstep((u - 0.6) / 0.4)) for x in xs])
mb = MB()
V = [p for row in grid_top for p in row] + [p for row in grid_bot for p in row]
n_ = nxd * ndd
F = []
for i in range(ndd - 1):
    for j in range(nxd - 1):
        a = i * nxd + j
        F.append((a, a + 1, a + nxd + 1, a + nxd))
        F.append((n_ + a, n_ + a + nxd, n_ + a + nxd + 1, n_ + a + 1))
for i in range(ndd - 1):                       # sides
    for j in (0, nxd - 1):
        a = i * nxd + j
        F.append((a, a + nxd, n_ + a + nxd, n_ + a))
for i in (0, ndd - 1):                         # front / back
    for j in range(nxd - 1):
        a = i * nxd + j
        F.append((a, n_ + a, n_ + a + 1, a + 1))
mb.add(V, F)
dash = to_object("dash", mb, [mat("dash", SY["cabin_dark"])], C_CAB, sharp_deg=55)

SW = CA["steering_wheel"]
c = Vector((DRIVE_SIGN * SW["centre"][0], SW["centre"][1], SW["centre"][2]))
tilt = math.radians(SW["tilt_deg"])
ax = Vector((0, math.cos(tilt), math.sin(tilt)))           # column axis, toward the driver (back + up)
u_ = Vector((1, 0, 0)); w_ = ax.cross(u_).normalized()
ring = [c + (u_ * math.cos(a) + w_ * math.sin(a)) * SW["ring_r"] for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
mb = MB().add(*tube(ring, SW["tube_r"], 12, closed=True))
mb.add(*cyl(c - ax * 0.03, c + ax * 0.012, SW["hub_r"], 24))
for a in (0.0, math.pi):
    mb.add(*cyl(c + (u_ * math.cos(a)) * (SW["hub_r"] - 0.01), c + (u_ * math.cos(a)) * (SW["ring_r"] - 0.005) - ax * 0.01, 0.011, 10))
# column into the dash
col_end = c - ax * 0.05
while col_end.y > DA["d"][1] - 0.06:
    col_end = col_end - ax * 0.02
mb.add(*cyl(c - ax * 0.02, col_end, 0.028, 16))
steering = to_object("steering_wheel", mb, [MAT["dash"]], C_CAB)

# p) door inner panels (slim, dark): follow the body side 2 cm inside, from the floor to the beltline
DI = CA["door_inner"]
ARCH = INFO["arches"]


def arch_top(d):
    z = 0.0
    for a in ARCH.values():
        if abs(d - a["d"]) < a["R"] + 0.03:
            z = max(z, a["z"] + math.sqrt(max(0.0, (a["R"] + 0.03) ** 2 - (d - a["d"]) ** 2)))
    return z


def belt_z(d, s):
    """glass lower edge (or sail) on side s: lowest glass point near this d, else body top side"""
    gv = GV[(np.abs(GV[:, 1] - d) < 0.03) & (np.sign(GV[:, 0]) == s) & (np.abs(GV[:, 0]) > 0.55)]
    return float(gv[:, 2].min()) if len(gv) else None


GV = np.array([tuple(to_car(OBJ["glass"].matrix_world @ v.co)) for v in OBJ["glass"].data.vertices])
door_panels = {}
for nm, s in (("door_inner_L", -1.0), ("door_inner_R", 1.0)):
    rows = []
    dds = np.arange(DI["d"][0], DI["d"][1] + 1e-6, 0.04)
    nz = 16
    bz_prev = None
    for d in dds:
        bz = belt_z(d, s)
        bz = bz_prev if bz is None else bz
        bz = ANC["BELT"] if bz is None else bz
        bz_prev = bz
        z_lo = max(DI["z_floor"], arch_top(d) + 0.02)
        z_hi = min(bz, ANC["BELT"]) - 0.012                     # never above the shoulder (the canopy leans inward there)
        row = []
        for z in np.linspace(z_lo, z_hi, nz):
            h = ray_x(T_BODY, d, z, s)
            xx = (h if h is not None else 0.75) - DI["inset"]
            row.append((s * xx, d, z))
        xl = abs(row[-1][0])
        x_in = max(xl - DI["sill_ledge"], DI["x_min_cargo"]) if d > IN["trunk_tub"]["d"][0] - 0.05 else xl - DI["sill_ledge"]
        row.append((s * x_in, d, z_hi))
        rows.append(row)
    V, F = loft(rows, closed=False)
    ob = to_object(nm, MB().add(V, F), [MAT.get("door_inner") or mat("door_inner", SY["cabin_dark"], 0.6)], C_CAB, outward=False, sharp_deg=60)
    orient_to(ob, lambda c, n, s=s: -s * n.x)
    solidify(ob, DI["thickness"], 1.0)
    door_panels[nm] = ob

# cargo cover (2.4, replaces the saloon parcel shelf): thin soft panel over the cargo well, from behind the rear
# seat back to just ahead of the closed liftgate, held inside the body sides; slight sag between its side rails
CC = CA["cargo_cover"]
T_LG = bvh_of([OBJ["liftgate"], OBJ["glass"], OBJ["body_shell"]])


def cc_rear(x):
    h = T_LG.ray_cast(cb(x, CC["d0"] + 0.05, CC["z"]), Vector((0, 1, 0)), 2.0)
    return (to_car(h[0])[1] if h[0] is not None else ANC["TAIL"] - 0.1) - CC["rear_clearance"]


cc_rows = []
nxs = 33
d_end = min(cc_rear(x) for x in np.linspace(-0.4, 0.4, 9))
for d in np.linspace(CC["d0"], d_end, 24):
    hs = [ray_x(T_SKIN, d, CC["z"] + dz_, sd_) for dz_ in (-0.01, 0.02) for sd_ in (1, -1)]
    hw = min([h for h in hs if h is not None] + [CC["max_half_width"]]) - CC["side_clearance"]
    row = []
    for u in np.linspace(-1, 1, nxs):
        row.append((u * hw, d, CC["z"] - CC["sag"] * (1 - u * u)))
    cc_rows.append(row)
V, F = loft(cc_rows, closed=False)
cargo_cover = to_object("cargo_cover", MB().add(V, F), [mat("cargo_cover", SY["cabin_dark"], 0.8)], C_CAB, outward=False, sharp_deg=70)
orient_to(cargo_cover, lambda c, n: n.z)
solidify(cargo_cover, CC["thickness"], -1.0)

# ============================================================== undertray: underbody faces that stay with the skateboard
# Any body_shell face with a skateboard part directly above it (vertical ray from its centre or corners) would sweep
# through that part when the body lifts. Those faces move to undertray_front / undertray_rear (SKATEBOARD): the
# underbody below/around the motors, the sill-lip strip under the frame rails and the liner pieces below the
# halfshafts / links. At rest nothing changes shape; body_shell keeps the outer skin, sills and liners.
UT = IN["undertray"]
bpy.context.view_layer.update()
sk_obs = [o for o in C_SKB.all_objects if o.type == "MESH" and o.name.split("_")[0] not in ("tyre", "rim", "disc", "caliper")]   # liners clear the tyres on lift (checked by the review)
SV, SF_ = [], []
for o in sk_obs:
    bm_ = bmesh.new(); bm_.from_mesh(o.data); bm_.transform(o.matrix_world)
    k = len(SV); SV += [v.co.copy() for v in bm_.verts]; SF_ += [tuple(v.index + k for v in f.verts) for f in bm_.faces]; bm_.free()
shell = OBJ["body_shell"]
Mw = shell.matrix_world
up = Vector((0, 0, 1))
SHV = [Mw @ v.co for v in shell.data.vertices]
SAMPLES = {}
for f in shell.data.polygons:                           # centre, near-corners and edge midpoints of every face
    c = Mw @ f.center; cs = [SHV[i] for i in f.vertices]
    SAMPLES[f.index] = [c] + [p.lerp(c, UT["corner_pull"]) for p in cs] +                        [((cs[k] + cs[(k + 1) % len(cs)]) / 2).lerp(c, UT["corner_pull"]) for k in range(len(cs))] + [p.lerp(c, 0.5) for p in cs]
sel = set()
for it in range(UT["max_iter"]):                        # repeat with the split-off faces counted as skateboard until stable
    k = len(SV)
    T_SK = BVHTree.FromPolygons(SV + SHV, SF_ + [tuple(i + k for i in shell.data.polygons[j].vertices) for j in sel])
    # a hit must be at least min_gap above the sample (edge-sharing neighbours do not count)
    new = {fi for fi, pts in SAMPLES.items() if fi not in sel and any(
        (h := T_SK.ray_cast(p + up * 1e-4, up, UT["ray_dist"]))[0] is not None and h[3] > UT["min_gap"] for p in pts)}
    print("UNDERTRAY iter", it, "new", len(new))
    if not new:
        break
    sel |= new
for _ in range(UT["grow_rings"]):                       # one ring of neighbours so partially covered faces never clip
    vs = {v for i in sel for v in shell.data.polygons[i].vertices}
    sel |= {f.index for f in shell.data.polygons if any(v in vs for v in f.vertices) and (Mw @ f.center).z < UT["grow_max_z"]}
# sweep pass: lift the remaining shell in steps; faces that still touch the skateboard set join the undertray
for it in range(UT["max_iter"]):
    k = len(SV)
    T_SK = BVHTree.FromPolygons(SV + SHV, SF_ + [tuple(i + k for i in shell.data.polygons[j].vertices) for j in sel])
    rest = [f.index for f in shell.data.polygons if f.index not in sel]
    hit = set()
    for st_ in range(1, UT["sweep_steps"] + 1):
        dz = Vector((0, 0, UT["sweep_step"] * st_))
        T_B = BVHTree.FromPolygons([v + dz for v in SHV], [tuple(shell.data.polygons[j].vertices) for j in rest])
        hit |= {rest[i] for i, _ in T_B.overlap(T_SK)}
    print("UNDERTRAY sweep", it, "new", len(hit))
    if not hit:
        break
    sel |= hit
ut_mat = mat("undertray", UT["color"], 0.6)


def split_faces(src, name, keep):
    me = src.data.copy(); me.name = name
    bm_ = bmesh.new(); bm_.from_mesh(me)
    bm_.faces.ensure_lookup_table()
    bmesh.ops.delete(bm_, geom=[f for f in bm_.faces if not keep(f)], context="FACES")
    bm_.to_mesh(me); bm_.free()
    o = bpy.data.objects.new(name, me); o.matrix_world = src.matrix_world.copy()
    me.materials.clear(); me.materials.append(ut_mat)
    for p in me.polygons:
        p.material_index = 0
    C_SKB.objects.link(o)
    return o


dfront = lambda f: to_car(Mw @ f.calc_center_median())[1] < UT["split_d"]
ut_front = split_faces(shell, "undertray_front", lambda f: f.index in sel and dfront(f))
ut_rear = split_faces(shell, "undertray_rear", lambda f: f.index in sel and not dfront(f))
bm_ = bmesh.new(); bm_.from_mesh(shell.data); bm_.faces.ensure_lookup_table()
bmesh.ops.delete(bm_, geom=[f for f in bm_.faces if f.index in sel], context="FACES")
bm_.to_mesh(shell.data); bm_.free()
print("UNDERTRAY faces", len(sel), "front", len(ut_front.data.polygons), "rear", len(ut_rear.data.polygons))

# ============================================================== metadata, anchors
EXB = MD["body"]; EXC = MD["cabin"]
LABELS = {
    "body_shell": ("body", "Body shell"), "glass": ("body", "Glass"), "mirrors": ("body", "Mirrors"),
    "frunk_lid": ("body", "Frunk lid"), "liftgate": ("body", "Liftgate"), "lights_front": ("body", "Headlights"),
    "lights_rear": ("body", "Tail lights"), "lights_rear_lid": ("body", "Tail lights"),
    "frunk_tub": ("storage", "Frunk"), "trunk_tub": ("storage", "Boot"), "sub_trunk": ("storage", "Sub-trunk"),
    "sub_trunk_lid": ("storage", "Sub-trunk lid"), "heat_pump": ("thermal", "Heat pump"),
    "battery_pack": ("battery", "Battery pack"), "skateboard_frame": ("structure", "Skateboard frame"),
    "motor_front": ("drive", "Front motor"), "motor_rear": ("drive", "Rear motor"),
    "hv_cable_body": ("battery", "HV charge cable"), "hv_cable_skateboard": ("battery", "HV charge cable"),
    "undertray_front": ("structure", "Undertray"), "undertray_rear": ("structure", "Undertray"),
    "cabin_floor": ("cabin", "Cabin"), "seat_FL": ("cabin", "Front seat"), "seat_FR": ("cabin", "Front seat"),
    "seat_rear": ("cabin", "Rear seat"), "dash": ("cabin", "Dashboard"), "steering_wheel": ("cabin", "Steering wheel"),
    "door_inner_L": ("cabin", "Door trim"), "door_inner_R": ("cabin", "Door trim"), "cargo_cover": ("cabin", "Cargo cover"),
}
for k in ("FL", "FR", "RL", "RR"):
    LABELS["suspension_" + k] = ("structure", "Suspension")
    LABELS["halfshaft_" + k] = ("drive", "Halfshaft")
    for p, lab in (("tyre", "Wheel"), ("rim", "Wheel"), ("disc", "Brake"), ("caliper", "Brake")):
        LABELS[f"{p}_{k}"] = ("drive", lab)
    LABELS["wheel_" + k] = ("drive", "Wheel " + k)


def group_of(ob):
    cs = {c.name for c in ob.users_collection}
    return "skateboard" if "SKATEBOARD" in cs else "cabin" if "CABIN" in cs else "body"


for ob in list(OBJ):
    if ob.name not in LABELS:
        continue
    system, label = LABELS[ob.name]
    g = group_of(ob)
    if g == "body":
        ex = list(EXB)
    elif g == "cabin":
        ex = list(EXC)
    else:
        ex = [0.0, 0.0, 0.0]
        if ob.name == "motor_front": ex = [0.0, -MD["motor"], 0.0]
        if ob.name == "motor_rear": ex = [0.0, MD["motor"], 0.0]
        if ob.name.startswith("wheel_"):
            ex = [MD["wheel"] * (1 if ob.name.endswith("R") else -1), 0.0, 0.0]
    ob["system"] = system; ob["label"] = label; ob["group"] = g
    if ob.parent is not None and ob.parent.name.startswith("wheel_"):
        ob["explode"] = [0.0, 0.0, 0.0]; ob["explode_note"] = "moves with its parent " + ob.parent.name
    else:
        ob["explode"] = ex
    if ob.type == "MESH":
        ob["cast_shadow"] = bool(ob.get("cast_shadow", True)) if ob.name == "mirrors" else True
for ob in OBJ:                                          # wheel parts that spin about the axle (local X); calipers stay put
    pre = ob.name.split("_")[0]
    if ob.type == "MESH" and pre in ("tyre", "rim", "disc", "caliper"):
        ob["rotate"] = pre != "caliper"
        if ob["rotate"]:
            ob["rotate_axis"] = "x"
ex_note = "car frame [x right+, d back, z up]; body +z 0.90, cabin +z 0.55, motors ±d 0.15 outward, wheels ±x 0.12 outward"
scene["explode_note"] = ex_note
OBJ["charge_port"]["system"] = "battery"; OBJ["charge_port"]["label"] = "Charge port"; OBJ["charge_port"]["group"] = "body"
OBJ["charge_port"]["explode"] = list(EXB)
if OBJ["charge_port"].parent is None:
    mw = OBJ["charge_port"].matrix_world.copy()
    OBJ["charge_port"].parent = OBJ["body_shell"]; OBJ["charge_port"].matrix_world = mw


def bbox_car(ob):
    P = np.array([tuple(to_car(ob.matrix_world @ v.co)) for v in ob.data.vertices])
    return P.min(0), P.max(0)


def anchor(part, p_car):
    e = bpy.data.objects.new("anchor_" + part, None)
    e.empty_display_type = "SPHERE"; e.empty_display_size = 0.03
    C_MRK.objects.link(e)
    ob = OBJ[part]
    e.location = cb(*p_car)
    e.parent = ob; e.matrix_parent_inverse = ob.matrix_world.inverted()
    e["anchor_of"] = part; e["label"] = ob.get("label", part)
    return e


mn, mx = bbox_car(battery); anchor("battery_pack", ((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mx[2]))
for k in ("motor_front", "motor_rear"):
    mn, mx = bbox_car(OBJ[k]); anchor(k, (mx[0], IN[k]["d"], IN[k]["z"]))                    # outer (gearbox) side
mn, mx = bbox_car(frunk_tub); anchor("frunk_tub", (0.0, (IN["frunk_tub"]["deep"]["d"][0] + IN["frunk_tub"]["deep"]["d"][1]) / 2, IN["frunk_tub"]["deep"]["floor_z"] + 0.30))
anchor("trunk_tub", (0.0, (IN["trunk_tub"]["d"][0] + IN["trunk_tub"]["d"][1]) / 2 - 0.15, IN["trunk_tub"]["floor_z"] + 0.15))
anchor("sub_trunk", (0.0, (SB_d0 + SB_d1) / 2, ST_["floor_z"] + 0.12))
mn, mx = bbox_car(heat_pump); anchor("heat_pump", (0.0, (mn[1] + mx[1]) / 2, mx[2]))
anchor("skateboard_frame", (-(SF["rail_x"][1]), (SF["rail_d"][0] + SF["rail_d"][1]) / 2, SF["rail_z"][1]))
anchor("hv_cable_skateboard", tuple(HV["path_skateboard"][3]))
anchor("cabin_floor", (0.0, (CF["d"][0] + CF["d"][1]) / 2 + 0.3, ANC["SEATZ"] + 0.45))
cp = OBJ["charge_port"].matrix_world.translation
anchor("body_shell", (0.0, (CF["d"][0] + CF["d"][1]) / 2 + 0.3, REF["side_profile_points"]["roof_peak"]["z"] - 0.15))
e = bpy.data.objects.new("anchor_charge_port", None); e.empty_display_type = "SPHERE"; e.empty_display_size = 0.03
C_MRK.objects.link(e); e.location = cp; e.parent = OBJ["body_shell"]; e.matrix_parent_inverse = OBJ["body_shell"].matrix_world.inverted()
e["anchor_of"] = "charge_port"; e["label"] = "Charge port"

# resolved anchors + internal/cabin numbers travel with the file (the review reads them; no paths inside)
scene["anchors"] = json.dumps({k: round(v, 5) for k, v in ANC.items()})
scene["internals_resolved"] = json.dumps(IN)
scene["cabin_resolved"] = json.dumps(CA)

# ============================================================== save
tri = lambda o: sum(len(p.vertices) - 2 for p in o.data.polygons) if o.type == "MESH" else 0
ids = set(bpy.data.scenes) | set(bpy.data.collections) | set(bpy.data.objects) | set(bpy.data.meshes) | \
      set(bpy.data.materials) | set(bpy.data.worlds)
bpy.data.libraries.write(OUT_BLEND, ids, path_remap="NONE", fake_user=False, compress=True)
for cn in ("SKATEBOARD", "BODY", "CABIN"):
    c = bpy.data.collections[cn]
    print("COLL", cn, sum(tri(o) for o in c.objects), {o.name: tri(o) for o in c.objects if o.type == "MESH"})
print("INTERNALS_DONE total", sum(tri(o) for o in bpy.data.objects))
