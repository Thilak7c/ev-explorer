"""Stage 2.4 review: validate model/build/ev_car.blend (compact-crossover body + re-fitted internals) and render.

Memory-safe: every check appends its result to report.md as soon as it finishes, and each render is its own
Blender run (one image per process, orphan data purged, the render result is not kept).

Checks (one or more per run, in this order; "fit" starts a fresh report.md):
  REVIEW_MODE=checks REVIEW_CHECKS=dims,profile,lids,fit,lift,clear,hidden,tris,meta  blender -b --factory-startup --python model/scripts/review_2_4.py
Renders (one per run):
  REVIEW_MODE=render REVIEW_STEP=01_front34  (01_front34 02_side 03_rear34 04_front 05_rear 06_details_closeup 07_nose_closeup
      08_quarter_window_closeup 09_lids_open 10_xray 11_skateboard 12a_saloon 12b_crossover 13_side_ortho)
  REVIEW_BLEND=<path> renders another build (12a: the 2.2 saloon from git, same fixed camera as 12b).
  REVIEW_MODE=compose  -> 12_compare (12a | 12b); 13_overlay_side is drawn by trace_photo_y.py (numbers only, no photo).
Env: REVIEW_STAGE (default 2.4).
Outputs: model/review/<stage>/report.md + PNGs (review/ is git-ignored).
"""
import bpy, bmesh, json, math, os, gc
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
ST = json.load(open(os.path.join(MODEL, "spec", "style.json"), encoding="utf-8"))
XR = ST["review"]["xray"]
STAGE = os.environ.get("REVIEW_STAGE", "2.4")
PREV = os.environ.get("REVIEW_PREV", "2.2")
REF = json.load(open(os.path.join(MODEL, "spec", "reference_y.json"), encoding="utf-8"))
OUT = os.path.join(MODEL, "review", STAGE)
os.makedirs(OUT, exist_ok=True)
MODE = os.environ.get("REVIEW_MODE", "checks")
REPORT = os.path.join(OUT, "report.md")


def rep(*lines):
    """append to report.md immediately (a crash never loses finished results)"""
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if MODE == "compose":
    pass
else:
    bpy.ops.wm.open_mainfile(filepath=os.environ.get("REVIEW_BLEND") or os.path.join(MODEL, "build", "ev_car.blend"))
scene = bpy.context.scene
ANC = json.loads(scene["anchors"]) if "anchors" in scene else {}
INR = json.loads(scene["internals_resolved"]) if "internals_resolved" in scene else {}
LIFT_NAME = "liftgate" if "liftgate" in bpy.data.objects else "trunk_lid"
bpy.context.view_layer.update()
OBJ = bpy.data.objects
COLL = {c: bpy.data.collections[c] for c in ("SKATEBOARD", "BODY", "CABIN", "MARKERS")} if MODE != "compose" else {}


def to_car(v):
    return (-v[0], v[1] + 2.0, v[2])


def cb(x, d, z):
    return Vector((-x, d - 2.0, z))


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons) if ob.type == "MESH" else 0


def mesh_list(coll):
    return [o for o in coll.all_objects if o.type == "MESH"]


def geom(obs, shrink=0.0, offset=None):
    """world-space verts/faces of objects + per-object face ranges"""
    V, F, R = [], [], []
    off = offset or Vector()
    for ob in obs:
        bm = bmesh.new(); bm.from_mesh(ob.data); bm.transform(ob.matrix_world); bm.normal_update()
        o = len(V); f0 = len(F)
        V += [v.co - v.normal * shrink + off for v in bm.verts]
        F += [tuple(v.index + o for v in f.verts) for f in bm.faces]
        R.append((ob.name, f0, len(F)))
        bm.free()
    return V, F, R


def bvh(obs, shrink=0.0, offset=None):
    V, F, _ = geom(obs, shrink, offset)
    return BVHTree.FromPolygons(V, F)


if MODE != "compose":
    WHEELY = ("tyre", "rim", "disc", "caliper")
    SKB = mesh_list(COLL["SKATEBOARD"]); BODY = mesh_list(COLL["BODY"]); CAB = mesh_list(COLL["CABIN"])
    EXTERIOR = [OBJ[n] for n in ("body_shell", "glass", "mirrors", "frunk_lid", LIFT_NAME, "lights_front", "lights_rear", "lights_rear_lid")]
    NEW_BODY = [OBJ[n] for n in ("frunk_tub", "heat_pump", "trunk_tub", "sub_trunk", "sub_trunk_lid", "hv_cable_body") if n in OBJ]
    # undertray_* are faces split off body_shell (they share its edges), so they are not fit-tested against it
    INTERNALS = [o for o in SKB if o.name.split("_")[0] not in WHEELY and not o.name.startswith("undertray")] + NEW_BODY
EXPECTED_PASS = ("halfshaft_", "suspension_", "undertray_")       # through the wheel-well liners to the hubs (as in a real car)


def zr(o):
    P = np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices]); return P[:, 2].min(), P[:, 2].max()


# ====================================================================================================== CHECKS
def check_fit():
    rep("## 2. Fit — internal + cabin parts vs body_shell, glass, mirrors, lights, closed lids", "",
        "BVH triangle overlap after shrinking each tested part 0.002 along its vertex normals (= tolerance 0.002).", "",
        "| part | hits (triangle pairs) | where (car frame, bbox of the part's hit triangles) | verdict |", "|---|---|---|---|")
    TO = {o.name: bvh([o]) for o in EXTERIOR}
    clean = []
    for o in INTERNALS + CAB:
        t = bvh([o], 0.002); hit = False
        for n, T in TO.items():
            pr = t.overlap(T)
            if pr:
                hit = True
                cs = np.array([to_car(o.matrix_world @ o.data.polygons[i].center) for i, _ in pr])
                mn, mx = cs.min(0), cs.max(0)
                exp = o.name.startswith(EXPECTED_PASS) and n == "body_shell"
                rep(f"| {o.name} | {len(pr)} vs {n} | x {mn[0]:+.3f}..{mx[0]:+.3f}, d {mn[1]:.3f}..{mx[1]:.3f}, z {mn[2]:.3f}..{mx[2]:.3f} | "
                    + ("expected: passes through the wheel-well liner to the hub" if exp else "**HIT**") + " |")
        if not hit:
            clean.append(o.name)
        del t; gc.collect()
    rep("", f"Clean (no overlap): {', '.join(clean)}", "")


def car_pts(obs):
    P = []
    for o in obs:
        M = o.matrix_world
        P += [to_car(M @ v.co) for v in o.data.vertices]
    return np.array(P)


def check_dims():
    rep("## 1. Dimensions vs reference_y.json (manual numbers; flag > 2 %)", "",
        "| dimension | built | reference | diff | flag |", "|---|---|---|---|---|")
    ext = [o for o in EXTERIOR] + [o for o in SKB if o.name.split("_")[0] in WHEELY]
    P = car_pts(ext); Pm = car_pts([o for o in EXTERIOR if o.name != "mirrors"]); Pb = car_pts([o for o in EXTERIOR if o.name != "mirrors"] + [o for o in BODY if o.name.startswith("hv")])
    emp = {k: to_car(OBJ["wheel_" + k].matrix_world.translation) for k in ("FL", "FR", "RL", "RR")}
    under = car_pts([OBJ["body_shell"], OBJ["undertray_front"], OBJ["undertray_rear"], OBJ["battery_pack"]])
    mid = under[(under[:, 1] > ANC["F0"]) & (under[:, 1] < ANC["F1"])]
    R, C = REF["overall"], REF["chassis"]
    rows = [("length", P[:, 1].max() - P[:, 1].min(), R["length"]),
            ("width excl. mirrors", Pm[:, 0].max() - Pm[:, 0].min(), R["width_body_excl_mirrors"]),
            ("width incl. mirrors", P[:, 0].max() - P[:, 0].min(), R["width_incl_mirrors"]),
            ("height", P[:, 2].max(), R["height"]),
            ("wheelbase", (emp["RL"][1] + emp["RR"][1] - emp["FL"][1] - emp["FR"][1]) / 2, C["wheelbase"]),
            ("front overhang", (emp["FL"][1] + emp["FR"][1]) / 2 - P[:, 1].min(), C["front_overhang"]),
            ("rear overhang", P[:, 1].max() - (emp["RL"][1] + emp["RR"][1]) / 2, C["rear_overhang"]),
            ("ground clearance (lowest body/underbody point between the axles)", mid[:, 2].min(), REF["ground_clearance"]["value"]),
            ("front track", emp["FR"][0] - emp["FL"][0], C["front_track"]), ("rear track", emp["RR"][0] - emp["RL"][0], C["rear_track"])]
    for k in ("FL",):
        T = car_pts([OBJ["tyre_" + k]]); c = emp[k]
        rows.append(("tyre outer radius", np.sqrt((T[:, 1] - c[1]) ** 2 + (T[:, 2] - c[2]) ** 2).max(), REF["wheels"][k]["tyre_radius"]))
        rows.append(("tyre width", T[:, 0].max() - T[:, 0].min(), REF["wheels"][k]["tyre_width"]))
    nflag = 0
    for n, b, r in rows:
        dv = (b - r) / r * 100; fl = abs(dv) > 2.0; nflag += fl
        rep(f"| {n} | {b:.4f} | {r:.4f} | {dv:+.2f} % | {'**> 2 %**' if fl else 'ok'} |")
    k = 4.0 / 4751
    rep("", f"Flags: {nflag}. Model units: 4.0 = 4751 mm (k = {k:.6f} per mm); e.g. 1.6170 = 1921 mm.", "")


def check_profile():
    """side silhouette of the closed car (body, glass, lids, lights; no mirrors/wheels) vs the traced reference at 80 stations"""
    rep("## 1b. Side-profile deviation vs reference_y.json (80 stations; target mean < 0.02, max < 0.05)", "",
        "Top = highest point across the width at each station (closed body, glass, lids, lights); bottom = lowest body edge across the width, "
        "skipped within the wheel arches (the trace bridges them at the arch feet).", "")
    obs = [o for o in EXTERIOR if o.name != "mirrors"]
    T = bvh(obs)
    rows = REF["silhouettes"]["side_profile_centreline"]
    arch = [(w["centre"][1], w["tyre_radius"] + ST["arches"]["radius_add"] + 0.06) for k, w in REF["wheels"].items() if k in ("FL", "RL")]
    dt, db, worst = [], [], []
    for r in rows:
        d = r["d"]; zt = -1.0; zb = 9.0
        for x in np.linspace(-0.8, 0.8, 33):
            h = T.ray_cast(cb(x, d, 3.0), Vector((0, 0, -1)), 5.0)
            if h[0] is not None: zt = max(zt, h[0].z)
        for x in np.linspace(-0.8, 0.8, 33):                       # lowest visible edge across the width (side view)
            h = T.ray_cast(cb(x, d, -0.5), Vector((0, 0, 1)), 3.0)
            if h[0] is not None: zb = min(zb, h[0].z)
        if zt > 0:
            dt.append(zt - r["top_z"]); worst.append((abs(zt - r["top_z"]), d, "top", zt, r["top_z"]))
        if zb < 9 and not any(abs(d - c) < rr for c, rr in arch):
            db.append(zb - r["bottom_z"]); worst.append((abs(zb - r["bottom_z"]), d, "bottom", zb, r["bottom_z"]))
    at, ab = np.abs(dt), np.abs(db)
    ok = lambda a: "ok" if a.mean() < 0.02 and a.max() < 0.05 else "**OUT OF TARGET**"
    rep(f"- top silhouette ({len(at)} stations): mean |dz| {at.mean():.4f}, max {at.max():.4f} → {ok(at)}",
        f"- bottom edge ({len(ab)} stations outside the wheel arches): mean |dz| {ab.mean():.4f}, max {ab.max():.4f} → {ok(ab)}",
        f"- combined: mean {np.r_[at, ab].mean():.4f}, max {np.r_[at, ab].max():.4f} → {ok(np.r_[at, ab])}",
        "- worst stations: " + "; ".join(f"d {d:.3f} {k} built {b:.3f} vs ref {r_:.3f}" for _, d, k, b, r_ in sorted(worst, reverse=True)[:6]), "")


def check_lids():
    def sweep(lid, max_deg, others):
        out = []
        base = lid.rotation_euler.copy()
        moving = [lid] + [c for c in lid.children if c.type == "MESH"]
        TOs = {o.name: bvh([o]) for o in others}
        for deg in range(0, max_deg + 1, 5):
            lid.rotation_euler = (math.radians(deg), base[1], base[2]); bpy.context.view_layer.update()
            tm = bvh(moving)
            hits = {n: len(tm.overlap(T)) for n, T in TOs.items()}
            out.append((deg, {k: v for k, v in hits.items() if v}))
        lid.rotation_euler = base; bpy.context.view_layer.update()
        return out

    rep("## 3. Lid sweeps (5° steps) vs body shell, glass, mirrors, the other lid, tubs, sub-trunk (+lid), heat pump and all cabin parts", "")
    for nm, lid, ang in (("frunk_lid", OBJ["frunk_lid"], ST["frunk"]["test_angle_deg"]), ("liftgate", OBJ["liftgate"], ST["liftgate"]["test_angle_deg"])):
        own = {lid.name} | {c.name for c in lid.children}
        OTH = [o for o in EXTERIOR if o.name not in own] + NEW_BODY + CAB
        bad = [(d, h) for d, h in sweep(lid, ang, OTH) if h]
        rep(f"- {nm} 0→{ang}°: " + ("**no intersections at any step**" if not bad else "INTERSECTIONS: " + "; ".join(f"{d}°: {h}" for d, h in bad)))
        gc.collect()
    rep("")


def check_lift():
    rep("## 4. Lift test (report only) — BODY + CABIN moved up +z in 0.05 steps to 1.20; collisions with SKATEBOARD parts", "")
    LIFT = BODY + CAB
    TL = {o.name: bvh([o]) for o in LIFT}                   # lifted parts built once; the skateboard is shifted down instead
    rows = []
    for step in range(0, 25):
        dz = 0.05 * step
        V, F, R = geom(SKB, 0.0, Vector((0, 0, -dz)))
        TS = BVHTree.FromPolygons(V, F)
        owner = np.empty(len(F), dtype=object)
        for n, a, b in R:
            owner[a:b] = n
        hits = {}
        for ln, T in TL.items():
            for _, j in T.overlap(TS):
                hits[(ln, owner[j])] = hits.get((ln, owner[j]), 0) + 1
        rows.append((dz, hits))
        del V, F, TS; gc.collect()
        if hits:
            rep(f"- +{dz:.2f}: " + ", ".join(f"{a}×{b} ({k})" for (a, b), k in sorted(hits.items()))
                + (" — at rest (seams where the undertray was split off body_shell, parts resting on it); separates on lift" if dz == 0 else " — **COLLISION**"))
    unexpected = [(dz, h) for dz, h in rows if h and dz > 0]
    last_hit = max([dz for dz, h in rows if h], default=None)
    rep(f"- steps with any contact: {sum(1 for _, h in rows if h)} / 25; last contact at +{last_hit:.2f}" if last_hit is not None else "- no contact at any step",
        f"- collisions from +0.05 to +1.20: {'**none — clean**' if not unexpected else str(len(unexpected)) + ' steps'}", "")


def check_clear():
    rep("## 5. Clearances", "")

    def min_vertical_gap(lower, upper):
        Tu = bvh([upper]); best = 9.0
        for v in lower.data.vertices:
            p = lower.matrix_world @ v.co
            h = Tu.ray_cast(p + Vector((0, 0, 1e-4)), Vector((0, 0, 1)), 1.0)
            if h[0] is not None:
                best = min(best, h[0].z - p.z)
        return best

    for mot, tub in (("motor_front", "frunk_tub"), ("motor_rear", "trunk_tub")):
        g = min_vertical_gap(OBJ[mot], OBJ[tub]); top = zr(OBJ[mot])[1]
        tmax = INR[mot]["top_max"]
        rep(f"- {mot} top z {top:.3f} (≤ {tmax:.3f}: {'yes' if top <= tmax + 1e-6 else '**NO**'}); "
            f"vertical gap to {tub} underside = {g:.3f} ({'OK ≥ 0.03' if g >= 0.03 - 1e-4 else '**< 0.03**'})")
    g = min_vertical_gap(OBJ["heat_pump"], OBJ["frunk_lid"])
    rep(f"- heat_pump top z {zr(OBJ['heat_pump'])[1]:.3f}; vertical gap to the closed frunk_lid {g:.3f}")
    bz = zr(OBJ["battery_pack"]); fz = zr(OBJ["cabin_floor"]); sz = zr(OBJ["body_shell"])
    rep(f"- battery_pack bottom z {bz[0]:.3f} above ground; body_shell lowest z {sz[0]:.3f} → "
        + ("flush with the underside" if abs(bz[0] - sz[0]) < 0.002 else f"offset {bz[0] - sz[0]:+.3f}"))
    ov = len(bvh([OBJ["battery_pack"]]).overlap(bvh([OBJ["cabin_floor"]])))
    rep(f"- battery_pack top z {bz[1]:.3f} vs cabin_floor bottom z {fz[0]:.3f}: gap {fz[0] - bz[1]:+.4f}, overlapping tris {ov} → "
        + ("touching, no overlap" if abs(fz[0] - bz[1]) < 0.0015 and ov == 0 else "**CHECK**"))
    for a, b in (("cargo_cover", "trunk_tub"), ("cargo_cover", "seat_rear"), ("sub_trunk", "motor_rear"), ("frunk_tub", "motor_front"), ("hv_cable_skateboard", "trunk_tub"), ("hv_cable_skateboard", "sub_trunk"),
                 ("hv_cable_body", "trunk_tub"), ("hv_cable_body", "hv_cable_skateboard"),
                 ("battery_pack", "skateboard_frame")):
        k = len(bvh([OBJ[a]]).overlap(bvh([OBJ[b]])))
        rep(f"- {a} vs {b}: {'no contact' if not k else str(k) + ' overlapping tris'}")
    rep("")


def check_hidden():
    W, H = XR["hidden_check_resolution"]
    rep(f"## 6. Hidden check — closed panels, rest glass; 4 standard views ray-cast at {W}×{H}", "",
        "Counts rays that reach an internal part (skateboard parts except wheels, tubs, heat pump, sub-trunk, HV cable). "
        "`direct` = nothing in front of it; `behind glass` = only rest glass (" + str(round(ST["materials"]["glass"]["alpha"] * 100)) + " % opaque) in front.", "")
    setup_camera()
    dg = bpy.context.evaluated_depsgraph_get()
    inner = {o.name for o in INTERNALS}
    for vn, dvn in VIEWS.items():
        frame(dvn)
        res = {"direct": {}, "behind glass": {}}
        cam_m = cam.matrix_world; fr = cam_data.view_frame(scene=scene)   # top-right, bottom-right, bottom-left, top-left
        for j in range(H):
            for i in range(W):
                u, v = (i + 0.5) / W, (j + 0.5) / H
                loc = fr[2].lerp(fr[1], u).lerp(fr[3].lerp(fr[0], u), v)
                o = cam_m.translation; dvec = (cam_m @ loc - o).normalized()
                through_glass = False
                for _ in range(6):
                    hit, hp, hn, fi, ob, _m = scene.ray_cast(dg, o, dvec)
                    if not hit:
                        break
                    if ob.name == "glass":
                        through_glass = True; o = hp + dvec * 1e-4; continue
                    if ob.name in inner:
                        k = "behind glass" if through_glass else "direct"
                        res[k][ob.name] = res[k].get(ob.name, 0) + 1
                    break
        rep(f"- {vn}: direct {res['direct'] or 'none'}; behind glass {res['behind glass'] or 'none'}")
    rep("")


def check_tris():
    rep("## 7. Triangles", "", "| collection | part | tris |", "|---|---|---|")
    ctot = {}
    for c in ("SKATEBOARD", "BODY", "CABIN"):
        for o in sorted(mesh_list(COLL[c]), key=lambda o: o.name):
            rep(f"| {c} | {o.name} | {tris(o)} |"); ctot[c] = ctot.get(c, 0) + tris(o)
    new_int = sum(tris(o) for o in INTERNALS) + sum(tris(o) for o in CAB)
    total = sum(ctot.values())
    ext = sum(tris(o) for o in EXTERIOR)
    wh = sum(tris(o) for o in SKB if o.name.split("_")[0] in WHEELY)
    rep("", "; ".join(f"{c} {t}" for c, t in ctot.items()),
        f"- body + glass + lids + lights + mirrors: {ext} / 110000 → {'OK' if ext <= 110000 else '**OVER**'}",
        f"- wheels (tyres, rims, discs, calipers): {wh} / 60000 → {'OK' if wh <= 60000 else '**OVER**'}",
        f"- internals + cabin: {new_int}",
        f"- whole car: {total} / 240000 → {'OK' if total <= 240000 else '**OVER**'}", "")


def check_meta():
    rep("## 8. Materials", "")
    for m in sorted(bpy.data.materials, key=lambda m: m.name):
        if m.users == 0 or not m.node_tree:
            continue
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is None:
            continue
        c = b.inputs["Base Color"].default_value
        hexc = "#" + "".join(f"{int(round((x ** (1 / 2.4) * 1.055 - 0.055 if x > 0.0031308 else x * 12.92) * 255)):02X}" for x in c[:3])
        users = [o.name for o in OBJ if o.type == "MESH" and m.name in [mm.name for mm in o.data.materials if mm]]
        rep(f"- `{m.name}` {hexc}, roughness {b.inputs['Roughness'].default_value:.2f} — {', '.join(users)}")
    rep("", "## 9. Custom properties (→ glTF extras)", "",
        "| object | system | label | group | explode [x,d,z] | cast_shadow | other |", "|---|---|---|---|---|---|---|")
    missing = []
    for o in sorted([o for o in OBJ if o.users_collection and o.users_collection[0].name in COLL], key=lambda o: (o.type, o.name)):
        if o.type not in ("MESH", "EMPTY"):
            continue
        keys = {k: o[k] for k in o.keys()}
        if o.type == "MESH" and not all(k in keys for k in ("system", "label", "group", "explode", "cast_shadow")):
            missing.append(o.name)
        ex = keys.get("explode")
        other = {k: v for k, v in keys.items() if k not in ("system", "label", "group", "explode", "cast_shadow")}
        rep(f"| {o.name} | {keys.get('system', '')} | {keys.get('label', '')} | {keys.get('group', '')} | "
            f"{[round(float(x), 3) for x in ex] if ex is not None else ''} | {keys.get('cast_shadow', '')} | {other if other else ''} |")
    anchors = sorted(o.name for o in COLL["MARKERS"].objects if o.name.startswith("anchor_"))
    rep("", f"Meshes missing a metadata key: {missing or 'none'}", "", f"Anchors ({len(anchors)}): {', '.join(anchors)}", "")


# ====================================================================================================== RENDER SETUP
cam = cam_data = None


def setup_camera():
    global cam, cam_data
    if cam is None:
        cam_data = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_data)
        scene.collection.objects.link(cam); scene.camera = cam


def frame(direction, lens=50, margin=1.12, ortho=False, objs=None):
    objs = objs or [o for o in SKB + BODY + CAB if not o.hide_render]
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    tgt = sum(pts, Vector()) / len(pts)
    dv = Vector(direction).normalized()
    cam_data.type = "ORTHO" if ortho else "PERSP"
    cam_data.lens = lens; cam_data.sensor_width = 36; cam_data.sensor_fit = "HORIZONTAL"; cam_data.clip_end = 200
    dist = 8.0
    for _ in range(8):
        cam.location = tgt + dv * dist
        cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
        if ortho:
            cam_data.ortho_scale = 6
        bpy.context.view_layer.update()
        uv = np.array([tuple(world_to_camera_view(scene, cam, p))[:2] for p in pts])
        ext = max(np.abs(uv[:, 0] - 0.5).max() / 0.5, np.abs(uv[:, 1] - 0.5).max() / 0.5) * margin
        if ortho:
            cam_data.ortho_scale = 6 * ext; break
        dist *= ext
    bpy.context.view_layer.update()


def deg_dir(az, el):
    a, e = math.radians(az), math.radians(el)
    return (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))


VIEWS = {"front34": deg_dir(40, 18), "side": deg_dir(90, 0), "rear34": deg_dir(140, 18), "top": (0, 0, 1)}


def srgb_to_lin(h):
    h = h.lstrip("#")
    return [((int(h[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 if int(h[i:i + 2], 16) / 255 > 0.04045
            else int(h[i:i + 2], 16) / 255 / 12.92 for i in (0, 2, 4)]


def setup_render():
    """review lighting from style.json (same rig as the 2.1c+ body reviews)"""
    try: scene.render.engine = "BLENDER_EEVEE"
    except TypeError: scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x, scene.render.resolution_y = XR["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"; scene.view_settings.look = "None"
    try: scene.eevee.taa_render_samples = XR["samples"]
    except Exception: pass
    RV = ST.get("review", {})
    for attr, val in (("use_shadows", True), ("use_raytracing", True), ("shadow_pool_size", RV.get("shadow_pool", "512"))):
        try: setattr(scene.eevee, attr, val)
        except Exception: pass
    BG = srgb_to_lin("#F5F5F3")
    w = bpy.data.worlds.new("studio"); scene.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    b_env = nt.nodes.new("ShaderNodeBackground"); b_env.inputs[0].default_value = (*BG, 1); b_env.inputs[1].default_value = RV.get("env_strength", 0.22)
    b_cam = nt.nodes.new("ShaderNodeBackground"); b_cam.inputs[0].default_value = (*BG, 1); b_cam.inputs[1].default_value = 1.0
    mix = nt.nodes.new("ShaderNodeMixShader"); outw = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(b_env.outputs[0], mix.inputs[1])
    nt.links.new(b_cam.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], outw.inputs[0])
    LE = RV.get("lights", {"key": 120, "fill": 45, "top": 60, "rim": 35})
    for name, loc, energy, size in (("key", (4, -3, 6), LE["key"], 5), ("fill", (-5, 2, 4), LE["fill"], 6),
                                    ("top", (0, 0, 7), LE["top"], 7), ("rim", (0, 6, 3), LE["rim"], 4)):
        L = bpy.data.lights.new(name, "AREA"); L.energy = energy; L.size = size
        L.use_custom_distance = True; L.cutoff_distance = RV.get("light_cutoff_distance", 40.0)
        o = bpy.data.objects.new(name, L); scene.collection.objects.link(o)
        o.location = loc; o.rotation_euler = (Vector((0, 0, 0.5)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    gm = bpy.data.materials.new("ground_ao"); gm.use_nodes = True
    gnt = gm.node_tree; gnt.nodes.clear()
    ao = gnt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.5; ao.samples = 16
    mr = gnt.nodes.new("ShaderNodeMapRange"); mr.inputs[3].default_value = 0.55; mr.inputs[4].default_value = 1.0
    mul = gnt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
    mul.inputs[6].default_value = (*BG, 1)
    em = gnt.nodes.new("ShaderNodeEmission"); go = gnt.nodes.new("ShaderNodeOutputMaterial")
    gnt.links.new(ao.outputs["AO"], mr.inputs[0]); gnt.links.new(mr.outputs[0], mul.inputs[7])
    gnt.links.new(mul.outputs[2], em.inputs[0]); gnt.links.new(em.outputs[0], go.inputs[0])
    me = bpy.data.meshes.new("ground"); s = 20.0
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    g = bpy.data.objects.new("ground", me); scene.collection.objects.link(g); me.materials.append(gm)
    setup_camera()


def set_xray():
    """X-ray renders only: XR['transparent'] (and every CABIN part) at the X-ray alpha; XR['highlight'] opaque + slight emission"""
    xa = ST["materials"]["glass"]["xray_alpha"]
    names = [n for n in XR["transparent"] if not n.startswith("@")] + [o.name for o in CAB]
    mats = {m for n in names for m in OBJ[n].data.materials if m}
    for m in mats:
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is None:
            continue
        b.inputs["Alpha"].default_value = xa
        try: m.surface_render_method = "BLENDED"
        except Exception: pass
        m.use_backface_culling = True                  # each see-through surface counts once (no inner/back faces stacking up)
        try: m.use_transparency_overlap = False
        except Exception: pass
    for n in XR["highlight"]:
        for m in OBJ[n].data.materials:
            b = next((x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED"), None)
            if b is None:
                continue
            b.inputs["Alpha"].default_value = 1.0
            b.inputs["Emission Color"].default_value = b.inputs["Base Color"].default_value
            b.inputs["Emission Strength"].default_value = XR["highlight_emission"]


def render(name):
    scene.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("RENDERED", name)


def load_px(path):
    im = bpy.data.images.load(path, check_existing=False)
    w_, h_ = im.size
    a = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, 4)
    bpy.data.images.remove(im)
    return a


def side_by_side(pa, pb, out, half=False):
    A, B = load_px(pa), load_px(pb)
    if half:
        A, B = A[::2, ::2], B[::2, ::2]
    canvas = np.ones((A.shape[0], A.shape[1] + B.shape[1] + 8, 4), dtype=np.float32); canvas[..., :3] = 0.2
    canvas[:, :A.shape[1]] = A; canvas[:, A.shape[1] + 8:] = B
    cim = bpy.data.images.new("_sbs", canvas.shape[1], canvas.shape[0], alpha=True)
    cim.pixels.foreach_set(canvas.ravel()); cim.filepath_raw = out; cim.file_format = "PNG"; cim.save()
    bpy.data.images.remove(cim)
    print("COMPOSED", os.path.basename(out))


def fixed_cam(tgt_car, dv, dist, lens=50):
    cam_data.type = "PERSP"; cam_data.lens = lens; cam_data.sensor_width = 36; cam_data.sensor_fit = "HORIZONTAL"; cam_data.clip_end = 200
    tg = cb(*tgt_car); dv = Vector(dv).normalized()
    cam.location = tg + dv * dist; cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def render_step(step):
    setup_render()
    frunk, lift, sl = OBJ["frunk_lid"], OBJ[LIFT_NAME], OBJ["sub_trunk_lid"]
    if step == "01_front34":
        frame(deg_dir(40, 14))
    elif step == "02_side":
        frame(deg_dir(90, 0), lens=70)
    elif step == "03_rear34":
        frame(deg_dir(140, 16))                     # car-left rear quarter = charge-port side
    elif step == "04_front":
        frame(deg_dir(0, 6), lens=70)
    elif step == "05_rear":
        frame(deg_dir(180, 6), lens=70)
    elif step == "06_details_closeup":             # car-left doors: shut lines, flush handles, B-pillar, rocker, repeater, mirror
        fixed_cam((-0.80, 1.75, 0.70), deg_dir(78, 6), 3.0, 50)
    elif step == "07_nose_closeup":
        fixed_cam((-0.15, 0.25, 0.48), deg_dir(28, 8), 2.2, 50)
    elif step == "08_quarter_window_closeup":
        fixed_cam((-0.78, 3.05, 1.02), deg_dir(100, 8), 1.9, 50)
    elif step == "09_lids_open":
        frunk.rotation_euler.x = math.radians(ST["frunk"]["test_angle_deg"])
        lift.rotation_euler.x = math.radians(ST["liftgate"]["test_angle_deg"])
        bpy.context.view_layer.update()
        frame(deg_dir(62, 26))
    elif step == "10_xray":
        set_xray(); frame(VIEWS["front34"])
    elif step == "11_skateboard":
        for o in OBJ:
            if o.type == "MESH" and o not in SKB and o.name != "ground":
                o.hide_render = True
        frame(deg_dir(40, 35), objs=SKB)
    elif step in ("12a_saloon", "12b_crossover"):  # one fixed camera for both builds
        fixed_cam((0.0, 2.0, 0.55), deg_dir(40, 14), 9.6, 50)
    elif step == "13_side_ortho":                   # orthographic side (car-left), fixed scale: used for the numbers-only overlay
        cam_data.type = "ORTHO"; cam_data.ortho_scale = 4.8; cam_data.sensor_fit = "HORIZONTAL"; cam_data.clip_end = 200
        cam.location = cb(-8.0, 2.0, 0.62); cam.rotation_euler = (math.pi / 2, 0.0, math.pi / 2)   # looks along -x, z up, rear (+y) to image right
        bpy.context.view_layer.update()
        W_, H_ = XR["resolution"]
        json.dump(dict(ortho_scale=4.8, centre_d=2.0, centre_z=0.62, width=W_, height=H_, view="car-left, nose at image left"),
                  open(os.path.join(OUT, "13_side_ortho.json"), "w"))
    else:
        raise SystemExit("unknown step " + step)
    render(step)


# ====================================================================================================== MAIN
CHECKS = {"dims": check_dims, "profile": check_profile, "fit": check_fit, "lids": check_lids, "lift": check_lift, "clear": check_clear, "hidden": check_hidden,
          "tris": check_tris, "meta": check_meta}
if MODE == "checks":
    todo = [c for c in os.environ.get("REVIEW_CHECKS", ",".join(CHECKS)).split(",") if c]
    if todo[0] == "dims":
        open(REPORT, "w", encoding="utf-8").write("\n".join([
            f"# Stage {STAGE} review — compact-crossover body + re-fitted internals", "",
            "Built by `build_body.py` (from `spec/reference_y.json` + `spec/style.json`) and `build_internals.py`; checked by "
            "`model/scripts/review_2_4.py`, one check group per Blender process, results appended as each check finishes.", "",
            "Anchors resolved for the internals (car frame): " + ", ".join(f"{k} {v}" for k, v in ANC.items()), "", ""]))
    for c in todo:
        CHECKS[c]()
        gc.collect()
        print("CHECK_DONE", c)
elif MODE == "render":
    render_step(os.environ["REVIEW_STEP"])
elif MODE == "compose":
    p = lambda n: os.path.join(OUT, n + ".png")
    side_by_side(p("12a_saloon"), p("12b_crossover"), p("12_compare"), half=True)
print("REVIEW_DONE", MODE)
