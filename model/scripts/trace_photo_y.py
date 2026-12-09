"""Stage 2.4 photo tracing helper (private reference photos stay in landing/ref/, git-ignored).

  python -I trace_photo_y.py crop <photo> <x0> <y0> <x1> <y1> <scale> <out.png>   grid crop for reading pixel coordinates
  python -I trace_photo_y.py overlay <photo> <points.json> <out.png>             traced points drawn over the photo
  python -I trace_photo_y.py reference <trace_px.json> <reference_y.json>         calibrate (pinhole) + write the reference
  python -I trace_photo_y.py model_overlay <side_ortho.png> <side_ortho.json> <reference_y.json> <out.png>
                                                                    reference numbers drawn over the model's ortho side render
                                                                    (no photo pixels: review image 13_overlay_side)

Outputs go to model/review/2.4/ (git-ignored). Only numbers derived from the trace are committed (reference_y.json);
no photo pixels ever leave the ignored folders.
"""
import sys, json, math
import numpy as np
from PIL import Image, ImageDraw


def crop(photo, x0, y0, x1, y1, s, out):
    im = Image.open(photo).convert("RGB").crop((x0, y0, x1, y1))
    im = im.resize(((x1 - x0) * s, (y1 - y0) * s), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for x in range(x0 - x0 % 10 + 10, x1, 10):
        X = (x - x0) * s
        dr.line([(X, 0), (X, im.height)], fill=(0, 200, 255) if x % 50 else (255, 0, 255), width=1)
        if x % 50 == 0:
            dr.text((X + 2, 2), str(x), fill=(255, 0, 255))
    for y in range(y0 - y0 % 10 + 10, y1, 10):
        Y = (y - y0) * s
        dr.line([(0, Y), (im.width, Y)], fill=(0, 200, 255) if y % 50 else (255, 0, 255), width=1)
        if y % 50 == 0:
            dr.text((2, Y + 2), str(y), fill=(255, 0, 255))
    im.save(out)


def overlay(photo, pts_json, out):
    im = Image.open(photo).convert("RGB")
    s = 2
    im = im.resize((im.width * s, im.height * s), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    P = json.load(open(pts_json, encoding="utf-8"))
    cols = [(255, 0, 0), (0, 160, 255), (0, 200, 0), (255, 140, 0), (200, 0, 255), (0, 220, 220), (255, 230, 0)]
    lines = {k: v for k, v in P.items() if isinstance(v, list) and v and isinstance(v[0], list)}
    lines.update(P.get("lines", {}))
    for k, (name, poly) in enumerate(lines.items()):
        c = cols[k % len(cols)]
        pts = [(x * s, y * s) for x, y in poly]
        if len(pts) > 1:
            dr.line(pts, fill=c, width=2)
        for x, y in pts:
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], outline=c)
    ell = dict(P.get("ellipses", {}))
    for k in ("front", "rear"):
        if f"wheel_centre_{k}" in P and f"tyre_bottom_{k}" in P:
            (cx, cy), (_, by) = P[f"wheel_centre_{k}"], P[f"tyre_bottom_{k}"]
            ell[k] = (cx, cy, by - cy, by - cy)
    for name, (cx, cy, rx, ry) in ell.items():
        dr.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], outline=(255, 0, 0), width=2)
        dr.line([((cx - 4) * s, cy * s), ((cx + 4) * s, cy * s)], fill=(255, 0, 0), width=2)
        dr.line([(cx * s, (cy - 4) * s), (cx * s, (cy + 4) * s)], fill=(255, 0, 0), width=2)
    im.save(out)


# ---------------------------------------------------------------- calibration + reference
K = 4.0 / 4751                                   # manual mm -> model units (overall length 4.0)
MANUAL_MM = dict(length=4751, width_excl_mirrors=1921, width_incl_mirrors=2129, height=1624, wheelbase=2890,
                 front_overhang=875, rear_overhang=986, ground_clearance=167, track=1636)
TYRE = dict(outer_radius=0.295, width=0.215, rim_diameter_in=19)
U0, V0 = 444.5, 250.0                            # principal point = image centre (889 x 500)
# lateral distance of each traced feature from the car centreline (towards the camera), metres (model units)
LAT = dict(top=0.0, nose=0.0, tail=0.0, bottom=0.7, arch_front=0.80, arch_rear=0.80, dlo=0.68, b_pillar=0.68, c_divider=0.66,
           door_cut_front=0.80, door_cut_mid=0.80, door_cut_rear=0.79, handle_front=0.80, handle_rear=0.79, headlight=0.62,
           taillight=0.66, liftgate_cut=0.60, repeater=0.80, mirror=0.92, rocker=0.78, front_marker=0.62)


def calibrate(T):
    """pinhole camera (focal F px, distance D to the car centreline, position d_cam/z_cam, roll) fitted to the
    wheel centres + tyre contact points (side plane), bumper tips and roof top (centreline)."""
    WB, DF, R = MANUAL_MM["wheelbase"] * K, MANUAL_MM["front_overhang"] * K, TYRE["outer_radius"]
    DR, HGT = DF + WB, MANUAL_MM["height"] * K

    def derot(p, th):
        c, s_ = math.cos(-th), math.sin(-th); x, y = p[0] - U0, p[1] - V0
        return np.array([U0 + c * x - s_ * y, V0 + s_ * x + c * y])

    def proj(d, z, lat, P):
        F, D, dc, zc, th = P
        return np.array([U0 + F * (d - dc) / (D - lat), V0 - F * (z - zc) / (D - lat)])
    top_p = min(T["top"], key=lambda p: p[1])
    obs = [(T["wheel_centre_front"], (DF, R, 0.75), (1, 1)), (T["wheel_centre_rear"], (DR, R, 0.75), (1, 1)),
           (T["tyre_bottom_front"], (DF, 0.0, 0.80), (0, 1)), (T["tyre_bottom_rear"], (DR, 0.0, 0.80), (0, 1)),
           (T["nose_tip"], (0.0, 0.0, 0.0), (1, 0)), (T["tail_tip"], (4.0, 0.0, 0.0), (1, 0)), (top_p, (0.0, HGT, 0.0), (0, 1))]

    def resid(P):
        r = []
        for p, (d, z, lat), (wu, wv) in obs:
            q = derot(p, P[4]); m = proj(d, z, lat, P)
            r += ([q[0] - m[0]] if wu else []) + ([q[1] - m[1]] if wv else [])
        return np.array(r)
    P = np.array([2400.0, 12.0, 2.0, 1.0, 0.0])
    for _ in range(80):
        r = resid(P); J = np.zeros((len(r), 5))
        for k in range(5):
            dP = np.zeros(5); dP[k] = 1e-6 * max(1, abs(P[k])); J[:, k] = (resid(P + dP) - r) / dP[k]
        st = np.linalg.lstsq(J, -r, rcond=None)[0]; P = P + st
        if np.abs(st).max() < 1e-10:
            break
    F, D, dc, zc, th = P

    def to_car(p, lat):
        q = derot(p, th); s_ = (D - lat) / F
        return [round(float(dc + (q[0] - U0) * s_), 4), round(float(zc - (q[1] - V0) * s_), 4)]
    car = {k: [to_car(p, LAT[k]) for p in v] for k, v in T.items() if k in LAT}
    fit = dict(focal_px=round(float(F), 1), camera_distance_to_centreline=round(float(D), 3), camera_d=round(float(dc), 3),
               camera_z=round(float(zc), 3), roll_deg=round(math.degrees(th), 3), rms_px=round(float(np.sqrt(np.mean(resid(P) ** 2))), 2),
               px_per_unit_side_plane=round(float(F / (D - 0.8)), 1), px_per_unit_centreline=round(float(F / D), 1))
    return car, fit


def polyline_z(poly, d):
    a = np.array(sorted(poly)); return float(np.interp(d, a[:, 0], a[:, 1]))


def reference(trace_px, out):
    T = json.load(open(trace_px, encoding="utf-8"))
    car, fit = calibrate(T)
    k = K; L = 4.0
    WB, FOH, ROH = MANUAL_MM["wheelbase"] * k, MANUAL_MM["front_overhang"] * k, MANUAL_MM["rear_overhang"] * k
    W, WM, H = MANUAL_MM["width_excl_mirrors"] * k, MANUAL_MM["width_incl_mirrors"] * k, MANUAL_MM["height"] * k
    TR_ = MANUAL_MM["track"] * k; GC = MANUAL_MM["ground_clearance"] * k
    R, TW = TYRE["outer_radius"], TYRE["width"]
    # side silhouette at 80 stations: top = roof/bonnet outline, nose/tail faces close the ends; bottom = lowest body edge
    top = sorted(car["top"]); bot = sorted(car["bottom"])
    SD = [round(0.025 + 0.05 * i, 3) for i in range(80)]
    nose_lo = min(car["nose"], key=lambda p: p[1]); tail_lo = min(car["tail"], key=lambda p: p[1])
    rows = []
    for d in SD:
        tz = polyline_z(top, d)
        bz = polyline_z(bot + [nose_lo, tail_lo], d)
        rows.append(dict(d=d, top_z=round(tz, 4), bottom_z=round(bz, 4)))
    # plan shape: no straight-down photo -> rounded-rectangle estimate at the manual width (flagged in the notes)
    PL = dict(nose_round_d=0.50, tail_round_d=0.45, nose_tip_half_width=0.42, tail_tip_half_width=0.50)
    plan = []
    for d in SD:
        if d < PL["nose_round_d"]:
            t = d / PL["nose_round_d"]; hw = PL["nose_tip_half_width"] + (W / 2 - PL["nose_tip_half_width"]) * math.sqrt(1 - (1 - t) ** 2)
        elif d > L - PL["tail_round_d"]:
            t = (L - d) / PL["tail_round_d"]; hw = PL["tail_tip_half_width"] + (W / 2 - PL["tail_tip_half_width"]) * math.sqrt(1 - (1 - t) ** 2)
        else:
            hw = W / 2
        plan.append(dict(d=d, max_half_width=round(hw, 4)))
    tp = np.array(top)
    i_peak = int(np.argmax(tp[:, 1]))
    ws_base = min(car["top"], key=lambda p: abs(p[0] - car["door_cut_front"][0][0]))       # windscreen foot ~ above the front door cut
    dlo = np.array(car["dlo"]); q_tip = dlo[np.argmax(dlo[:, 0])]
    d_h = round(float(q_tip[0]) + 0.06, 4)                     # liftgate hinge / roof rear edge just behind the quarter-window tip
    hinge = [d_h, round(polyline_z(top, d_h), 4)]
    spoiler = max(car["top"], key=lambda p: p[0])
    wheels = {}
    for key, d, sgn in (("FL", FOH, -1), ("FR", FOH, 1), ("RL", FOH + WB, -1), ("RR", FOH + WB, 1)):
        arch = np.array(car["arch_front" if key[0] == "F" else "arch_rear"])
        wheels[key] = dict(centre=[round(sgn * TR_ / 2, 4), round(d, 4), R], tyre_radius=R, tyre_width=TW,
                           tyre_x_inner=round(TR_ / 2 - TW / 2, 4), tyre_x_outer=round(TR_ / 2 + TW / 2, 4),
                           rim_radius=round(TYRE["rim_diameter_in"] * 25.4 / 2 * k, 4), disc_radius=0.15,
                           arch_top_z=round(float(arch[:, 1].max()), 4))
    feats = {kk: car[kk] for kk in ("dlo", "b_pillar", "c_divider", "door_cut_front", "door_cut_mid", "door_cut_rear",
                                    "handle_front", "handle_rear", "headlight", "taillight", "liftgate_cut", "repeater",
                                    "mirror", "rocker", "front_marker", "arch_front", "arch_rear", "nose", "tail")}
    mir = np.array(car["mirror"])
    R_ = dict(
        meta=dict(source="Owner's manual of the reference compact crossover, model-year range 2020-2024, dimensions; side "
                         "features traced (numbers only) from a private side photo, pinhole-calibrated",
                  scale_k="model units per mm = 4.0 / 4751 (overall length 4.0)", manual_mm=MANUAL_MM, tyre=TYRE,
                  car_frame="x = right(+)/left(-); d = distance back from front bumper tip (0..4); z = up from ground",
                  to_blender="bx = -x, by = d - 2.0, bz = z", calibration=fit, lateral_depths=LAT,
                  notes=["plan shape is an estimate (rounded rectangle at the manual width): no top or straight front/rear photo",
                         "side features are on the car's left side; the car is treated as symmetric"]),
        ground_clearance=dict(value=round(GC, 4), note="manual"),
        overall=dict(length=L, width_body_excl_mirrors=round(W, 4), width_incl_mirrors=round(WM, 4), height=round(H, 4),
                     mirror_box=dict(x=[round(W / 2, 4), round(WM / 2, 4)], d=[float(mir[:, 0].min()), float(mir[:, 0].max())],
                                     z=[float(mir[:, 1].min()), float(mir[:, 1].max())])),
        chassis=dict(wheelbase=round(WB, 4), front_axle_d=round(FOH, 4), rear_axle_d=round(FOH + WB, 4), front_overhang=round(FOH, 4),
                     rear_overhang=round(ROH, 4), front_track=round(TR_, 4), rear_track=round(TR_, 4), axle_height=R),
        wheels=wheels,
        side_profile_points=dict(
            bumper_nose=dict(d=0.0, z=round(float(np.mean([p[1] for p in car["nose"]])), 4)),
            windscreen_base=dict(d=ws_base[0], z=ws_base[1]),
            roof_peak=dict(d=float(tp[i_peak, 0]), z=float(tp[i_peak, 1])),
            liftgate_hinge=dict(d=hinge[0], z=hinge[1]),
            quarter_window_tip=dict(d=float(q_tip[0]), z=float(q_tip[1])),
            rear_glass_base=dict(d=spoiler[0], z=spoiler[1]),
            b_pillar_d=round(float(np.mean(np.array(car["b_pillar"])[:, 0])), 4),
            c_divider_d=round(float(np.mean(np.array(car["c_divider"])[:, 0])), 4),
            beltline_z=round(float(np.median([p[1] for p in car["dlo"] if p[1] < 0.95])), 4)),
        silhouettes=dict(stations=80, side_profile_centreline=rows, plan_half_width_body=plan, plan_shape_estimate=PL,
                         method="pinhole-calibrated side-photo trace (top/bottom outline); plan = estimate"),
        side_features=feats)
    json.dump(R_, open(out, "w", encoding="utf-8"), indent=1)
    print("REFERENCE written", out, "fit", fit)


def model_overlay(render_png, cam_json, ref_json, out):
    im = Image.open(render_png).convert("RGB"); C = json.load(open(cam_json)); R = json.load(open(ref_json, encoding="utf-8"))
    W_, H_ = im.size; ppu = W_ / C["ortho_scale"]
    px = lambda d, z: (W_ / 2 + (d - C["centre_d"]) * ppu, H_ / 2 - (z - C["centre_z"]) * ppu)
    dr = ImageDraw.Draw(im)
    rows = R["silhouettes"]["side_profile_centreline"]
    dr.line([px(r["d"], r["top_z"]) for r in rows], fill=(230, 30, 30), width=3)
    dr.line([px(r["d"], r["bottom_z"]) for r in rows], fill=(230, 30, 30), width=3)
    for r in rows[::4]:
        x, y = px(r["d"], r["top_z"]); dr.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(230, 30, 30))
    cols = {"dlo": (20, 120, 255), "b_pillar": (20, 120, 255), "c_divider": (20, 120, 255), "door_cut_front": (255, 140, 0), "door_cut_mid": (255, 140, 0),
            "door_cut_rear": (255, 140, 0), "handle_front": (0, 170, 90), "handle_rear": (0, 170, 90), "headlight": (160, 60, 220), "taillight": (160, 60, 220),
            "liftgate_cut": (255, 140, 0), "repeater": (0, 170, 90), "mirror": (0, 170, 90), "arch_front": (0, 190, 200), "arch_rear": (0, 190, 200),
            "nose": (230, 30, 30), "tail": (230, 30, 30), "front_marker": (0, 170, 90)}
    for k, c in cols.items():
        pts = [px(*p) for p in R["side_features"][k]]
        dr.line(pts, fill=c, width=2)
    for k in ("FL", "RL"):
        w = R["wheels"][k]; x, y = px(w["centre"][1], w["centre"][2]); r = w["tyre_radius"] * ppu
        dr.ellipse([x - r, y - r, x + r, y + r], outline=(230, 30, 30), width=2); dr.line([x - 8, y, x + 8, y], fill=(230, 30, 30), width=2)
        dr.line([x, y - 8, x, y + 8], fill=(230, 30, 30), width=2)
    legend = [("silhouette top/bottom, nose, tail, wheels (reference_y)", (230, 30, 30)), ("DLO, B-pillar, divider", (20, 120, 255)),
              ("door cuts, liftgate cut", (255, 140, 0)), ("handles, repeater, mirror, marker", (0, 170, 90)), ("wheel arches", (0, 190, 200)),
              ("head / tail lights", (160, 60, 220))]
    for i, (t, c) in enumerate(legend):
        dr.rectangle([20, 20 + 22 * i, 40, 34 + 22 * i], fill=c); dr.text((48, 20 + 22 * i), t, fill=(30, 30, 30))
    dr.text((20, H_ - 30), "13_overlay_side: reference numbers (lines) over the built model (orthographic, car-left). No photo pixels.", fill=(30, 30, 30))
    im.save(out)
    print("OVERLAY written", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "crop":
        crop(a[1], *map(int, a[2:7]), a[7])
    elif a[0] == "overlay":
        overlay(a[1], a[2], a[3])
    elif a[0] == "reference":
        reference(a[1], a[2])
    elif a[0] == "model_overlay":
        model_overlay(a[1], a[2], a[3], a[4])
