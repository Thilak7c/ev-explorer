"""Stage 2.3: export model/build/ev_car.blend for the website.

Run: blender.exe -b --factory-startup --python model/scripts/export_web.py
Writes:
  landing/assets/ev_car.glb         uncompressed glTF binary
  landing/assets/ev_car.draco.glb   Draco-compressed
  landing/assets/ev_car.parts.json  per-part metadata in Three.js coordinates (what the website reads)

Axes: glTF/Three.js +Y up, front of the car = +Z, car-left = +X, car-right = -X; metres (length 4.0, wheels on y = 0).
Blender (x, y, z) -> Three.js (x, z, -y). Car frame [x right+, d back, z up] -> Three.js (-x, z, 2 - d) for points
and (-x, z, -d) for offsets.
"""
import bpy, json, os, struct, math

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
ROOT = os.path.dirname(MODEL)
ST = json.load(open(os.path.join(MODEL, "spec", "style.json"), encoding="utf-8"))
EX = ST["export"]
OUT = os.path.join(ROOT, "landing", "assets")
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=os.path.join(MODEL, "build", "ev_car.blend"))
scene = bpy.context.scene
bpy.context.view_layer.update()
OBJ = bpy.data.objects


def r(v, n=4):
    return [round(float(a), n) + 0.0 for a in v]


def b2t(v):                                   # Blender world point -> Three.js
    return r((v[0], v[2], -v[1]))


def car_off_to_t(e):                          # car-frame offset [x, d, z] -> Three.js offset
    return r((-e[0], e[2], -e[1]))


# ---------------------------------------------------------------- materials: emission off on every mat_* (the website drives it)
for m in bpy.data.materials:
    if not m.name.startswith("mat_") or not m.node_tree:
        continue
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is not None:
        b.inputs["Emission Strength"].default_value = 0.0

# ---------------------------------------------------------------- glTF export (option names filtered to what this Blender offers)
OPTS = {p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
base = dict(export_format="GLB", export_yup=True, export_extras=True, export_apply=False, export_cameras=False,
            export_lights=False, export_animations=False, export_materials="EXPORT", export_normals=True,
            export_texcoords=True, export_tangents=False, export_attributes=False, use_visible=False,
            use_active_scene=True, export_hierarchy_flatten_objs=False, export_gpu_instances=False)
D = EX["draco"]
variants = {
    "ev_car.glb": dict(export_draco_mesh_compression_enable=False),
    "ev_car.draco.glb": dict(export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=D["level"],
                             export_draco_position_quantization=D["position_bits"], export_draco_normal_quantization=D["normal_bits"],
                             export_draco_texcoord_quantization=D["texcoord_bits"], export_draco_color_quantization=D["color_bits"],
                             export_draco_generic_quantization=D["generic_bits"]),
}


def glb_json(path):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + n].decode("utf-8"))


REPORT = {}
for fname, extra in variants.items():
    kw = {k: v for k, v in {**base, **extra}.items() if k in OPTS}
    path = os.path.join(OUT, fname)
    bpy.ops.export_scene.gltf(filepath=path, **kw)
    J = glb_json(path)
    REPORT[fname] = dict(bytes=os.path.getsize(path), nodes=len(J.get("nodes", [])), meshes=len(J.get("meshes", [])),
                         materials=len(J.get("materials", [])), anims=len(J.get("animations", [])),
                         cameras=len(J.get("cameras", [])), ext=J.get("extensionsUsed", []),
                         blend_mats=[m["name"] for m in J.get("materials", []) if m.get("alphaMode") == "BLEND"])
    print("EXPORTED", fname, json.dumps(REPORT[fname]))

# ---------------------------------------------------------------- parts.json
SYS = ST["systems"]
parts, anchors = {}, {}
for o in sorted(OBJ, key=lambda o: o.name):
    if o.name.startswith("anchor_"):
        anchors[o.name] = dict(of=o.get("anchor_of"), label=o.get("label"), position=b2t(o.matrix_world.translation),
                               parent=o.parent.name if o.parent else None)
        continue
    if "system" not in o.keys():
        continue
    p = dict(type=o.type.lower(), system=o["system"], label=o["label"], group=o["group"],
             explode=car_off_to_t(o["explode"]), parent=o.parent.name if o.parent else None,
             origin=b2t(o.matrix_world.translation))
    if o.type == "MESH":
        p["cast_shadow"] = bool(o.get("cast_shadow", True))
        p["materials"] = [m.name for m in o.data.materials if m]
    if "rotate" in o.keys():
        p["rotate"] = bool(o["rotate"])
        if o["rotate"]:
            p["rotate_axis"] = "local x (wheel axle)"
    if "hinge_axis" in o.keys():
        ang = o.get("test_angle_deg")
        if o.name == "sub_trunk_lid":
            ang = ST["internals"]["sub_trunk"]["lid_open_deg"]
        p["hinge"] = dict(axis="local x", positive_opens=True, test_angle_deg=ang, note=str(o["hinge_axis"]))
    if o.get("explode_note"):
        p["explode_note"] = str(o["explode_note"])
    if o.get("note"):
        p["note"] = str(o["note"])
    a = OBJ.get("anchor_" + o.name)
    if a is not None:
        p["anchor"] = b2t(a.matrix_world.translation)
    parts[o.name] = p

import numpy as np
_P = np.vstack([np.array([b2t(o.matrix_world @ v.co) for v in o.data.vertices]) for o in OBJ if o.type == "MESH"])
BBOX = dict(min=r(_P.min(0), 3), max=r(_P.max(0), 3), size=r(_P.max(0) - _P.min(0), 3))
info = dict(
    _about="EV Explorer model metadata for the website. Generated by model/scripts/export_web.py from model/build/ev_car.blend.",
    axes=dict(up="+Y", front="+Z", car_left="+X", car_right="-X", units="metres", ground="y = 0",
              car_to_three="point [x right+, d back, z up] -> (-x, z, 2 - d); offset -> (-x, z, -d)"),
    bbox=BBOX,
    files=dict(glb="ev_car.glb", draco="ev_car.draco.glb"),
    systems={k: v for k, v in SYS.items() if isinstance(v, str)},
    groups=dict(body=dict(explode=car_off_to_t(ST["metadata"]["body"])), cabin=dict(explode=car_off_to_t(ST["metadata"]["cabin"])),
                skateboard=dict(explode=[0.0, 0.0, 0.0])),
    xray=dict(alpha=ST["materials"]["glass"]["xray_alpha"], glass_rest_alpha=ST["materials"]["glass"]["alpha"],
              highlight=ST["review"]["xray"]["highlight"], highlight_emission=ST["review"]["xray"]["highlight_emission"]),
    drive_side=ST["drive_side"],
    parts=parts, anchors=anchors)
with open(os.path.join(OUT, "ev_car.parts.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, indent=1)
print("PARTS", len(parts), "ANCHORS", len(anchors))
tris = sum(len(p.vertices) - 2 for o in OBJ if o.type == "MESH" for p in o.data.polygons)
print("EXPORT_DONE tris", tris, json.dumps(REPORT))
