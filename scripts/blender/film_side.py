"""One side of the split-screen film: a cinematic Blender render of a REAL recorded CybORG mission.

Every position, link, compromise and defender action comes from the recorded trace
(scripts/record_traces.py); Blender only draws it. scripts/make_film.py renders two sides
(e.g. no defence vs. the learned defenders on the same mission) and joins them.

    blender -b -P scripts/blender/film_side.py -- --trace results/traces/sleep__default__10000000.json \
        --out media/film/left.mp4 --label "NO DEFENCE" --accent grey [--still 300] [--res 960 960]

Visual language (kept deliberately small so it reads at a glance)
    drone + the glow on the ground under it   blue = defended, amber = attacker foothold,
                                              red = seized by the attacker, grey = no defender
    red shockwave                             a drone has just been seized
    green shockwave                           a defender has just recaptured a drone
    green beam                                a defender is trying to recapture a drone (RetakeControl)
"""
import json
import math
import sys
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None, n=1, cast=str):
    if name in argv:
        i = argv.index(name)
        vals = [cast(v) for v in argv[i + 1:i + 1 + n]]
        return vals if n > 1 else vals[0]
    return default


TRACE = Path(arg("--trace"))
OUT = Path(arg("--out", "media/film/side.mp4"))
LABEL = arg("--label", "DEFENDERS")
ACCENT = arg("--accent", "blue")
FPS_STEP = arg("--frames-per-step", 2, cast=int)
RES = arg("--res", [960, 960], n=2, cast=int)
SAMPLES = arg("--samples", 8, cast=int)
STILL = arg("--still", None, cast=int)
FONT_BOLD = arg("--font", "/usr/share/fonts/truetype/lato/Lato-Black.ttf")
FONT_TEXT = arg("--font-text", "/usr/share/fonts/truetype/lato/Lato-Bold.ttf")

data = json.loads(TRACE.read_text())
frames = data["frames"]
drones = sorted(frames[0]["drones"], key=lambda h: int(h.split("_")[-1]))
SCALE, ALT = 0.6, 3.2
OFF = 50 * SCALE


def world(pos, h=ALT):
    return (pos[0] * SCALE - OFF, -(pos[1] * SCALE - OFF), h)


def fr(step):
    return 1 + step * FPS_STEP


# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.fps = 30
scene.frame_start, scene.frame_end = 1, fr(len(frames) - 1) + 60
try:
    scene.eevee.taa_render_samples = SAMPLES
except AttributeError:
    pass
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
w = bpy.data.worlds.new("World")
scene.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.003, 0.005, 0.012, 1)

BLUE, AMBER, RED, GREY = (0.08, 0.38, 1.0), (1.0, 0.55, 0.05), (1.0, 0.04, 0.03), (0.32, 0.35, 0.40)
GREEN, LINK = (0.15, 1.0, 0.4), (0.25, 0.45, 1.0)
ACC = {"blue": (0.25, 0.6, 1.0), "grey": (0.75, 0.78, 0.85), "red": (1.0, 0.25, 0.2)}[ACCENT]


def emission_mat(name, rgb, strength=3.0, base=(0.02, 0.02, 0.03)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Emission Color"].default_value = (*rgb, 1)
    b.inputs["Emission Strength"].default_value = strength
    b.inputs["Roughness"].default_value = 0.4
    b.inputs["Metallic"].default_value = 0.3
    return m


def sock(mat, name="Emission Color"):
    return mat.node_tree.nodes["Principled BSDF"].inputs[name]


def fcurves(action):
    """F-curves of an action in both the legacy and the layered (Blender 4.4+/5) action layouts."""
    if action is None:
        return []
    if getattr(action, "fcurves", None):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out += list(bag.fcurves)
    return out


def set_interp(idblock, kind, easing=None):
    ad = idblock.animation_data
    for fc in fcurves(ad.action if ad else None):
        for kp in fc.keyframe_points:
            kp.interpolation = kind
            if easing:
                kp.easing = easing


def key_value(s, value, frame):
    s.default_value = value
    s.keyframe_insert("default_value", frame=frame)


def key_hide(obj, hidden, frame):
    obj.hide_render = hidden
    obj.keyframe_insert("hide_render", frame=frame)


def key_scale(obj, s, frame):
    obj.scale = (s, s, s)
    obj.keyframe_insert("scale", frame=frame)


# ------------------------------------------------------------------ ground: dark floor + faint grid
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
bpy.context.object.data.materials.append(emission_mat("floor", (0, 0, 0), 0.0, base=(0.006, 0.008, 0.014)))
bpy.ops.mesh.primitive_grid_add(x_subdivisions=25, y_subdivisions=25, size=OFF * 2.4, location=(0, 0, 0.01))
g = bpy.context.object
g.modifiers.new("wire", "WIREFRAME").thickness = 0.04
g.data.materials.append(emission_mat("grid", (0.06, 0.12, 0.28), 0.6))


# ------------------------------------------------------------------ drone model
def build_drone():
    parts = []
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, segments=24, ring_count=12)
    body = bpy.context.object
    body.scale = (1, 1, 0.45)
    parts.append(body)
    for ang in (45, 135):
        bpy.ops.mesh.primitive_cube_add(size=1)
        a = bpy.context.object
        a.scale = (2.3, 0.14, 0.08)
        a.rotation_euler = (0, 0, math.radians(ang))
        parts.append(a)
    for sx in (-1, 1):
        for sy in (-1, 1):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.42, minor_radius=0.07,
                                             location=(sx * 0.81, sy * 0.81, 0.12))
            parts.append(bpy.context.object)
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.join()
    me = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object)
    return me


drone_mesh = build_drone()
bpy.ops.mesh.primitive_circle_add(vertices=48, radius=1.0, fill_type="TRIFAN")
disc_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.05)
ring_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)


def state_rgb(d):
    return RED if d["red"] == "root" else AMBER if d["red"] == "user" else BLUE if d["blue"] else GREY


obj, mat, pool_mat, rings = {}, {}, {}, {}
for h in drones:
    m = emission_mat(f"m_{h}", BLUE, 1.6)
    o = bpy.data.objects.new(h, drone_mesh)
    o.scale = (2.5, 2.5, 2.5)
    o.data = drone_mesh.copy()
    o.data.materials.append(m)
    scene.collection.objects.link(o)
    obj[h], mat[h] = o, m
    # coloured light pool on the ground under the drone (the floor turns red where the swarm is lost)
    pm = emission_mat(f"pool_{h}", BLUE, 0.5)
    pool = bpy.data.objects.new(f"pool_{h}", disc_mesh.copy())
    pool.data.materials.append(pm)
    pool.scale = (4.2, 4.2, 1)
    scene.collection.objects.link(pool)
    pool["drone"] = h
    pool_mat[h] = pm
    for kind, rgb in (("lost", RED), ("saved", GREEN)):
        rm = emission_mat(f"ring_{kind}_{h}", rgb, 0.0)
        r = bpy.data.objects.new(f"ring_{kind}_{h}", ring_mesh.copy())
        r.data.materials.append(rm)
        r.parent = o
        r.hide_render = True
        scene.collection.objects.link(r)
        rings[(h, kind)] = (r, rm)

# ------------------------------------------------------------------ keyframes per step
prev = {}
for step, f in enumerate(frames):
    F = fr(step)
    for h in drones:
        d = f["drones"][h]
        o = obj[h]
        bob = 0.3 * math.sin(0.12 * step + 1.7 * int(h.split("_")[-1]))
        o.location = world(d["pos"], ALT + bob)
        o.rotation_euler = (0, 0, 0.02 * step + int(h.split("_")[-1]))
        o.keyframe_insert("location", frame=F)
        o.keyframe_insert("rotation_euler", frame=F)
        pool = bpy.data.objects[f"pool_{h}"]
        pool.location = world(d["pos"], 0.03)
        pool.keyframe_insert("location", frame=F)
        st = (d["red"], d["blue"])
        if prev.get(h) != st:
            rgb = state_rgb(d)
            key_value(sock(mat[h]), (*rgb, 1), F)
            key_value(sock(mat[h], "Emission Strength"), 2.4 if d["red"] == "root" else 1.6, F)
            dim = 0.55 if d["red"] else 0.35
            key_value(sock(pool_mat[h]), (*[c * dim for c in rgb], 1), F)
            old = prev.get(h)
            kind = None
            if old is not None and d["red"] == "root" and old[0] != "root":
                kind = "lost"
            elif old is not None and old[0] in ("root", "user") and not d["red"] and d["blue"]:
                kind = "saved"
            if kind:
                r, rm = rings[(h, kind)]
                key_hide(r, False, F)
                key_scale(r, 0.4, F)
                key_value(sock(rm, "Emission Strength"), 14.0, F)
                key_scale(r, 4.5, F + 16)
                key_value(sock(rm, "Emission Strength"), 0.0, F + 16)
                key_hide(r, True, F + 17)
            prev[h] = st

for m in bpy.data.materials:  # state colours switch instantly; ring strength fades linearly
    set_interp(m.node_tree, "LINEAR" if m.name.startswith("ring_") else "CONSTANT")
for o in scene.objects:
    set_interp(o, "LINEAR")
    ad = o.animation_data
    for fc in fcurves(ad.action if ad else None):
        if fc.data_path == "hide_render":
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


# ------------------------------------------------------------------ links and recapture beams
def tube(name, a, b, radius, m):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(1)
    o = bpy.data.objects.new(name, cu)
    o.data.materials.append(m)
    scene.collection.objects.link(o)
    for i, t in enumerate((a, b)):
        hk = o.modifiers.new(f"h{i}", "HOOK")
        hk.object = obj[t]
        hk.vertex_indices_set([i])
    return o


def presence(o, steps):
    last = None
    for s in range(len(frames)):
        on = s in steps
        if on != last:
            key_hide(o, not on, fr(s))
            last = on
    set_interp(o, "CONSTANT")


link_m, beam_m = emission_mat("link", LINK, 1.6), emission_mat("beam", GREEN, 10.0)
links, beams = {}, {}
for s, f in enumerate(frames):
    for a, b in f["links"]:
        links.setdefault(tuple(sorted((a, b))), set()).add(s)
    for ag, act in f["actions"].items():
        p = act.split()
        src = f"drone_{ag.split('_')[-1]}"
        if len(p) == 2 and p[0] == "RetakeControl" and p[1] != src and p[1] in obj:
            beams.setdefault((src, p[1]), set()).add(s)
for (a, b), st in links.items():
    presence(tube(f"link_{a}_{b}", a, b, 0.03, link_m), st)
for (a, b), st in beams.items():
    presence(tube(f"beam_{a}_{b}", a, b, 0.08, beam_m), st)

# ------------------------------------------------------------------ camera: slow orbit + dolly in
xs = [world(f["drones"][h]["pos"])[0] for f in frames for h in drones]
ys = [world(f["drones"][h]["pos"])[1] for f in frames for h in drones]
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
ext = max(max(xs) - min(xs), max(ys) - min(ys), 30)
bpy.ops.object.empty_add(location=(cx, cy, 0))
pivot = bpy.context.object
bpy.ops.object.camera_add()
cam = bpy.context.object
cam.data.lens = 30
cam.parent = pivot
tc = cam.constraints.new("TRACK_TO")
tc.target, tc.track_axis, tc.up_axis = pivot, "TRACK_NEGATIVE_Z", "UP_Y"
scene.camera = cam
for frame, dist, height, rot in ((1, 1.12, 0.95, -12), (scene.frame_end, 0.9, 0.72, 22)):
    cam.location = (0, -dist * ext, height * ext)
    cam.keyframe_insert("location", frame=frame)
    pivot.rotation_euler = (0, 0, math.radians(rot))
    pivot.keyframe_insert("rotation_euler", frame=frame)
for o in (cam, pivot):
    set_interp(o, "SINE", "EASE_IN_OUT")

sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 0.8
so = bpy.data.objects.new("sun", sun)
so.rotation_euler = (math.radians(40), 0, math.radians(30))
scene.collection.objects.link(so)

# ------------------------------------------------------------------ HUD (camera-space text)
fb, ft = bpy.data.fonts.load(FONT_BOLD), bpy.data.fonts.load(FONT_TEXT)
half_w = 0.6 * min(1.0, RES[0] / RES[1])  # visible half-width at distance 1 (36 mm sensor, 30 mm lens)
half_h = 0.6 * min(1.0, RES[1] / RES[0])


def text(name, body, size, x, y, rgb, strength=2.5, align="LEFT", font=None):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size, cu.align_x = body, size, align
    cu.font = font or ft
    o = bpy.data.objects.new(name, cu)
    o.data.materials.append(emission_mat(f"{name}_m", rgb, strength))
    o.parent = cam
    o.location = (x, y, -1.0)
    scene.collection.objects.link(o)
    return o


mx = half_w - 0.05
text("label", LABEL, 0.075, -mx, half_h - 0.11, ACC, 3.0, font=fb)
step_t = text("step", "", 0.03, mx, half_h - 0.095, (0.55, 0.62, 0.75), 1.6, "RIGHT")
safe_n = text("safe_n", "", 0.13, -mx, -half_h + 0.1, BLUE, 3.5, font=fb)
safe_l = text("safe_l", "drones secure", 0.032, -mx, -half_h + 0.055, (0.6, 0.68, 0.8), 1.6)
data_n = text("data_n", "", 0.13, mx, -half_h + 0.1, BLUE, 3.5, "RIGHT", fb)
data_l = text("data_l", "mission data delivered", 0.032, mx, -half_h + 0.055, (0.6, 0.68, 0.8), 1.6, "RIGHT")
end_t = text("end", "", 0.1, 0, -0.03, RED, 5.0, "CENTER", fb)
bpy.ops.mesh.primitive_plane_add(size=1)
band = bpy.context.object
band.data.materials.append(emission_mat("band", (0, 0, 0), 0.0, base=(0.0, 0.0, 0.0)))
band.parent = cam
band.location, band.scale = (0, 0.005, -1.002), (2 * half_w, 0.2, 1)
key_hide(band, True, 1)
key_hide(band, False, fr(len(frames) - 1) + 1)
set_interp(band, "CONSTANT")

cum, run = [], 0.0
for f in frames:
    run += max(f["reward"], -18.0)  # data delivered counts transfers only, not the mission-lost penalty
    cum.append(run)


def colour(o, rgb):
    sock(o.data.materials[0]).default_value = (*rgb, 1)


def update(scn, *_):
    s = min(max((scn.frame_current - 1) // FPS_STEP, 0), len(frames) - 1)
    f = frames[s]
    blue = sum(1 for d in f["drones"].values() if d["blue"] and not d["red"])
    deliv = max(0.0, 1 + cum[s] / (18 * (s + 1)))
    step_t.data.body = f"step {f['step']} / 500"
    safe_n.data.body = f"{blue}/18"
    colour(safe_n, BLUE if blue >= 12 else AMBER if blue >= 6 else RED)
    data_n.data.body = f"{deliv:.0%}"
    colour(data_n, BLUE if deliv >= 0.6 else AMBER if deliv >= 0.3 else RED)
    last = s == len(frames) - 1 and scn.frame_current > fr(s)
    if last and f["done"] and f["step"] < 500:
        end_t.data.body, _ = "SWARM LOST", colour(end_t, RED)
    elif last:
        end_t.data.body, _ = "MISSION COMPLETE", colour(end_t, GREEN)
    else:
        end_t.data.body = ""


bpy.app.handlers.frame_change_pre.clear()
bpy.app.handlers.frame_change_pre.append(update)

# ------------------------------------------------------------------ bloom
try:
    if hasattr(scene, "compositing_node_group"):
        nt = bpy.data.node_groups.new("glow", "CompositorNodeTree")
        nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = nt
        rl, out = nt.nodes.new("CompositorNodeRLayers"), nt.nodes.new("NodeGroupOutput")
        out_sock = out.inputs[0]
    else:
        scene.use_nodes = True
        nt = scene.node_tree
        rl = nt.nodes.get("Render Layers") or nt.nodes.new("CompositorNodeRLayers")
        out_sock = (nt.nodes.get("Composite") or nt.nodes.new("CompositorNodeComposite")).inputs["Image"]
    gl = nt.nodes.new("CompositorNodeGlare")
    for k, v in (("Type", "Bloom"), ("Size", 0.7), ("Strength", 1.0)):
        if k in gl.inputs:
            try:
                gl.inputs[k].default_value = v
            except Exception:
                pass
    if "Type" not in gl.inputs:
        gl.glare_type = "BLOOM" if hasattr(gl, "glare_type") else None
    nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
    nt.links.new(gl.outputs["Image"], out_sock)
except Exception as e:
    print("bloom skipped:", e)

# ------------------------------------------------------------------ render
OUT.parent.mkdir(parents=True, exist_ok=True)
if STILL is not None:
    scene.frame_set(fr(min(STILL, len(frames) - 1)) + (1 if STILL >= len(frames) - 1 else 0))
    update(scene)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(OUT.with_suffix(".png").resolve())
    bpy.ops.render.render(write_still=True)
else:
    im = scene.render.image_settings
    if hasattr(im, "media_type"):
        im.media_type = "VIDEO"
    im.file_format = "FFMPEG"
    scene.render.ffmpeg.format, scene.render.ffmpeg.codec = "MPEG4", "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = str(OUT.resolve())
    bpy.ops.render.render(animation=True)
print("WROTE", OUT)
