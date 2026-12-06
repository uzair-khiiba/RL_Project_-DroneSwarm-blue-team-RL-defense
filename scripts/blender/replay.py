"""Blender 3D replay of a REAL CybORG DroneSwarm episode trace.

Every position, link, compromise and defender action comes from the recorded simulation
(scripts/record_traces.py); Blender only draws it.

    blender -b -P scripts/blender/replay.py -- --trace results/traces/ppo-seed0__default__10000000.json \
            --out media/ppo_3d.mp4 [--max-steps 500] [--frames-per-step 3] [--res 1280 720] [--save-blend]

Visual language
    drone body colour   blue = defended, orange = red foothold (user), red = seized (root), grey = undefended
    cyan halo           a blue defender agent is resident on the drone
    thin white lines    live data links (they change as the swarm flies)
    purple tubes        traffic blocked by a defender
    green beams         RetakeControl attempts (a defender trying to recapture a drone)
    blue pulse ring     RemoveOtherSessions (defender purging its own drone)
"""
import json
import math
import sys
from pathlib import Path

import bpy

# ------------------------------------------------------------------ args
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None, n=1, cast=str):
    if name in argv:
        i = argv.index(name)
        vals = [cast(v) for v in argv[i + 1:i + 1 + n]]
        return vals if n > 1 else vals[0]
    return default


TRACE = Path(arg("--trace"))
OUT = Path(arg("--out", "media/replay_3d.mp4"))
MAX_STEPS = arg("--max-steps", 500, cast=int)
FPS_STEP = arg("--frames-per-step", 3, cast=int)
RES = arg("--res", [1280, 720], n=2, cast=int)
SAMPLES = arg("--samples", 16, cast=int)
TITLE = arg("--title", None)
SAVE_BLEND = "--save-blend" in argv
STILL = arg("--still", None, cast=int)  # render a single step to PNG instead of a video

data = json.loads(TRACE.read_text())
frames = data["frames"][:MAX_STEPS + 1]
policy = data["policy"]
drones = sorted(frames[0]["drones"], key=lambda h: int(h.split("_")[-1]))
SCALE = 0.6
OFF = 50 * SCALE
ALT = 4.0


def world(pos, h=ALT):
    return (pos[0] * SCALE - OFF, -(pos[1] * SCALE - OFF), h)


def fr(step):
    return 1 + step * FPS_STEP


# ------------------------------------------------------------------ scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.fps = 30
scene.frame_start = 1
scene.frame_end = fr(len(frames) - 1) + 45  # hold the last frame 1.5 s
try:
    scene.eevee.taa_render_samples = SAMPLES
except AttributeError:
    pass
scene.view_settings.view_transform = "Standard"  # keep status colours saturated

world_ = bpy.data.worlds.new("World")
scene.world = world_
world_.use_nodes = True
bg = world_.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.008, 0.012, 0.022, 1)
bg.inputs[1].default_value = 1.0


# ------------------------------------------------------------------ materials
def emission_mat(name, rgb, strength=3.0, base=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*(base or rgb), 1)
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1)
    bsdf.inputs["Emission Strength"].default_value = strength
    bsdf.inputs["Roughness"].default_value = 0.35
    bsdf.inputs["Metallic"].default_value = 0.4
    return m


BLUE, ORANGE, RED, GREY = (0.05, 0.28, 1.0), (1.0, 0.45, 0.05), (1.0, 0.05, 0.04), (0.25, 0.27, 0.3)
CYAN, PURPLE, GREEN, WHITE = (0.2, 0.9, 1.0), (0.65, 0.2, 1.0), (0.15, 1.0, 0.35), (0.7, 0.8, 1.0)

# ------------------------------------------------------------------ ground: tactical grid
bpy.ops.mesh.primitive_plane_add(size=OFF * 2 + 20, location=(0, 0, 0))
ground = bpy.context.object
gm = bpy.data.materials.new("ground")
gm.use_nodes = True
b = gm.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.01, 0.015, 0.025, 1)
b.inputs["Roughness"].default_value = 0.8
ground.data.materials.append(gm)

bpy.ops.mesh.primitive_grid_add(x_subdivisions=21, y_subdivisions=21, size=OFF * 2, location=(0, 0, 0.02))
grid = bpy.context.object
wf = grid.modifiers.new("wire", "WIREFRAME")
wf.thickness = 0.06
grid.data.materials.append(emission_mat("grid", (0.08, 0.16, 0.3), 0.8))


# ------------------------------------------------------------------ drone model (built once, linked copies)
def build_drone_mesh():
    parts = []
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    body = bpy.context.object
    body.scale = (0.7, 0.7, 0.22)
    parts.append(body)
    for ang in (45, 135):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.05))
        arm = bpy.context.object
        arm.scale = (2.1, 0.12, 0.08)
        arm.rotation_euler = (0, 0, math.radians(ang))
        parts.append(arm)
    for sx in (-1, 1):
        for sy in (-1, 1):
            d = 0.74
            bpy.ops.mesh.primitive_cylinder_add(radius=0.42, depth=0.05, location=(sx * d, sy * d, 0.16),
                                                vertices=24)
            parts.append(bpy.context.object)
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.join()
    mesh = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object)
    return mesh


drone_mesh = build_drone_mesh()
bpy.ops.mesh.primitive_torus_add(major_radius=1.25, minor_radius=0.06, location=(0, 0, 0))
halo_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.05, location=(0, 0, 0))
pulse_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)

halo_mat = emission_mat("halo", CYAN, 6.0)
pulse_mat = emission_mat("pulse", BLUE, 10.0)
COLOURS = {"root": RED, "user": ORANGE}

drone_obj, drone_mat = {}, {}
for h in drones:
    m = emission_mat(f"mat_{h}", BLUE, 2.5, base=(0.05, 0.06, 0.08))
    o = bpy.data.objects.new(h, drone_mesh)
    o.data = drone_mesh.copy()
    o.scale = (1.4, 1.4, 1.4)
    o.data.materials.append(m)
    scene.collection.objects.link(o)
    drone_obj[h], drone_mat[h] = o, m
    halo = bpy.data.objects.new(f"halo_{h}", halo_mesh)
    halo.data.materials.append(halo_mat) if not halo_mesh.materials else None
    halo.parent = o
    halo.location = (0, 0, -0.35)
    scene.collection.objects.link(halo)
    pulse = bpy.data.objects.new(f"pulse_{h}", pulse_mesh)
    pulse.data.materials.append(pulse_mat) if not pulse_mesh.materials else None
    pulse.parent = o
    scene.collection.objects.link(pulse)
    o["halo"], o["pulse"] = halo.name, pulse.name

    # label
    cu = bpy.data.curves.new(f"lab_{h}", "FONT")
    cu.body = h.split("_")[-1]
    cu.size = 1.1
    cu.align_x = "CENTER"
    lab = bpy.data.objects.new(f"lab_{h}", cu)
    lab.data.materials.append(emission_mat(f"labm_{h}", (0.9, 0.95, 1.0), 2.0))
    lab.parent = o
    lab.location = (0, 0, 1.0)
    scene.collection.objects.link(lab)


def key_colour(mat, rgb, frame):
    sock = mat.node_tree.nodes["Principled BSDF"].inputs["Emission Color"]
    sock.default_value = (*rgb, 1)
    sock.keyframe_insert("default_value", frame=frame)


def key_visible(obj, visible, frame):
    obj.hide_render = not visible
    obj.hide_viewport = not visible
    obj.keyframe_insert("hide_render", frame=frame)
    obj.keyframe_insert("hide_viewport", frame=frame)


def key_scale(obj, s, frame):
    obj.scale = (s, s, s)
    obj.keyframe_insert("scale", frame=frame)


# ------------------------------------------------------------------ keyframe drones
prev_state = {}
for step, f in enumerate(frames):
    F = fr(step)
    for h in drones:
        d = f["drones"][h]
        o = drone_obj[h]
        bob = 0.25 * math.sin(0.15 * step + int(h.split("_")[-1]))
        o.location = world(d["pos"], ALT + bob)
        o.keyframe_insert("location", frame=F)
        rgb = COLOURS.get(d["red"]) or (BLUE if d["blue"] else GREY)
        state = (d["red"], d["blue"])
        if prev_state.get(h) != state:
            key_colour(drone_mat[h], rgb, F)
            halo = bpy.data.objects[o["halo"]]
            key_scale(halo, 1.0 if d["blue"] else 0.001, F)
            prev_state[h] = state
        act = f["actions"].get(f"blue_agent_{h.split('_')[-1]}", "")
        pulse = bpy.data.objects[o["pulse"]]
        if act.startswith("RemoveOtherSessions"):
            key_scale(pulse, 0.3, F)
            key_scale(pulse, 1.6, F + FPS_STEP - 1)
        else:
            key_scale(pulse, 0.001, F)

for o in scene.objects:
    ad = o.animation_data
    if ad and ad.action:
        for fc in getattr(ad.action, "fcurves", []):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT" if fc.data_path in ("hide_render", "hide_viewport") else "LINEAR"
for m in drone_mat.values():
    ad = m.node_tree.animation_data
    if ad and ad.action:
        for fc in getattr(ad.action, "fcurves", []):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


# ------------------------------------------------------------------ links / blocks / beams (hooked curves)
def hooked_tube(name, a, b, radius, mat):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(1)
    for p in sp.points:
        p.co = (0, 0, 0, 1)
    obj = bpy.data.objects.new(name, cu)
    obj.data.materials.append(mat)
    scene.collection.objects.link(obj)
    for i, tgt in enumerate((a, b)):
        hk = obj.modifiers.new(f"hook{i}", "HOOK")
        hk.object = drone_obj[tgt]
        hk.vertex_indices_set([i])
    return obj


def animate_presence(obj, active_steps):
    prev = None
    for step in range(len(frames)):
        on = step in active_steps
        if on != prev:
            key_visible(obj, on, fr(step))
            prev = on


link_mat = emission_mat("link", WHITE, 1.5)
block_mat = emission_mat("block", PURPLE, 8.0)
beam_mat = emission_mat("beam", GREEN, 12.0)

link_steps, block_steps, beam_steps = {}, {}, {}
for step, f in enumerate(frames):
    for a, b in f["links"]:
        link_steps.setdefault(tuple(sorted((a, b))), set()).add(step)
    for h, d in f["drones"].items():
        for tgt in d["blocked"]:
            if tgt in f["drones"] and tgt != h:
                block_steps.setdefault(tuple(sorted((h, tgt))), set()).add(step)
    for agent, act in f["actions"].items():
        parts = act.split()
        if len(parts) == 2 and parts[0] == "RetakeControl":
            src = f"drone_{agent.split('_')[-1]}"
            if parts[1] != src:
                beam_steps.setdefault((src, parts[1]), set()).add(step)

for (a, b), steps in link_steps.items():
    animate_presence(hooked_tube(f"link_{a}_{b}", a, b, 0.035, link_mat), steps)
for (a, b), steps in block_steps.items():
    animate_presence(hooked_tube(f"block_{a}_{b}", a, b, 0.12, block_mat), steps)
for (a, b), steps in beam_steps.items():
    animate_presence(hooked_tube(f"beam_{a}_{b}", a, b, 0.09, beam_mat), steps)

# ------------------------------------------------------------------ lights & camera
bpy.ops.object.light_add(type="SUN", location=(0, 0, 30))
sun = bpy.context.object
sun.data.energy = 1.2
sun.rotation_euler = (math.radians(35), 0, math.radians(30))

xs = [world(f["drones"][h]["pos"])[0] for f in frames for h in drones]
ys = [world(f["drones"][h]["pos"])[1] for f in frames for h in drones]
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
extent = max(max(xs) - min(xs), max(ys) - min(ys), 30)
bpy.ops.object.empty_add(location=(cx, cy, ALT * 0.6))
pivot = bpy.context.object
bpy.ops.object.camera_add(location=(0, -1.2 * extent, 1.15 * extent))
cam = bpy.context.object
cam.data.lens = 30
cam.parent = pivot
tc = cam.constraints.new("TRACK_TO")
tc.target = pivot
tc.track_axis = "TRACK_NEGATIVE_Z"
tc.up_axis = "UP_Y"
scene.camera = cam
for h in drones:
    lab = bpy.data.objects[f"lab_{h}"]
    c = lab.constraints.new("DAMPED_TRACK")
    c.target = cam
    c.track_axis = "TRACK_Z"
pivot.rotation_euler = (0, 0, 0)
pivot.keyframe_insert("rotation_euler", frame=1)
pivot.rotation_euler = (0, 0, math.radians(60))
pivot.keyframe_insert("rotation_euler", frame=scene.frame_end)
for fc in getattr(pivot.animation_data.action, "fcurves", []):
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"


# ------------------------------------------------------------------ HUD (text parented to camera, updated per frame)
def hud_text(name, size, loc, rgb=(0.9, 0.95, 1.0), strength=2.0):
    cu = bpy.data.curves.new(name, "FONT")
    cu.size = size
    o = bpy.data.objects.new(name, cu)
    o.data.materials.append(emission_mat(f"{name}_m", rgb, strength))
    o.parent = cam
    o.location = loc
    scene.collection.objects.link(o)
    return o


aspect = RES[0] / RES[1]
L = -0.53 * aspect / 1.78
hud_title = hud_text("hud_title", 0.036, (L, 0.262, -1.0))
hud_info = hud_text("hud_info", 0.026, (L, 0.222, -1.0), (0.75, 0.82, 0.95), 1.5)
hud_stats = hud_text("hud_stats", 0.026, (L, 0.188, -1.0), (0.75, 0.82, 0.95), 1.5)
hud_end = hud_text("hud_end", 0.07, (-0.21, -0.02, -1.0), RED, 6.0)
hud_legend = hud_text("hud_legend", 0.019, (L, -0.262, -1.0), (0.6, 0.68, 0.8), 1.2)
hud_legend.data.body = ("BLUE defended   ORANGE red foothold   RED seized by red   GREY undefended\n"
                        "cyan halo = defender present   green beam = RetakeControl   purple = BlockTraffic   "
                        "blue ring = RemoveOtherSessions")
hud_title.data.body = TITLE or f"CybORG DroneSwarm  |  defender: {policy}"

cum, run = [], 0.0
for f in frames:
    run += f["reward"]
    cum.append(run)


def update_hud(scn, *_):
    step = min(max((scn.frame_current - 1) // FPS_STEP, 0), len(frames) - 1)
    f = frames[step]
    ds = f["drones"].values()
    blue = sum(d["blue"] for d in ds)
    root = sum(d["red"] == "root" for d in ds)
    user = sum(d["red"] == "user" for d in ds)
    hud_info.data.body = f"step {f['step']:3d} / 500     step reward {f['reward']:6.0f}     return {cum[step]:8.0f}"
    hud_stats.data.body = f"defenders {blue:2d}/18     red foothold {user:2d}     red seized {root:2d}"
    if f["done"] and step == len(frames) - 1:
        hud_end.data.body = "MISSION LOST" if f["step"] < 500 else "MISSION COMPLETE"
        hud_end.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = \
            (*(RED if f["step"] < 500 else GREEN), 1)
    else:
        hud_end.data.body = ""


bpy.app.handlers.frame_change_pre.clear()
bpy.app.handlers.frame_change_pre.append(update_hud)

# ------------------------------------------------------------------ glow (compositor glare)
try:
    if hasattr(scene, "compositing_node_group"):  # Blender 5.x
        nt = bpy.data.node_groups.new("glow", "CompositorNodeTree")
        nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = nt
        rl = nt.nodes.new("CompositorNodeRLayers")
        out = nt.nodes.new("NodeGroupOutput")
        glare = nt.nodes.new("CompositorNodeGlare")
        out_sock = out.inputs[0]
    else:  # Blender 4.x
        scene.use_nodes = True
        nt = scene.node_tree
        rl = nt.nodes.get("Render Layers") or nt.nodes.new("CompositorNodeRLayers")
        glare = nt.nodes.new("CompositorNodeGlare")
        out_sock = (nt.nodes.get("Composite") or nt.nodes.new("CompositorNodeComposite")).inputs["Image"]
    for prop, val in (("glare_type", "BLOOM"), ("glare_type", "FOG_GLOW")):
        try:
            setattr(glare, prop, val); break
        except Exception:
            pass
    if "Type" in glare.inputs:  # 5.x exposes options as inputs
        try:
            glare.inputs["Type"].default_value = "Bloom"
        except Exception:
            pass
    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], out_sock)
except Exception as e:  # compositor API differs between versions; glow is optional
    print("glare skipped:", e)

# ------------------------------------------------------------------ render
OUT.parent.mkdir(parents=True, exist_ok=True)
if SAVE_BLEND:
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT.with_suffix(".blend").resolve()))
if STILL is not None:
    scene.frame_set(fr(min(STILL, len(frames) - 1)))
    update_hud(scene)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(OUT.with_suffix(".png").resolve())
    bpy.ops.render.render(write_still=True)
else:
    im = scene.render.image_settings
    if hasattr(im, "media_type"):
        im.media_type = "VIDEO"
    im.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = str(OUT.resolve())
    bpy.ops.render.render(animation=True)
print("WROTE", OUT)
