"""Ashen Engine in Blender. Put this in with Edit > Preferences > Add-ons > Install from Disk, then find Ashen in the sidebar of the
3D view (N). Link a folder that `./run.sh agent link SCENE` made and both programs stay in the same world: move a thing here and it
moves there, and Ashen's picture of it comes back.

Copyright 2026 the makers of Ashen Engine. Apache License 2.0."""
import json
import math
import os
import re
import sys
import time

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

bl_info = {"name": "Ashen Engine", "author": "Ashen Engine", "version": (1, 0, 0), "blender": (4, 2, 0), "location": "3D View > Sidebar > Ashen", "description": "Work in the same world as Ashen Engine", "category": "Import-Export"}
WORD, FULL = "ashen", 683.
UP = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))            # from Y up, as files have it, to Z up


# ---- whole worlds ------------------------------------------------------------------------------------------------
def curves(what):
    """Every curve that moves something, in any version of Blender."""
    data = getattr(what, "animation_data", None); action = data and data.action
    if not action: return []
    if hasattr(action, "layers"): return [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags if bag.slot == data.action_slot for c in bag.fcurves]
    return list(action.fcurves)


def take(path, sky=None):
    """Bring a .glb in as it looks and moves in Ashen. Gives what came."""
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in before]; s = bpy.context.scene
    for o in new:
        if o.type != "LIGHT" or o.data.type == "SUN": continue
        for c in curves(o.data):                           # Blender takes the strength of a lamp for another one when it changes in time
            if c.data_path == "energy" and c.keyframe_points:
                off = 4*math.pi if abs(c.evaluate(0)*4*math.pi-still(path, o.name)) < .02*max(1e-6, still(path, o.name)) else 1
                for k in c.keyframe_points: k.co.y *= off; k.handle_left.y *= off; k.handle_right.y *= off
        if not o.data.shadow_soft_size: o.data.shadow_soft_size = float(o.get("radius", .05))
    eyes = [o for o in new if o.type == "CAMERA"]
    if eyes: s.camera = next((o for o in eyes if re.sub(r"\.\d+$", "", o.name) == "camera"), eyes[0])
    ends = [k for a in bpy.data.actions for k in a.frame_range]; s.frame_start, s.frame_end = 0, max(1, math.ceil(max(ends, default=1)))
    if new and any(WORD in o for o in new): s.view_settings.view_transform = "Standard"
    if sky and os.path.isfile(sky): heaven(sky)
    return new


_files = {}


def still(path, name):
    """How strong a lamp is at the start, as the file has it."""
    if path not in _files:
        with open(path, "rb") as f: head = f.read(20); text = f.read(int.from_bytes(head[12:16], "little")) if head[:4] == b"glTF" else head+f.read()
        root = json.loads(text); lamps = root.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", []); _files[path] = {q.get("name"): lamps[q["extensions"]["KHR_lights_punctual"]["light"]].get("intensity", 1)/FULL*4*math.pi for q in root.get("nodes", []) if "KHR_lights_punctual" in q.get("extensions", {})}
    return _files[path].get(re.sub(r"\.\d+$", "", name), 0)


def heaven(path):
    """The sky of Ashen all round, which lights the scene too."""
    s = bpy.context.scene; world = bpy.data.worlds.new("Ashen sky"); s.world = world
    if hasattr(world, "use_nodes") and not world.node_tree: world.use_nodes = True
    tree = world.node_tree; tree.nodes.clear(); out, back, picture, place, where = (tree.nodes.new(k) for k in ("ShaderNodeOutputWorld", "ShaderNodeBackground", "ShaderNodeTexEnvironment", "ShaderNodeMapping", "ShaderNodeTexCoord"))
    picture.image = bpy.data.images.load(path, check_existing=True); place.inputs["Rotation"].default_value[2] = math.pi/2*TURNED
    for a, b in ((where.outputs["Generated"], place.inputs["Vector"]), (place.outputs[0], picture.inputs[0]), (picture.outputs[0], back.inputs[0]), (back.outputs[0], out.inputs[0])): tree.links.new(a, b)


TURNED = 0


def give(path):
    """Everything in the scene as a .glb that Ashen takes back."""
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys(); want = dict(filepath=path, export_format="GLB", export_extras=True, export_cameras=True, export_lights=True, export_yup=True, export_apply=False, export_animations=True, export_animation_mode="SCENE", export_anim_scene_split_object=False, export_pointer_animation=True, export_convert_animation_pointer=True, export_force_sampling=True, export_frame_range=True, export_import_convert_lighting_mode="SPEC", export_morph=True, export_skins=True)
    bpy.ops.export_scene.gltf(**{k: v for k, v in want.items() if k in known})


def turn(source, file, sky=None):
    """Open one file and keep it as another, without a window."""
    end, other = os.path.splitext(source)[1].lower(), os.path.splitext(file)[1].lower()
    if end == ".blend": bpy.ops.wm.open_mainfile(filepath=source, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ways = {".glb": lambda: take(source, sky), ".gltf": lambda: take(source, sky), ".abc": lambda: bpy.ops.wm.alembic_import(filepath=source), ".bvh": lambda: bpy.ops.import_anim.bvh(filepath=source), ".dae": lambda: bpy.ops.wm.collada_import(filepath=source), ".svg": lambda: bpy.ops.import_curve.svg(filepath=source), ".x3d": lambda: bpy.ops.import_scene.x3d(filepath=source), ".3mf": lambda: bpy.ops.import_mesh.threemf(filepath=source)}
        try: ways[end]()
        except (AttributeError, KeyError): raise SystemExit(f"This Blender does not open {end} files")
    s = bpy.context.scene
    if other == ".blend":
        bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=file, compress=True)
    elif other == ".abc": bpy.ops.wm.alembic_export(filepath=file, start=s.frame_start, end=s.frame_end)
    elif other == ".fbx": bpy.ops.export_scene.fbx(filepath=file, path_mode="COPY", embed_textures=True, bake_anim=True)
    else: give(file)


if __name__ == "__main__" and "--" in sys.argv:
    said = sys.argv[sys.argv.index("--")+1:]
    try: turn(*said[1:4])
    except SystemExit as exc: print("ASHEN", exc, flush=True); os._exit(3)
    except RuntimeError as exc: print("ASHEN", str(exc).strip().replace("\n", " "), flush=True); os._exit(3)
